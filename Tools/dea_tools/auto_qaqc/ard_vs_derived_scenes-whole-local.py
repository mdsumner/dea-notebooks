# ard_vs_derived_scenes-whole-local.py
"""
Tools for comparing spatial-temporal coverage between two scene-based satellite products
(e.g., DEA Landsat ARD vs derived summary products like WOFS or fractional cover)
using local processing and visualisation workflows.

While this script is designed with ARD vs derived product comparisons in mind,
it is generalisable to any two compatible scene-based products with path/row metadata.
It enables to quantify missing scenes, assess quality via fmask statistics,
and visualise spatial gaps across the DEA Landsat grid.

This is not intended for use in distributed computing environments
(such as Kubernetes or Argo Workflows). Other scripts were developed for that purpose
to enable horizontal scalability across multiple pods.

Key Features:
-------------
- Selects datasets for each product over a defined time range.
- Counts scenes per Landsat path/row and outputs CSVs for each product.
- Aligns scene counts to shared spatial coverage for direct comparison.
- Computes absolute and percentage differences in scene counts between products.
- Identifies reference scenes (e.g. ARD scenes) missing in the comparison product (e.g. Water Observations Summary) and extracts cloud/shadow fmask values.
- Summarises fmask statistics (cloud, shadow, combined) for missing scenes by path/row outputs CSVs.
- Generates annotated heatmaps showing missing scene counts and average cloud+shadow percentages in each path/row.

Output Structure:
-----------------
- CSVs with scene counts per product and difference metrics.
- CSV listing unmatched reference scenes with cloud/shadow metadata.
- CSV summarising fmask statistics for missing scenes.
- PNG heatmap visualising missing scene counts and cloud+shadow coverage.

License:
--------
The code in this module is licensed under the Apache License,
Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Digital Earth
Australia data is licensed under the Creative Commons by Attribution 4.0
license (https://creativecommons.org/licenses/by/4.0/).

Contact:
--------
If you need assistance, please post a question on the Open Data
Cube Discord chat (https://discord.com/invite/4hhBQVas5U) or on the GIS Stack
Exchange (https://gis.stackexchange.com/questions/ask?tags=open-data-cube)
using the `open-data-cube` tag (you can view previously asked questions
here: https://gis.stackexchange.com/questions/tagged/open-data-cube).

If you would like to report an issue with this script, you can file one on
GitHub (https://github.com/GeoscienceAustralia/dea-notebooks/issues/new).

Last modified: August 2025
"""


import click
import tempfile
from multiprocessing import Pool
import matplotlib.pyplot as plt
import seaborn as sns

import datacube
import datetime
import pandas as pd
import numpy as np
import json
import os

from config.constants import rowpath_all_ocean, rowpath_coast
from utils.general import _select_scenes


def _count_scenes(all_prod_ds, dir, out_file_name, maturity):
    """
    Counts the number of scenes per path/row for selected products and time range, optionally filtered by dataset maturity.
    Use "all" for `maturity` if no maturity filtering is needed, otheriwse define the maturity (e.g."final")
    Outputs a DataFrame with rows as index and paths as columns showing scene counts and saves it as a CSV.
    """

    # filter by maturity unless "all" is selected
    if maturity != "all":
        all_prod_ds = [ds for ds in all_prod_ds if ds.metadata_doc.get("properties", {}).get("dea:dataset_maturity") == maturity]

    # count by path and row
    path_row_counts = {}
    for ds in all_prod_ds:
        props = ds.metadata_doc.get("properties", {})
        path = props.get("landsat:wrs_path")
        row = props.get("landsat:wrs_row")
        key = (path, row)
        path_row_counts[key] = path_row_counts.get(key, 0) + 1  # either get the current count for the combination of path/row or get 0, then add 1 to the count

    df = pd.DataFrame(
        [{"path": k[0], "row": k[1], "count": v} for k, v in path_row_counts.items()]
    )

    pivot_df = df.pivot(index="row", columns="path", values="count")
    # mirror columns to match order of scenes
    pivot_df = pivot_df[pivot_df.columns[::-1]]

    pivot_df.index.name = ""
    pivot_df.columns.name = ""

    file_path = os.path.join(dir,out_file_name,".csv")

    pivot_df.to_csv(file_path)

    return pivot_df


def _reduce_to_common_scenes(scenes_count_reference, scenes_count_comparison):
    """
    Aligns two scene count DataFrames to have the same columns (paths) and index (rows).
    Ensures both datasets are directly comparable by reducing to shared spatial coverage.
    Returns the filtered reference and comparison DataFrames.
    """

    # reduce to columns in common
    scenes_count_reference = scenes_count_reference[[c for c in scenes_count_reference.columns if c in scenes_count_comparison.columns]]
    scenes_count_comparison = scenes_count_comparison[[c for c in scenes_count_reference.columns]]

    # reduce to same index 
    common_index = scenes_count_reference.index.intersection(scenes_count_comparison.index)
    scenes_count_reference = scenes_count_reference.loc[common_index]
    scenes_count_comparison = scenes_count_comparison.loc[common_index]

    # double check everything worked as expected
    assert scenes_count_reference.columns.equals(scenes_count_comparison.columns)
    assert scenes_count_reference.index.equals(scenes_count_comparison.index)

    return scenes_count_reference, scenes_count_comparison


def _diff_scenes(scenes_count_reference, scenes_count_comparison, dir, out_file_name):
    """
    Computes absolute and percentage differences in scene counts between two products. 
    E.g. ARD vs a derivative product such as water observations summaries.
    Assumes inputs are outputs from _reduce_to_common_scenes().
    Saves both difference outputs as CSV files and returns them.
    """

    # absolute difference
    diff = scenes_count_reference - scenes_count_comparison
    file_path = os.path.join(dir,f"{out_file_name}_SUBTRACTION",".csv")
    diff.to_csv(file_path)

    # percentage difference
    perc = scenes_count_reference - scenes_count_comparison
    file_path = os.path.join(dir,f"{out_file_name}_PERCENTAGE",".csv")
    perc.to_csv(file_path)

    return diff, perc



def _missing_scenes_info(all_ds_reference, all_ds_comparison, dir, file_name):
    """
    Assumes all_ds_* inputs can be generated with _select_scenes().
    Identifies reference scenes (e.g. ARD) that are missing in a comparison product (e.g. derivative datasets like WOFS).
    For each unmatched scene, it extracts path, row, datetime, and fmask values for cloud and shadow.
    It also builds dictionaries summarising cloud, shadow, and combined cloud+shadow values by path/row.
    Outputs a CSV listing missing scenes and returns the scene info and fmask dictionaries for further analysis.
    """

    product_to_compare_scenes_keys = []

    for ds in all_ds_comparison:
        props = ds.metadata_doc.get('properties', {})
        path = props.get('landsat:wrs_path')
        row = props.get('landsat:wrs_row')
        dt = props.get('datetime')
        
        product_to_compare_scenes_keys.append((path, row, dt))

    unmatched_ref_scenes_info = [] # list to fill with reference scenes NOT in scenes of the product to compare
    cloud_by_path_row = {} #dictionary containing all cloud fmask values of reference scenes NOT in product to compare
    shadow_by_path_row = {} #dictionary containing all shadow fmask values of reference scenes NOT in product to compare
    cloud_plus_shadow_by_path_row = {} #dictionary containing cloud+shadow per reference scene NOT in product to compare

    # iterate reference scenes and identify which ones NOT in product to compare
    for ds in all_ds_reference:
        props = ds.metadata_doc.get('properties', {})
        path = props.get('landsat:wrs_path')
        row = props.get('landsat:wrs_row')
        dt = props.get('datetime')
        cloud = props.get('fmask:cloud')
        shadow = props.get('fmask:cloud_shadow')

        key = (path, row, dt) 

        # if not in product to compare, add to the list
        if key not in product_to_compare_scenes_keys:
            unmatched_ref_scenes_info.append({
                'path': path,
                'row': row,
                'datetime': dt,
                'cloud': cloud,
                'shadow': shadow
            })

            path_row_key = (path, row)
            if path_row_key not in cloud_by_path_row: # if this key is not in dictionary, create new entry
                cloud_by_path_row[path_row_key] = []
                shadow_by_path_row[path_row_key] = []
                cloud_plus_shadow_by_path_row[path_row_key] = []

            # fill dictionaries with fmask info
            cloud_by_path_row[path_row_key].append(cloud)
            shadow_by_path_row[path_row_key].append(shadow)
            cloud_plus_shadow_by_path_row[path_row_key].append(cloud + shadow)

    # save info of reference scenes NOT in product to compare as a csv
    unmatched_df = pd.DataFrame(unmatched_ref_scenes_info)

    file_path = os.path.join(dir,file_name,".csv")
    unmatched_df.to_csv(file_path, index=False)

    return unmatched_df, cloud_by_path_row, shadow_by_path_row, cloud_plus_shadow_by_path_row



def _fmask_summary(
    scenes_count_comparison, 
    cloud_by_path_row, 
    shadow_by_path_row, 
    cloud_plus_shadow_by_path_row,
    dir,
    file_name,
):
    """
    Summarises fmask info by path/row combination (average all time steps in same location).
    The dictionaries cloud_by_path_row, shadow_by_path_row, cloud_plus_shadow_by_path_row
    only includes reference scenes not in the product to compare 
    (e.g., only include ARD landsat scenes not in a derived product, such as water observations)

    Assumes inputs are outputs from using _reduce_to_common_scenes().
    """

    cloud_stats = {} # dictionary to fill with summary stats per path/row

    for path_row in cloud_by_path_row: # cloud_by_path_row includes only reference scenes not in product to compare
        cloud_values = cloud_by_path_row[path_row]
        shadow_values = shadow_by_path_row[path_row]
        combined = cloud_plus_shadow_by_path_row[path_row]
        count = len(combined)

        # compute mean
        avg_cloud = sum(cloud_values) / count
        avg_shadow = sum(shadow_values) / count
        avg_cloud_plus_shadow = sum(combined) / count  
        
        cloud_stats[path_row] = {
            'count': count,
            'avg_cloud': avg_cloud,
            'avg_shadow': avg_shadow,
            'avg_cloud_plus_shadow': avg_cloud_plus_shadow
        }

    # create dataframe from dictionary (includes only reference scenes not in product to compare)
    cloud_df = pd.DataFrame([
        {
            'path': k[0],
            'row': k[1],
            'avg_cloud_fmask': v['avg_cloud'],
            'avg_shadow_fmask': v['avg_shadow'],
            'avg_cloud_plus_shadow_fmask': v['avg_cloud_plus_shadow'],
            'missing_scenes_count': v['count']
        }
        for k, v in cloud_stats.items()
    ])

    # limit to the path/row combinations that exist in product to compare (there might be some differences in scenes in the outisde the continent)
    # then average (mean) fmask per path/row combination

    valid_path_row = [] # list to fill with path/row combos existing in 

    # use dataframe scenes_count_comparison to limit the scenes to non-empty ones within the continent
    for row in scenes_count_comparison.index:
        for path in scenes_count_comparison.columns:
            if pd.notna(scenes_count_comparison.loc[row, path]):
                valid_path_row.append((int(path), int(row)))

    # filter cloud_df to path/rows of interest only
    cloud_df = cloud_df[
        cloud_df.apply(lambda i: (i['path'], i['row']) in valid_path_row, axis=1)
    ]

    cloud_df = cloud_df.sort_values(by=['path', 'row'])

    file_path = os.path.join(dir,file_name,".csv")
    cloud_df.to_csv(file_path, index=False)

    return cloud_df


def _plot_and_save_missing_scenes_and_fmask(
    diff_df, 
    cloud_df, 
    ref_scenes_name, 
    compare_scenes_name, 
    scenes_included, # e.g. "ALL SCENES", "LAND ONLY", "INLAND AND COAST", "COAST ONLY"
    dir, 
    rowpath_exclude = None
):
    """
    Generates a heatmap showing missing scene counts with annotated 
    mean cloud+shadow percentages. Optionally masks excluded tiles (e.g., ocean) 
    Saves the plot as a PNG.
    """

    # ensure path and row are integers in both df
    diff_df.columns = diff_df.columns.astype(int)
    diff_df.index = diff_df.index.astype(int)
    cloud_df['path'] = cloud_df['path'].astype(int)
    cloud_df['row'] = cloud_df['row'].astype(int)

    # apply mask if any scenes should be excluded
    if rowpath_exclude:
        # create empty mask and add cells to exlcude
        mask = pd.DataFrame(
            False, # start by filling with all False values
            index=diff_df.index, # use same structure of diff_df
            columns=diff_df.columns
        )
        # add True if identified as ocean tile from CSV
        for (path, row) in rowpath_exclude:
            if row in mask.index and path in mask.columns:
                mask.at[row, path] = True

        # set ocean path/row combos to nan
        diff_df = diff_df.mask(mask)


    # create empty matrix to be filled with text for the figure
    annot_matrix = pd.DataFrame(
        data=np.full(diff_df.shape, '', dtype=object),
        index=diff_df.index,
        columns=diff_df.columns
    )

    # fill annotation matrix with avg cloud+shadow % values
    for _, row in cloud_df.iterrows():
        path = row['path']
        r = row['row']
        val = row['avg_cloud_plus_shadow_fmask']
        annot_matrix.at[r, path] = f"{val:.1f}"

    # heatmap
    plt.figure(figsize=(14, 10))
    sns.set(style="whitegrid")

    ax = sns.heatmap(
        diff_df, # this will define the colour hue based on the number of reference scenes missing from product to compare
        annot=annot_matrix, # info on mean cloud+shadow cover per path/row of reference scenes missing from product to compare
        fmt='',
        cmap='YlOrRd',
        linewidths=0.5,
        linecolor='gray',
        square=True,
        cbar_kws={'label': 'Missing Scenes Count'},
        annot_kws={'size': 8, 'color': 'black'},
        vmin=0,      
        vmax=18     
    )

    ax.set_title(f'Missing {ref_scenes_name} Scenes compared to {compare_scenes_name}\n(Color = Count, Text = Avg Cloud+Shadow %)\n{scenes_included}', fontsize=14)
    ax.set_xlabel('Path')
    ax.set_ylabel('Row')
    plt.tight_layout()
    
    file_name = f"missing_{ref_scenes_name.replace(' ','_')}_from_{compare_scenes_name.replace(' ','_')}_{scenes_included.replace(' ','_')}"
    file_path = os.path.join(dir,f"{file_name}.png")
    plt.savefig(file_path)



@click.command()
@click.option(
    "--reference_products",
    type=str,
    required=True,
    help="Comma-separated list of reference products. "
    "Commonly, ARD products (e.g., 'ga_ls8c_ard_3,ga_ls9c_ard_3'). "
    "Can also be one product only"
)
@click.option(
    "--compared_products",
    type=str,
    required=True,
    help="Comma-separated list of products that are compared to reference once. "
    "Commonly, derived summary products (e.g., 'ga_ls_wo_3'). "
    "Usually, one product only rather than a list"
)
@click.option(
    "--start_date",
    type=str,
    required=True,
    help="Start date of period of interest "
    "in the format 'YYYY-MM-DD'."
)
@click.option(
    "--end_date",
    type=str,
    required=True,
    help="End date of period of interest "
    "in the format 'YYYY-MM-DD'."
)
@click.option(
    "--maturity",
    type=str,
    required=True,
    help="Maturity of scenes to consider - 'final','interim','nrt'. "
    "Use 'all' if no filtering is needed"
)
@click.option(
    "--output_dir",
    type=str,
    required=True,
    help="directory where to save output, a folder will be created"
)



def scenes_difference(
    reference_products,
    compared_products,
    start_date,
    end_date,
    maturity,
    output_dir,
):
    """
    
    """
    with tempfile.TemporaryDirectory() as temp_dir:

        # process input product list
        reference_products_list = [i.strip() for i in reference_products.split(',')]
        compared_products_list = [i.strip() for i in compared_products.split(',')]

        # get datasets (i.e. scenes) within period of interest
        all_ref_prod_ds = _select_scenes(reference_products_list, start_date, end_date)
        all_comp_prod_ds = _select_scenes(compared_products_list, start_date, end_date)

        # count the scenes for each path/row in the period of interest
        ref_count = _count_scenes(all_ref_prod_ds, temp_dir, output_dir, out_file_name, maturity)



## ADD saving to local system or S3 to functions - add folder in output directory

