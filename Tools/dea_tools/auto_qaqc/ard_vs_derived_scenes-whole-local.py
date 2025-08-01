# ard_vs_derived_scenes-whole-local.py

"""

"""

import click
import tempfile
from multiprocessing import Pool

import datacube
import datetime
import pandas as pd
import json
import os



def _select_scenes(list_products, start_date, end_date):
    """
    It takes a list of products in case of similar products that can be considered together 
    (e.g., ga_ls8c_ard_3 and ga_ls9c_ard_3)
    """

    # individual instance every process to avoid issues accessing data
    dc = datacube.Datacube(
        app=f"{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    ) 

    time_range = (start_date, end_date)

    all_prod_ds = []
    for product in list_products:
        product_ds = dc.find_datasets(product=product, time=time_range)
        all_prod_ds += product_ds

    return all_prod_ds



def _count_scenes(all_prod_ds, dir, out_file_name, maturity="all"):
    """
    Count the number of scenes of the selected product for every path/row and time range of interest
    use "all" for `maturity` if no maturity filtering is needed, otheriwse define the maturity (e.g."final")
    The output is a dataframe with path and rows as columns and rows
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



def _diff_scenes(scenes_count_reference, scenes_count_comparison, dir, out_file_name):
    """
    Compute differences in number of scenes of two products. E.g. ARD vs a derivative product.
    It input dataframes need to be of the same format of the outputs from _count_scenes().

    It returns an absolute difference and a percentage difference of the dataframes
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
    all_ds_* inputs can be generated with _select_scenes()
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

    return unmatched_df








