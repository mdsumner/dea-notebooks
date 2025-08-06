"""
Processing functions for scenes differences QA/QC
"""

import os
import pandas as pd
from utils.io import _write_output, _diff_scenes_output_paths


def _count_scenes(all_prod_ds, temp_dir, output_dir, out_file_name, maturity):
    """
    Counts the number of scenes per path/row for selected products 
    and time range, optionally filtered by dataset maturity.
    Use "all" for `maturity` if no maturity filtering is needed, 
    otheriwse define the maturity (e.g."final","interim","nrt").
    Outputs a DataFrame with rows as index and paths as columns showing 
    scene counts and saves it as a CSV.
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

    # define output file names
    out_file_name = f"{out_file_name}.csv"
    # save to temporary directory
    temp_file_path = os.path.join(temp_dir,out_file_name)
    pivot_df.to_csv(temp_file_path)
    # copy it into final local destination or S3
    final_output_path = _diff_scenes_output_paths(output_dir,out_file_name)
    _write_output(temp_file_path, final_output_path)

    return pivot_df



def _reduce_to_common_scenes(scenes_count_reference, scenes_count_comparison):
    """
    Aligns two scene count DataFrames to have the same columns (paths) and index (rows).
    Ensures both datasets are directly comparable.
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



def _diff_scenes(scenes_count_reference, scenes_count_comparison, temp_dir, output_dir, diff_file_name, perc_file_name):
    """
    Computes absolute and percentage differences in scene counts between two products. 
    E.g. ARD vs a derivative product such as water observations.
    Assumes input DataFrames are outputs from _reduce_to_common_scenes().
    Saves both difference outputs as CSV files and returns them.
    """
    # absolute difference
    diff = scenes_count_reference - scenes_count_comparison
    # define output file name
    diff_file_name = f"{diff_file_name}.csv"
    # save to temporary directory
    temp_file_path_sub = os.path.join(temp_dir,diff_file_name)
    diff.to_csv(temp_file_path_sub)
    # copy it into final local destination or S3
    final_output_path_sub = _diff_scenes_output_paths(output_dir,diff_file_name)
    _write_output(temp_file_path_sub, final_output_path_sub)

    # percentage difference
    perc = scenes_count_comparison / scenes_count_reference *100
    # define output file name
    perc_file_name = f"{perc_file_name}.csv"
    temp_file_path_perc = os.path.join(temp_dir,perc_file_name)
    perc.to_csv(temp_file_path_perc)
    # copy it into final local destination or S3
    final_output_path_perc = _diff_scenes_output_paths(output_dir,perc_file_name)
    _write_output(temp_file_path_perc, final_output_path_perc)

    return diff, perc



def _missing_scenes_info(all_ds_reference, all_ds_comparison, temp_dir, output_dir, out_file_name):
    """
    Identifies extra reference scenes (e.g. ARD) compared to a target product (e.g. derivative datasets like WOFS).
    For each unmatched scene, it extracts path, row, datetime, and fmask values for cloud and cloud shadows.
    It also builds dictionaries summarising cloud, shadow, and combined cloud+shadow values by path/row.
    It can assist with understanding why a baseline scene was excluded from the computation of a derived product.
    Assumes that the all_ds_* inputs were generated with _select_scenes().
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

    # define output file names
    out_file_name = f"{out_file_name}.csv"
    # save to temporary directory
    temp_file_path = os.path.join(temp_dir,out_file_name)
    unmatched_df.to_csv(temp_file_path, index=False)
    # copy it into final local destination or S3
    final_output_path = _diff_scenes_output_paths(output_dir,out_file_name)
    _write_output(temp_file_path, final_output_path)

    return unmatched_df, cloud_by_path_row, shadow_by_path_row, cloud_plus_shadow_by_path_row



def _fmask_summary(
    count_scenes_comparison, 
    cloud_by_path_row, 
    shadow_by_path_row, 
    cloud_plus_shadow_by_path_row,
    temp_dir,
    output_dir,
    out_file_name,
):
    """
    Summarises fmask info by path/row combination (average all time steps in same cell).
    The dictionaries cloud_by_path_row, shadow_by_path_row, cloud_plus_shadow_by_path_row
    only includes reference scenes not in the traget product to compare
    (e.g., only include ARD Landsat scenes not in a derived product, such as water observations)
    Assumes count_scenes_comparison was generated with _reduce_to_common_scenes().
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

    # use dataframe count_scenes_comparison to limit the scenes to non-empty ones within the continent
    for row in count_scenes_comparison.index:
        for path in count_scenes_comparison.columns:
            if pd.notna(count_scenes_comparison.loc[row, path]):
                valid_path_row.append((int(path), int(row)))

    # filter cloud_df to path/rows of interest only
    cloud_df = cloud_df[
        cloud_df.apply(lambda i: (i['path'], i['row']) in valid_path_row, axis=1)
    ]

    cloud_df = cloud_df.sort_values(by=['path', 'row'])

    # define output file names
    out_file_name = f"{out_file_name}.csv"
    # save to temporary directory
    temp_file_path = os.path.join(temp_dir,out_file_name)
    cloud_df.to_csv(temp_file_path, index=False)
    # copy it into final local destination or S3
    final_output_path = _diff_scenes_output_paths(output_dir,out_file_name)
    _write_output(temp_file_path, final_output_path)

    return cloud_df