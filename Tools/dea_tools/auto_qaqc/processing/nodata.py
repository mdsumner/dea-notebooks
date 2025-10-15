# nodata.py
"""
Processing functions for missing data QA/QC
"""

import os
import glob
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import datacube
import fsspec

from utils.general import (
    _extract_central_month_year,
    _check_for_duplicate_filenames,
    _check_missing_years_from_central_dates,
    _five_previous_time_ranges,
    _get_start_end,
    _scan_classes,
)
from utils.maths import _compute_median_mad, _modified_z_score
from utils.io import _is_s3,_nodata_output_paths,_write_output
from utils.dc import _extract_spatial_index, _get_lineage_ard_ids

from config.constants import individual_times_folder_descriptor, all_times_folder_descriptor, dea_prod_classes

# import column names 
from config.constants import (
    x_col, y_col, path_col, row_col,
    product_col, 
    dataset_id_col,
    variable_col,
    nan_count_col,
    nodata_value_col,
    nodata_count_col,
    total_missing_col,
    total_pixels_col,
    missing_ratio_col,
    year_start_col,
    year_end_col,
    time_start_col,
    time_end_col,
    z_score_threshold_col,
    outlier_col,
    nodata_z_score_col,
    ard_lineage_ids_col,
    ard_lineage_count_col,
    gqa_mean_list_col,
    gqa_mean_mean_col,
    fmask_clear_list_col,
    fmask_clear_mean_col,
    fmask_cloud_list_col,
    fmask_cloud_mean_col,
    fmask_water_list_col,
    fmask_water_mean_col,
    fmask_cloud_shadow_list_col,
    fmask_cloud_shadow_mean_col,
    fmask_snow_list_col,
    fmask_snow_mean_col,
    categ_classes_ratio_col,
)

logging.basicConfig(
    level=logging.INFO,  
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)


def _process_product_one_time_range_core(product, time_range, temp_dir, save_temp=True, doing_previous_steps=False):
    """
    Processes a single product over a specified time range.
    Saves a CSV file with missing data statistics for each dataset and band in the time range.
    """
    log = logging.getLogger(__name__)

    # individual instance every process to avoid issues accessing data
    dc = datacube.Datacube(
        app=f"{product}_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    ) 

    datasets = dc.find_datasets(product=product, time=time_range)
    total_ds = len(datasets)

    year_start, year_end, time_start, time_end = _get_start_end(time_range)

    rows = []  # collect rows of output df as dictionaries

    for idx, ds in enumerate(datasets, 1):
        attempt = 1

        while True:  # while attempt <= 20:
            try:  # sometimes reading the datasets from S3 fails (probably too many requests)
                if not df[dataset_id_col].isin([str(ds.id)]).any():  # add dataset only if not already there
                    data = dc.load(datasets=[ds])
                    ds_pos = _extract_spatial_index(ds) # returns a dictionary
                    
                    x = ds_pos.get(x_col, np.nan) # get a key from the dictionary
                    y = ds_pos.get(y_col, np.nan)
                    path = ds_pos.get(path_col, np.nan)
                    row = ds_pos.get(row_col, np.nan)

                    for var in list(data.data_vars):  # iterate all the bands
                        arr = data[var]

                        nan_count = int(arr.isnull().sum().values)
                        raw_nodata = arr.attrs.get("nodata")
                        try:  # try converting to number
                            nodata_value = float(raw_nodata)
                            nodata_count = np.count_nonzero(arr == nodata_value) #int((arr == nodata_value).sum().values)
                        except: 
                            nodata_value = np.nan
                            nodata_count = 0  # already counted in nan_count anyway

                        total_count = nan_count + nodata_count
                        total_pixels = arr.size
                        missing_ratio = total_count / total_pixels

                        new_row = {
                                product_col: product,
                                dataset_id_col: str(ds.id),
                                variable_col: var,
                                nan_count_col: nan_count,
                                nodata_value_col: nodata_value,
                                nodata_count_col: nodata_count,
                                total_missing_col: total_count,
                                total_pixels_col: total_pixels,
                                missing_ratio_col: missing_ratio,
                                year_start_col: year_start,
                                year_end_col: year_end,
                                time_start_col: time_start,
                                time_end_col: time_end,
                                x_col: x,
                                y_col: y,
                                path_col: path,
                                row_col: row,
                            }

                        if product in dea_prod_classes.keys(): # if product if categorical (i.e. it's a  classification) 
                            for c in dea_prod_classes[product][var]:
                                new_row[f'{categ_classes_ratio_col}{c}'] = np.count_nonzero(arr==c) / total_pixels
                        rows.append(new_row)        
                    
                    if doing_previous_steps:
                        log.info(f"Processing previous year, for finding outliers --> {product} {time_range}: Processed tile {idx}/{total_ds} ({ds_pos})")
                    else:
                        log.info(f"{product} {time_range}: Processed tile {idx}/{total_ds} ({ds_pos})")

                break

            except:
                attempt += 1
                log.info(f"Try n.{attempt} for accessing {product}, {time_range}, {idx}/{total_ds}...")
                continue

    
    # convert rows to DataFrame
    df = pd.DataFrame(rows)

    if x_col in df.columns and y_col in df.columns:
        df = df.sort_values([x_col, y_col])
    elif path_col in df.columns and row_col in df.columns:
        df = df.sort_values([path_col, row_col])

    if save_temp == True: 
        # intermediary files (each individual time step) will be saved in temporary folder
        temp_output = os.path.join(temp_dir, f"{product}_{time_start}_{time_end}.csv".replace(":", "-"))
        df.to_csv(temp_output, index=False)
        log.info(f"\n\n_process_product_one_time_range_core() --- {product},{time_range}: Saved intermediary CSV to temporary path: {temp_output}\n\n")
        return temp_output # this is needed for then merging into one df of all time steps of interest

    else: # this is needed for _process_product_one_time_range
        return df



def _process_product_one_time_range(product, time_range, temp_dir, all_ranges_list=None, z_scores=False):
    """
    Processes a single product over a specified time range. 
    If required, includes computing the modified z-score calculated from previous five years, or all previous years if fewer than five (for both no-data and categorical classes)
    Saves a CSV file with missing data statistics for each dataset and band in the time range.
    """
    # first log
    log = logging.getLogger(__name__)
    input_params = locals()
    run_id = f"[{product}] [{time_range}]"
    log.info(f"{run_id}: Using parameters {input_params}\n\n")

    # ---------------------------------------------------------------------
    
    # if z scores not needed, just run core and return
    if not (all_ranges_list and z_scores):
        log.info(f"Skipping modified Z score for {run_id}\n\n")
        return _process_product_one_time_range_core(product, time_range, temp_dir)

    # ---------------------------------------------------------------------
    
    # get previous ranges
    previous_ranges = _five_previous_time_ranges(all_ranges_list, time_range)

    # calculate modified z score
    log.info(f"Calculating modified Z score for [{run_id}], using {previous_ranges}\n\n")

    with ThreadPoolExecutor(max_workers=len(previous_ranges)) as executor:
        futures = [
            executor.submit(_process_product_one_time_range_core, product, step, temp_dir, False, True)
            for step in previous_ranges
        ]
        list_df = [f.result() for f in futures]

    # join all df from previous time steps
    df_all_prev = pd.concat(list_df, ignore_index=True)

    if x_col in df_all_prev.columns and y_col in df_all_prev.columns:
        group_cols = [x_col, y_col, variable_col]
    elif path_col in df_all_prev.columns and row_col in df_all_prev.columns:
        group_cols = [path_col, row_col, variable_col]

    # ---------------------------------------------------------------------

    # compute median and mad per group, the function applied below returns a series including median and MAD of missing data pixels for previous years, 
    # and include also the list of number of missing data pixels in each previous year considered
    stats_missing = (
        df_all_prev.groupby(group_cols)
        .apply(lambda g: _compute_median_mad(g[missing_ratio_col], analysis_type='no_data_count'))
        .reset_index() # reset index to avoid nested index,  required for merge on=group_cols
    )

    df_current = _process_product_one_time_range_core(product, time_range, temp_dir, save_temp=False)

    # merge previous stats (median, MAD) into current df to calculate modified z-score
    df_merged = pd.merge(df_current, stats_missing, on=group_cols, how="left")

    # add modified z score to columns (for no-data) 
    df_merged[nodata_z_score_col] = df_merged.apply(
        lambda row: _modified_z_score(
            row[missing_ratio_col],          # current year value
            row[median_missing_ratio_col],   # past median
            row[mad_missing_ratio_col]       # past MAD
        ),
        axis=1
    )

    # ---------------------------------------------------------------------
    # xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    # -------- WORK IN PROGRESS ---------------------------

    # for each tile, identify how many classes exist in the previous 5 time steps and current one,
    # later, only the number of classes exiting at least in one time step will be included in the tile's mean z score across all classes
    classes_present = _scan_classes(pd.concat([df_all_prev,df_current], ignore_index=True), group_cols, startswith_key=categ_classes_ratio_col)



    

    # identify all class ratio columns
    class_ratio_cols_all = [
        c for c in df_all_prev.columns  # any df is the same, if categorical product, all classes added to columns
        if isinstance(c, str) and c.startswith(categ_classes_ratio_col)
    ]
    
    if class_ratio_cols_all: # this condition is true only if product is categorical, otherwise those columns wouldn't exist
        
        # find columns that are all zeros in previous years
        zero_prev = [
            c for c in class_ratio_cols_all
            if df_all_prev[c].fillna(0).abs().sum() == 0.0
        ]
    
        # find columns that are all zeros in current year
        zero_curr = [
            c for c in class_ratio_cols_all
            if (c in df_current.columns) and (df_current[c].fillna(0).abs().sum() == 0.0)
        ]
    
        # Columns zero in both previous and current years
        zero_both = sorted(set(zero_prev).intersection(zero_curr))
    
        # Keep only classes with any non-zero ratio
        class_ratio_cols = [c for c in class_ratio_cols_all if c not in zero_both]
    
        # Compute stats and z-scores only if there are non-zero classes
        if class_ratio_cols:
            stats_classes = (
                df_all_prev.groupby(group_cols, dropna=False)[class_ratio_cols]
                .apply(lambda g: pd.Series({
                    'medians': [
                        _compute_median_mad(g[c], 'categorical_count')['median']
                        for c in class_ratio_cols
                    ],
                    'mads': [
                        _compute_median_mad(g[c], 'categorical_count')['mad']
                        for c in class_ratio_cols
                    ],
                }))
                .reset_index()
            )
    
            # Merge stats into df
            df_merged = pd.merge(df_merged, stats_classes, on=group_cols, how='left')
    
            # Compute mean modified Z-score across classes
            df_merged['mean_zscore_all_classes'] = df_merged.apply(
                lambda row: np.nanmean([
                    _modified_z_score(row[c], row['medians'][i], row['mads'][i])
                    for i, c in enumerate(class_ratio_cols)
                    if not pd.isna(row[c])
                ]) if isinstance(row.get('medians'), list) and isinstance(row.get('mads'), list) else np.nan,
                axis=1
            )
    
            # Drop helper columns
            df_merged.drop(columns=['medians', 'mads'], errors='ignore', inplace=True)
    
        # Drop all-zero columns from final output
        if zero_both:
            df_merged.drop(columns=zero_both, errors='ignore', inplace=True)

    # xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    # ---------------------------------------------------------------------

    # intermediary files (each individual time step) will be saved in temporary folder (this must be the same logic of _process_product_one_time_range_core)
    time_start = time_range[0]  # e.g. '1987-01-01'
    time_end = time_range[1]  # e.g. '1987-12-31'

    temp_output = os.path.join(temp_dir, f"{product}_{time_start}_{time_end}.csv".replace(":", "-"))
    df_merged.to_csv(temp_output, index=False)
    log.info(f"[{run_id}]: Saved intermediary CSV to temporary path: {temp_output}\n\n")
    
    return temp_output



def _extract_gqa_and_fmask(df):
    """
    For each row in df['ard_lineage_ids'] generated in processing/nodata.py, extract:
      - list and mean of gqa:mean_xy
      - list and mean of fmask values
    Returns four lists, to be added as columns in df
    """
    dc = datacube.Datacube(app='extract_gqa_and_fmask')
    
    # prepare lists that will be used to populate df, with None as value all rows initially
    n = len(df)
    gqa_lists, gqa_mean = [None]*n, [None]*n
    clear_lists, clear_mean = [None]*n, [None]*n
    cloud_lists, cloud_mean = [None]*n, [None]*n
    water_lists, water_mean = [None]*n, [None]*n
    shadow_lists, shadow_mean = [None]*n, [None]*n
    snow_lists, snow_mean = [None]*n, [None]*n

    for idx, row in df.iterrows():
        if row[outlier_col] != 1:
            continue  # skip non-outliers

        ids = row[ard_lineage_ids_col]
        gqa_vals, clear_vals, cloud_vals, water_vals, shadow_vals, snow_vals = [], [], [], [], [], []

        for i in ids:
            props = dc.index.datasets.get(i).metadata_doc['properties']
            gqa_vals.append(props['gqa:mean_xy'])
            clear_vals.append(props['fmask:clear'])
            cloud_vals.append(props['fmask:cloud'])
            water_vals.append(props['fmask:water'])
            shadow_vals.append(props['fmask:cloud_shadow'])
            snow_vals.append(props['fmask:snow'])

        # add outlier metadata in the lists at same position of corresponding df row
        gqa_lists[idx] = gqa_vals
        clear_lists[idx] = clear_vals
        cloud_lists[idx] = cloud_vals
        water_lists[idx] = water_vals
        shadow_lists[idx] = shadow_vals
        snow_lists[idx] = snow_vals

        # convert to floats, to avoid dtype error
        gqa_vals = np.array(gqa_vals, dtype='float64')
        clear_vals = np.array(clear_vals, dtype='float64')
        cloud_vals = np.array(cloud_vals, dtype='float64')
        water_vals = np.array(water_vals, dtype='float64')
        shadow_vals = np.array(shadow_vals, dtype='float64')
        snow_vals = np.array(snow_vals, dtype='float64')

        # add mean values
        gqa_mean[idx] = np.nanmean(gqa_vals)
        clear_mean[idx] = np.nanmean(clear_vals)  
        cloud_mean[idx] = np.nanmean(cloud_vals)  
        water_mean[idx] = np.nanmean(water_vals)  
        shadow_mean[idx] = np.nanmean(shadow_vals)  
        snow_mean[idx] = np.nanmean(snow_vals)  

    return {
        gqa_mean_list_col: gqa_lists,
        gqa_mean_mean_col: gqa_mean,
        fmask_clear_list_col: clear_lists,
        fmask_clear_mean_col: clear_mean,
        fmask_cloud_list_col: cloud_lists,
        fmask_cloud_mean_col: cloud_mean,
        fmask_water_list_col: water_lists,
        fmask_water_mean_col: water_mean,
        fmask_cloud_shadow_list_col: shadow_lists,
        fmask_cloud_shadow_mean_col: shadow_mean,
        fmask_snow_list_col: snow_lists,
        fmask_snow_mean_col: snow_mean,
    }



def _merge_all_times_outputs(product, temp_dir, output_dir, z_score_threshold=None, lineage_ard_products=None):
    """
    Merges all individual time range CSVs into a single output.
    Automatically handles local filesystem or S3 based on output_dir.
    Use lineage_ard_products for datasets that do not include lineage (e.g. Land Cover) 
    """
    log = logging.getLogger(__name__)
    is_s3 = _is_s3(output_dir)

    if is_s3:
        # S3 bucket
        individual_dir, _ = _nodata_output_paths(product, individual_times_folder_descriptor, output_dir) #individual times folder path
        fs, individual_path = fsspec.core.url_to_fs(individual_dir)  # setup filesystem and path for individual CSVs

        csv_pattern = f"{individual_path}/{product}_*_*.csv"
        all_csvs = sorted(fs.glob(csv_pattern))
        if not all_csvs:
            raise FileNotFoundError(f"No CSV files found for product '{product}' in {individual_dir}")

        list_df = []
        for csv in all_csvs:
            log.info(f'Merging outputs for {product}. Loading: {csv}\n\n')
            with fs.open(csv, "rt") as f:
                list_df.append(pd.read_csv(f))

    else:
        # local filesystem
        individual_files_pattern = os.path.join(temp_dir, f"{product}_*_*.csv")
        all_csvs = sorted(glob.glob(individual_files_pattern))
        if not all_csvs:
            raise FileNotFoundError(f"No CSV files found for product '{product}' in {temp_dir}")
        
        all_central_months = [_extract_central_month_year(fname) for fname in all_csvs]

        _check_for_duplicate_filenames(all_csvs)
        _check_missing_years_from_central_dates(all_central_months)

        list_df = []
        for csv in all_csvs:
            log.info(f'Merging outputs for {product}. Loading: {csv}\n\n')
            list_df.append(pd.read_csv(csv))

    # concatenate individual time steps dataframes
    joined = pd.concat(list_df, ignore_index=True)
    
    if z_score_threshold:
        # add threshold in the output dataframe
        joined[z_score_threshold_col] = z_score_threshold
        # outlier column --> 1==outlier, 0==not outlier
        log.info('Find outliers')
        # create outlier column
        joined[outlier_col] = (joined[nodata_z_score_col].abs() > z_score_threshold).astype(int)

        # extract metadata from upstream ARD scenes if outlier detected 
        log.info('Adding lineage ARD metadata')
        # get IDs of lineage ARD scenes
        joined[ard_lineage_ids_col] = joined.apply(
            lambda row: _get_lineage_ard_ids(
                deriv_tile_id=row[dataset_id_col],
                ard_products=lineage_ard_products,
                start_date=row[time_start_col], 
                end_date=row[time_end_col]
            ),
            axis=1
        )
        # get how many these ARD scenes are 
        joined[ard_lineage_count_col] = joined[ard_lineage_ids_col].apply(len)
        
        # get gqa and fmask of lineage ARD and add to columns
        extra_cols = _extract_gqa_and_fmask(joined)
        for col, values in extra_cols.items():
            joined[col] = values

    # sort df 
    if x_col in joined.columns and y_col in joined.columns:
        joined = joined.sort_values([variable_col, x_col, y_col])
    elif path_col in joined.columns and row_col in joined.columns:
        joined = joined.sort_values([variable_col, path_col, row_col])

    # save in temp dir
    output_file = f'all-times-no-data-count-{product}.csv'
    temp_output = os.path.join(temp_dir, output_file)
    joined.to_csv(temp_output, index=False)

    # determine final output path
    _, output_file_path = _nodata_output_paths(product, all_times_folder_descriptor, output_dir)

    log.info(f"Writing merged CSV to {output_file_path}\n\n")
    _write_output(temp_output, output_file_path) # save in final destination

    return joined



def _nodata_same_for_all_bands(
    df, 
    temp_dir,
    output_dir,
    exclude_band=None, # e.g. for FCP is 'qa', for geoMAD is 'count', these are values we don't expect any pixels being no-data 
):
    """
    Checks consistency of missing data across bands for each dataset.
    """
    log = logging.getLogger(__name__)

    # check exclude_band exists in the column that lists all dataset variables
    if exclude_band is not None and exclude_band not in df[variable_col].unique():
        raise ValueError(f"Exclude_band '{exclude_band}' not found in column '{variable_col}'")

    all_ids = df[dataset_id_col].unique() # get all IDs of the datasets (tiles)

    if exclude_band: # if the input include a band to treat independently from the rest
        non_excluded = df[df[variable_col] != exclude_band] # select all rows except the ones with variable/band to exclude
        excluded = df[df[variable_col] == exclude_band] # select only the rows with the band to consider independently

        # check that all "normal" bands have same amount of no-data pixels (e.g. check that red, green, blue, NIR, etc  ave same amount of missing data)
        non_excluded_consistent = (
            non_excluded.groupby(dataset_id_col)[total_missing_col]
            .nunique() # take the unique no-data pixels counts
            .eq(1) # check that there is only one unique number (i.e., all bands have same number of nodata pixels)
        )

        excluded_consistent = (
            excluded.groupby(dataset_id_col)[total_missing_col]
            .first()
            .eq(0) # there shouldn't be any nodata in quality-related bands, return True if no-data count is zero
        )

        result_df = pd.DataFrame({
            'non_excluded_consistent': non_excluded_consistent.reindex(all_ids, fill_value=False), # True if all non-excluded bands have same no-data count
            'excluded_consistent': excluded_consistent.reindex(all_ids, fill_value=False) # True if excluded band has zero no-data
        })
        
    else:
        result_df = pd.DataFrame({
            'non_excluded_consistent': df.groupby(dataset_id_col)[total_missing_col].nunique().eq(1),
            'excluded_consistent': True # assign all True, basically skip the excluded band analysis
        })

    
    # IDs where either consistency check fails: (non-excluded bands have equal counts) AND (excluded has no missing data) must both hold
    failed_ids = result_df[~(result_df.all(axis=1))].index

    if failed_ids.empty:
        return True # all good
        
    else: # the rows where the check fails are extracted and saved as a CSV
        log.info('Some datasets have different number of no-data pixels across their bands, check output csv for more information')
        failed_rows = df[df[dataset_id_col].isin(failed_ids)]
        product = failed_rows[product_col].iloc[0]
        t_start, t_end = failed_rows[time_start_col].iloc[0].replace('/',''), failed_rows[time_end_col].iloc[0].replace('/','')
        filename = f"{product}_{t_start}_{t_end}_nodata_consistency_issues.csv"
        temp_filepath = os.path.join(temp_dir,filename)
        failed_rows.to_csv(temp_filepath, index=False)
        # move file to final directory
        if _is_s3(output_dir):
            output_file_path = f"{output_dir}/{filename}"
        else:
            output_file_path = os.path.join(output_dir, filename)
        _write_output(temp_filepath,output_file_path)
        return False