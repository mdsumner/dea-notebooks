# qaqc_tiles.py
"""
Processing functions for QA/QC
"""

import os
import glob
import pandas as pd
import numpy as np
import xarray as xr
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import datacube
import fsspec

from utils.general import (
    _extract_central_month_year,
    _check_for_duplicate_filenames,
    _check_missing_years_from_central_dates,
    _adjust_time_range,
    _get_start_end,
)
from utils.maths import _compute_stats_for_z_score, _z_score, _z_score_cube
from utils.io import _is_s3,_qaqc_summary_prod_output_paths,_write_output
from utils.dc import _extract_spatial_index, _get_lineage_ard_ids, _extract_gqa_and_fmask

from config.constants import individual_times_folder_descriptor, all_times_folder_descriptor, dea_prod_classes

# import column names 
from config.constants import (
    x_col, y_col,
    product_col, 
    dataset_id_col,
    variable_col,
    nan_count_col,
    nodata_value_col,
    nodata_count_col,
    total_missing_col,
    total_pixels_col,
    missing_ratio_col,
    past_missing_ratio_col,
    median_missing_ratio_col,
    mad_missing_ratio_col,
    mean_missing_ratio_col,
    stddev_missing_ratio_col,
    year_start_col,
    year_end_col,
    time_start_col,
    time_end_col,
    z_score_threshold_nodata_col,
    z_score_threshold_change_col,
    nodata_outlier_col,
    change_outlier_col,
    nodata_z_score_col,
    cat_change_z_score_col,
    cont_change_z_score_col,
    ard_lineage_ids_col,
    ard_lineage_count_col,
)


logging.basicConfig(
    level=logging.INFO,  
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)


def _simple_new_row(var, xy_combo=None):
    row = {variable_col: var}
    if xy_combo:
        row[x_col] = xy_combo[0]
        row[y_col] = xy_combo[1]
    return row



def _nodata_stats_one_slice(da, var, row=None, tile_id=None):
    """
    Extract missing data information for a given variable in an xarray dataset.
    """
    arr = da[var]
         
    nan_count = int(arr.isnull().sum().values)
    nodata = arr.attrs.get("nodata")

    if not np.isnan(arr.attrs.get("nodata")): # if no-data is a value other than nan (already counted above)
        nodata_value = int(nodata)
        nodata_count = np.count_nonzero(arr == nodata_value)
    else: 
        nodata_value = 'nan'
        nodata_count = 0 

    total_count = nan_count + nodata_count
    total_pixels = arr.size
    missing_ratio = total_count / total_pixels

    # add to row
    if not row:
        row = _simple_new_row(var)
    row[nan_count_col] = nan_count
    row[nodata_value_col] = nodata_value
    row[nodata_count_col] = nodata_count
    row[total_missing_col] = total_count
    row[total_pixels_col] = total_pixels
    row[missing_ratio_col] = missing_ratio

    if tile_id:
        row[dataset_id_col] = tile_id

    return row



def _class_ratio_one_slice(da, var, value):
    """
    Count the ratio of pixels having a specific value
    """
    arr = da[var]

    class_count = np.count_nonzero(arr == value)
    total_pixels = arr.size

    return class_count / total_pixels
    


def _process_product_one_tile_cube(product, complete_time_range, focus_time_range, xy_combo, z_scores_nodata=False, z_scores_change=False, modified_z_score=False):
    """
    Given a cube representing multiple time steps at one tile, returns no-data and change detection statistics using z-score.
    If the cube has only one time step. It is assumed that it's the time step of interest and no z-score related stats are computed, only a simple no-data ratio.
    """
    log = logging.getLogger(__name__)
    # individual instance every process to avoid issues accessing data
    dc = datacube.Datacube(
        app=f"{product}_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    ) 

    datasets = dc.find_datasets(product=product, time=complete_time_range) # these are all possible tiles across the whole grid and time range
    # limit datasets to specific tile 
    datasets = [ds for ds in datasets if _extract_spatial_index(ds)==xy_combo]
    
    # the grid is an extended one, and not all products use all the tiles
    # so, skip if x/y does not exist in product of interest, rtuner empty dataframe
    if len(datasets)==0:
        log.info(f"\nThis tile {xy_combo}, is not used in {product}\n")
        return pd.DataFrame()
        
    # get ID of dataset from time range of interest
    tile_id = max(datasets, key=lambda ds: ds.time.begin).id

    attempt = 1
    while True:  # while attempt <= 20:
        try:
            # join into cube
            combined_all = xr.concat([dc.load(datasets=[ds]) for ds in datasets], dim='time').sortby('time')
            break
        except Exception as e:
            log.info(f"\nError on attempt {attempt}: {e}\n")
            attempt += 1
            log.info(f"\nTry n.{attempt} for accessing {product}, {complete_time_range}, {xy_combo}...\n")
            continue

    # find the index of cube's time dimension that matches the time step within the range of interest provided
    focus_start = np.datetime64(focus_time_range[0])
    focus_end = np.datetime64(focus_time_range[1])
    idxs = np.where((combined_all['time'].values >= focus_start) &
                    (combined_all['time'].values <= focus_end))[0]
    if len(idxs) != 1:
        raise ValueError(f"Expected exactly one time step in {focus_time_range}, found {len(idxs)}.")
    focus_time_index = idxs[0] # this is the index within the cube's time dimension corresponding to time step on which QAQC analysis focuses on
    
    rows = []  # collect rows of output df as dictionaries

    # ---------------------------------------------------------------------------------------------
    # ---------------------------------------------------------------------------------------------

    # if only one time step, assumed it's only the current time step of interest, return only no-data count
    if len(combined_all.time) == 1: 
        log.info(f"\nOnly one time step, proceed with simple no-data count, {product} {complete_time_range} {xy_combo}\n")
        for var in combined_all.data_vars:
            new_row = _simple_new_row(var, xy_combo)
            new_row = _nodata_stats_one_slice(combined_all, var, new_row, tile_id)
            rows.append(new_row)
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------------------------------------
    # ---------------------------------------------------------------------------------------------

    # more than one time step: get stats to compute z score
    
    for var in combined_all.data_vars:
        new_row = _simple_new_row(var, xy_combo)
        
        # for z-score of no data is the same procedure, whether product is categorical or continuos 
        if z_scores_nodata:
            log.info(f"\nZ score for no-data. Band: {var} -- {xy_combo}\n")
            # get nodata for time step of interest
            new_row = _nodata_stats_one_slice(combined_all.isel(time=focus_time_index), var, new_row, tile_id) 
    
            # add median, MAD, and list of nodata count other time steps
            nodata_ratios_others = [
                _nodata_stats_one_slice(combined_all.isel(time=i), var)[missing_ratio_col] # get only key of interes from the row dictionary
                for i in range(len(combined_all.time)) if i != focus_time_index # selecting "other time steps", which are the reference for deciding 
            ]
            values_list, median_mean, mad_stddev = _compute_stats_for_z_score(nodata_ratios_others, modified_z_score)
            if modified_z_score:
                new_row[past_missing_ratio_col], new_row[median_missing_ratio_col], new_row[mad_missing_ratio_col] = values_list, median_mean, mad_stddev
            else:
                new_row[past_missing_ratio_col], new_row[mean_missing_ratio_col], new_row[stddev_missing_ratio_col] = values_list, median_mean, mad_stddev
    
            # add z score 
            new_row[nodata_z_score_col.format('modified' if modified_z_score else 'standard')] = _z_score(new_row[missing_ratio_col], median_mean, mad_stddev, modified_z_score)

        # ---------------------------------------------------------------------------------------------
        
        if z_scores_change:
            # classes z score for categorical product
            if product in dea_prod_classes.keys(): # all categorical products should be included in the dictionary
                log.info(f"\nMultiple time steps, categorical data, compute z score per class and then average into one value -- Band: {var} {xy_combo}\n")
                # get classes in the cube (current step and others)
                tot_classes = np.unique(combined_all[var])
                # remove no-data value, already counted above
                nodata_value = combined_all[var].attrs.get("nodata")
                if np.isnan(nodata_value): 
                    tot_classes = [c for c in tot_classes if not np.isnan(c)] # check is np.isnan() because more robust than `== nodata_value` or `== np.nan`
                else:
                    tot_classes = [c for c in tot_classes if c != nodata_value]      
    
                # list to store z scores of each class
                list_z_scores = []
    
                # compute z score for each class
                for c in tot_classes:
                    class_ratios_others = [
                        _class_ratio_one_slice(combined_all.isel(time=i), var, c)
                        for i in range(len(combined_all.time)) if i != focus_time_index
                    ]
                    _, median_mean, mad_stddev = _compute_stats_for_z_score(class_ratios_others, modified_z_score)
                    
                    list_z_scores.append(
                        _z_score(_class_ratio_one_slice(combined_all.isel(time=focus_time_index), var, c),
                                          median_mean,
                                          mad_stddev,
                                          modified_z_score,
                                         )
                    )
                # add average z score to the row
                new_row[cat_change_z_score_col.format('modified' if modified_z_score else 'standard')] = np.mean(list_z_scores) # not using np.nanmean to allow raising error in case nan values find their way into the list because of bugs upstream
    
            # ---------------------------------------------------------------------------------------------
    
            # z score for pixel value change detection (no-dat is included to pick pixels' shifts in data/no-data)
            else:
                log.info(f"\nMultiple time steps, continuous data, compute z score per pixel and then average into one value -- Band: {var} -- {xy_combo}\n")
                new_row[cont_change_z_score_col.format('modified' if modified_z_score else 'standard')] = _z_score_cube(combined_all, var, focus_time_index, modified_z_score)

        rows.append(new_row)

        # ---------------------------------------------------------------------------------------------
    
    return pd.DataFrame(rows)



def _process_tile_one_time_range(
    product, 
    time_range, 
    xy_combo, 
    temp_dir, 
    all_ranges_list=None, 
    z_scores_nodata=False, 
    z_scores_change=False, 
    modified_z_score=False, 
    previous_steps=0, 
    post_steps=0, 
    save_temp=True
):
    """
    Processes a single product over a specified time range and tile. 
    If required, includes computing the z-score calculated from a series of time steps before and/or after the time step of interest,
    (for both no-data and categorical classes)
    Saves a CSV file with missing data statistics for each dataset and band in the time range.
    """
    # first log
    log = logging.getLogger(__name__)
    input_params = locals()
    log.info(f"\nProcess tile using parameters {input_params}\n")

    # compute z-scores if we have ranges AND at least one of the flags is True
    if all_ranges_list and (z_scores_nodata or z_scores_change):
        # adjust time range to include previous and/or following time steps
        complete_time_range = _adjust_time_range(all_ranges_list, time_range, previous_steps, post_steps)
        log.info(f"\nCalculating {'modified' if modified_z_score else 'standard'} Z score for [{xy_combo},{time_range}], range of reference plus time step of interest: {complete_time_range}\n")
    else: # if z scores not needed, just count no-data
        log.info(f"\nSkipping {'modified' if modified_z_score else 'standard'} Z score for [{xy_combo},{time_range}]\n")
        complete_time_range = time_range # because only time step, this will trigger simple nodata count

    df_one_tile = _process_product_one_tile_cube(product, complete_time_range, time_range, xy_combo, z_scores_nodata, z_scores_change, modified_z_score)

    # add columns with fixed values across all rows
    # this is done for every tile instead of the merged dataset in main py script for compatibility with argo pipeline
    df_one_tile[product_col] = product

    year_start, year_end, time_start, time_end = _get_start_end(time_range)
    df_one_tile[time_start_col] = time_start
    df_one_tile[time_end_col] = time_end
    df_one_tile[year_start_col] = year_start
    df_one_tile[year_end_col] = year_end

    # each tile is saved in a temporary directory and joined later in the pipeline
    _, _, time_start, time_end = _get_start_end(time_range)
    _, temp_output = _qaqc_summary_prod_output_paths(product,individual_times_folder_descriptor,temp_dir,time_start,time_end,xy_combo)
    if save_temp:
        df_one_tile.to_csv(temp_output, index=False)
    log.info(f"\n[{xy_combo},{time_range}]: Saved intermediary CSV to temporary path: {temp_output}\n")
    
    return df_one_tile, temp_output



def _merge_all_times_outputs(product, temp_dir, output_dir, z_score_threshold_nodata=None, z_score_threshold_changedetection=None, modified_z_score=False, lineage_ard_products=None):
    """
    Merges all individual time range CSVs into a single output.
    Use lineage_ard_products for datasets that do not include lineage (e.g. Land Cover) 
    """
    log = logging.getLogger(__name__)
    is_s3 = _is_s3(output_dir)

    # get list of all dataframes of all time steps of interest
    if is_s3:
        # S3 bucket
        individual_dir, _ = _qaqc_summary_prod_output_paths(product, individual_times_folder_descriptor, output_dir) #individual times folder path
        fs, individual_path = fsspec.core.url_to_fs(individual_dir)  # setup filesystem and path for individual CSVs

        csv_pattern = f"{individual_path}/{product}_*.csv"
        all_csvs = sorted(fs.glob(csv_pattern))
        if not all_csvs:
            raise FileNotFoundError(f"\nNo CSV files found for product '{product}' in {individual_dir}\n")

        list_df = []
        for csv in all_csvs:
            log.info(f'\nMerging outputs for {product}. Loading: {csv}\n')
            with fs.open(csv, "rt") as f:
                list_df.append(pd.read_csv(f))
    else:
        # local filesystem
        individual_dir, _ = _qaqc_summary_prod_output_paths(product, individual_times_folder_descriptor, temp_dir) #individual times folder path
        individual_files_pattern = os.path.join(individual_dir, f"{product}_*.csv")
        all_csvs = sorted(glob.glob(individual_files_pattern))
        if not all_csvs:
            raise FileNotFoundError(f"\nNo CSV files found for product '{product}' in {temp_dir}\n")
        
        all_central_months = [_extract_central_month_year(fname) for fname in all_csvs]

        _check_for_duplicate_filenames(all_csvs)
        _check_missing_years_from_central_dates(all_central_months)

        list_df = []
        for csv in all_csvs:
            log.info(f'\nMerging outputs for {product}. Loading: {csv}\n')
            list_df.append(pd.read_csv(csv))

    # concatenate individual time steps dataframes
    joined = pd.concat(list_df, ignore_index=True)

    if z_score_threshold_nodata:
        log.info('\nFinding outliers for no-data...\n')
        # add threshold in the output dataframe
        joined[z_score_threshold_nodata_col] = z_score_threshold_nodata
        # outlier column --> 1==outlier, 0==not outlier  
        joined[nodata_outlier_col] = (
            (joined[nodata_z_score_col.format('modified' if modified_z_score else 'standard')].abs() > z_score_threshold_nodata) |
            (joined[missing_ratio_col] > 0.9) # if more than 90% pixels are missing, set as outlier anyway
        ).astype(int)


    if z_score_threshold_changedetection:
        log.info('\nFinding outliers for change detection of values...\n')
        joined[z_score_threshold_change_col] = z_score_threshold_changedetection
        joined[change_outlier_col] = (
            (joined[cat_change_z_score_col.format('modified' if modified_z_score else 'standard')].abs() > z_score_threshold_changedetection).astype(int)
            if cat_change_z_score_col.format('modified' if modified_z_score else 'standard') in joined.columns
            else (joined[cont_change_z_score_col.format('modified' if modified_z_score else 'standard')].abs() > z_score_threshold_changedetection).astype(int)
        )
    
    if z_score_threshold_nodata or z_score_threshold_changedetection:
        # extract metadata from upstream ARD scenes
        log.info('\nAdding lineage ARD metadata...\n')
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
        extra_cols = _extract_gqa_and_fmask(
            joined,
            nodata_outlier_col = nodata_outlier_col if z_score_threshold_nodata else None, 
            change_outlier_col = change_outlier_col if z_score_threshold_changedetection else None,
        )
        for col, values in extra_cols.items():
            joined[col] = values

    # sort df 
    joined = joined.sort_values([variable_col, x_col, y_col])

    # save in temp dir
    output_file = f'all-times-no-data-count-{product}.csv'
    temp_output = os.path.join(temp_dir, output_file)
    joined.to_csv(temp_output, index=False)

    # determine final output path
    _, output_file_path = _qaqc_summary_prod_output_paths(product, all_times_folder_descriptor, output_dir)

    log.info(f"\nWriting merged CSV to {output_file_path}\n")
    _write_output(temp_output, output_file_path) # save in final destination

    return joined