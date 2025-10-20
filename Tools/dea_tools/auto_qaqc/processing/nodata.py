# nodata.py
"""
Processing functions for QA/QC
"""

import os
import glob
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import datacube
import fsspec

from utils.general import (
    _extract_central_month_year,
    _check_for_duplicate_filenames,
    _check_missing_years_from_central_dates,
    _adjust_time_range_with_previous,
    _get_start_end,
)
from utils.maths import _compute_median_mad, _modified_z_score, _modified_z_score_cube
from utils.io import _is_s3,_nodata_output_paths,_write_output
from utils.dc import _extract_spatial_index, _get_lineage_ard_ids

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
    year_start_col,
    year_end_col,
    time_start_col,
    time_end_col,
    z_score_threshold_col,
    outlier_col,
    nodata_z_score_col,
    cat_change_z_score_col,
    cont_change_z_score_col,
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
)

logging.basicConfig(
    level=logging.INFO,  
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)



def _nodata_stats_one_slice(da, var, xy_combo, tile_id=None, row=None):
    """
    Extract missing data information for a given variable in an xarray dataset.
    If `row` is provided, update it with new keys (skip existing ones).
    If `row` is None, create a new dictionary.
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

    new_data = {
        variable_col: var,
        nan_count_col: nan_count,
        nodata_value_col: nodata_value,
        nodata_count_col: nodata_count,
        total_missing_col: total_count,
        total_pixels_col: total_pixels,
        missing_ratio_col: missing_ratio,
        x_col: xy_combo[0],
        y_col: xy_combo[1],
    }
    if tile_id:
        new_data[dataset_id_col] = tile_id

    # this flexible feature below is not currently used by any part of the pipeline, but could be useful in the future
    if row is None: # row item not provided, return the new data extracted above
        row = new_data
    else: # if row exists, update only missing keys
        for k, v in new_data.items():
            if k not in row:
                row[k] = v

    return row



def _class_ratio_one_slice(da, var, value):
    """
    Count the ratio of pixels having a specific value
    """
    arr = da[var]

    class_count = np.count_nonzero(arr == value)
    total_pixels = arr.size

    return class_count / total_pixels
    


def _process_product_one_tile_cube(product, time_range, xy_combo):
    """
    Given a cube representing multiple time steps at one tile, returns no-data and change detection statistics using modified z-score.
    If the cube has only one time step. It is assumed that it's the time step of interest and no z-score related stats are computed, only a simple no-data ratio.
    """
    log = logging.getLogger(__name__)

    # individual instance every process to avoid issues accessing data
    dc = datacube.Datacube(
        app=f"{product}_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    ) 

    datasets = dc.find_datasets(product=product, time=time_range) # these are all possible tiles across the whole grid and time range

    # limit datasets to specific tile 
    attempt = 1
    while True:  # while attempt <= 20:
        try: # sometimes reading the datasets from S3 fails (probably too many requests)
            datasets = [ds for ds in datasets if _extract_spatial_index(ds)==xy_combo]
            # get ID of dataset from time range of interest(i.e. NOT the previous years tiles)
            tile_id = max(datasets, key=lambda ds: ds.time.begin).id
            break # stop while loop 
        except:
            attempt += 1
            log.info(f"Try n.{attempt} for accessing {product}, {time_range}, {xy_combo}...")
            continue
        
    # join into cube
    combined_all = xr.concat([dc.load(datasets=datasets[i]) for i in range(len(datasets))], dim='time').sortby('time')

    rows = []  # collect rows of output df as dictionaries

    # ---------------------------------------------------------------------------------------------
    # ---------------------------------------------------------------------------------------------

    # if only one time step, assumed it's only the current time step of interest, return only no-data count
    if len(combined_all.time) == 1: 
        log.info(f"\nOnly one time step, proceed with simple no-data count, {product} {time_range} {xy_combo}\n")
        for var in combined_all.data_vars:
            new_row = _nodata_stats_one_slice(combined_all, var, xy_combo, tile_id)
            rows.append(new_row)
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------------------------------------
    # ---------------------------------------------------------------------------------------------
   
    # more than one time step: get stats to compute z score
    
    # for z-score of no data is the same procedure, whether product is categorical or continuos 
    for var in combined_all.data_vars:
        log.info(f"\n Modified z score for no-data. Band: {band} -- {xy_combo}\n")
        # get nodata current year
        new_row = _nodata_stats_one_slice(combined_all.isel(time=-1), var, xy_combo, tile_id) # time -1 is most recent so time step of interest (i.e. no one of the previous teps to compute z score)

        # add median, MAD, and list of nodata count previous years to row
        nodata_ratios_previous = [
            _nodata_stats_one_slice(combined_all.isel(time=i), var, xy_combo)[missing_ratio_col] # get only key of interes from the row dictionary
            for i in range(len(combined_all.time)-1) # do not include last time step (i.e. we take only past steps)
        ]
        values_list, median, mad = _compute_median_mad(nodata_ratios_previous)
        new_row[past_missing_ratio_col], new_row[median_missing_ratio_col], new_row[mad_missing_ratio_col] = values_list, median, mad

        # add modified z score 
        new_row[nodata_z_score_col] = _modified_z_score(new_row[missing_ratio_col], median, mad)

        # ---------------------------------------------------------------------------------------------
        
        # classes z score for categorical product
        if product in dea_prod_classes.keys(): # all categorical products should be included in the dictionary
            log.info(f"\nMultiple time steps, categorical data, compute z score per class and then average into one value -- Band: {var} {xy_combo}\n")
            # get classes in the cube (current step and previous ones)
            tot_classes = np.unique(combined_all[var])
            # remove no-data value, already counted above
            nodata_value = combined_all[var].attrs.get("nodata")
            if np.isnan(nodata_value): 
                tot_classes = [c for c in tot_classes if not np.isnan(c)] # check is np.isnan() because more robust than `== nodata_value` or `== np.nan`
            else:
                tot_classes = [c for c in tot_classes if c != nodata_value]      

            # list to store modified z scores of each class
            list_z_scores = []

            # compute modified z score for each class
            for c in tot_classes:
                class_ratios_previous = [
                    _class_ratio_one_slice(combined_all.isel(time=i), var, c)
                    for i in range(len(combined_all.time)-1) # do not include last time step (i.e. we take only past steps)
                ]
                _, median, mad = _compute_median_mad(class_ratios_previous)
                
                list_z_scores.append(
                    _modified_z_score(_class_ratio_one_slice(combined_all.isel(time=-1), var, c),
                                      median,
                                      mad
                                     )
                )

            # add average modified z score to the row
            new_row[cat_change_z_score_col] = np.mean(list_z_scores) # not using np.nanmean to allow raising error in case nan values find their way into the list because of bugs upstream

        # ---------------------------------------------------------------------------------------------

        # z score for pixel value change detection (no-dat is included to pick pixels' shifts in data/no-data)
        else:
            log.info(f"\nMultiple time steps, continuous data, compute z score per pixel and then average into one value -- Band: {var} -- {xy_combo}\n")
            new_row[cont_change_z_score_col] = _modified_z_score_cube(combined_all, var)


        rows.append(new_row)

        # ---------------------------------------------------------------------------------------------
    
    return pd.DataFrame(rows)




def _process_product_one_time_range(product, time_range, xy_combos, temp_dir, all_ranges_list=None, z_scores=False):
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
    
    # if z scores not needed, just count no-data
    if not (all_ranges_list and z_scores):
        log.info(f"Skipping modified Z score for {run_id}\n\n")
        complete_time_range = time_range # because only time step, this will trigger simple nodata count
    else:
        # adjust time range to include previous one (5 or less if not enough)
        complete_time_range = _adjust_time_range_with_previous(all_ranges_list, time_range)
        log.info(f"Calculating modified Z score for [{run_id}], range of reference plus time step of interest: {complete_time_range}\n\n")

    # run analyses in parallel per tile
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = [
            executor.submit(_process_product_one_tile_cube, product, complete_time_range, xy_combo)
            for xy_combo in xy_combos
        ]
        
        list_df = []
        for i, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            list_df.append(result)
            log.info(f"Completed {i}/{len(futures)} tiles")

    # join all df from all tiles
    df_all_tiles = pd.concat(list_df, ignore_index=True)

    # add columns with fixed values across all rows
    df_all_tiles[product_col] = product

    year_start, year_end, time_start, time_end = _get_start_end(time_range)
    df_all_tiles[time_start_col] = time_start
    df_all_tiles[time_end_col] = time_end
    df_all_tiles[year_start_col] = year_start
    df_all_tiles[year_end_col] = year_end

    # each time step is saved in a temporary directory and joined later in the pipeline
    temp_output = os.path.join(temp_dir, f"{product}_{time_start}_{time_end}.csv".replace(":", "-"))
    df_all_tiles.to_csv(temp_output, index=False)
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
    joined = joined.sort_values([variable_col, x_col, y_col])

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