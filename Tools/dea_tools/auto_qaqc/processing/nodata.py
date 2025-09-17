"""
Processing functions for missing data QA/QC
"""

import os
import glob
import pandas as pd
import numpy as np
import logging
from datetime import datetime
import datacube
import fsspec

from utils.general import _extract_spatial_index,_extract_central_month_year,_check_for_duplicate_filenames,_check_missing_years_from_central_dates,_five_previous_time_ranges
from utils.io import _is_s3,_nodata_output_paths,_write_output

from config.constants import individual_times_folder_descriptor,all_times_folder_descriptor

logging.basicConfig(
    level=logging.INFO,  
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)


def _process_product_one_time_range(product, time_range, temp_dir, save_temp=True, doing_previous_steps=False):
    """
    Processes a single product over a specified time range.
    Saves a CSV file with missing data statistics for each dataset and band in the time range.
    """
    # first log
    log = logging.getLogger(__name__)
    input_params = locals()
    run_id = f"[{product}] [{time_range}]"
    log.info(f"{run_id}: Using parameters {input_params}")

    # individual instance every process to avoid issues accessing data
    dc = datacube.Datacube(
        app=f"{product}_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    ) 

    datasets = dc.find_datasets(product=product, time=time_range)
    total_ds = len(datasets)

    year_start = int(time_range[0][:4])
    year_end = int(time_range[1][:4])
    time_start = time_range[0]  # e.g. '1987-01-01'
    time_end = time_range[1]  # e.g. '1987-12-31'

    base_columns = {
        "product": str,
        "dataset_id": str,
        "variable": str,
        "nan_count": int,
        "nodata_value": float,
        "nodata_count": int,
        "total_missing": int,
        "total_pixels": int,
        "missing_ratio": float,
        "year_start": int,
        "year_end": int,
        "time_start": str,
        "time_end": str,
        "x": int,
        "y": int,
        "path": int,
        "row": int,
    }
    df = pd.DataFrame({col: pd.Series(dtype=dt) for col, dt in base_columns.items()})

    
    for idx, ds in enumerate(datasets, 1):
        count = 1

        while True:  # while count <= 20:
            try:  # sometimes reading the datasets from S3 fails (probably too many requests)
                if not df["dataset_id"].isin([str(ds.id)]).any():  # add dataset only if not already there
                    data = dc.load(datasets=[ds])
                    ds_pos = _extract_spatial_index(ds)
                    
                    x = ds_pos.get("x", pd.NA)
                    y = ds_pos.get("y", pd.NA)
                    path = ds_pos.get("path", pd.NA)
                    row = ds_pos.get("row", pd.NA)

                    for var in list(data.data_vars):  # iterate all the bands
                        arr = data[var]

                        nan_count = int(arr.isnull().sum().values)
                        raw_nodata = arr.attrs.get("nodata")
                        try:  # try converting to number
                            nodata_value = float(raw_nodata)
                            nodata_count = int((arr == nodata_value).sum().values)
                        except:
                            nodata_value = np.nan
                            nodata_count = 0  # already counted in nan_count anyway

                        total_count = nan_count + nodata_count
                        total_pixels = arr.size
                        missing_ratio = (
                            total_count / total_pixels if total_pixels > 0 else np.nan
                        )

                        new_row = {
                                    "product": product,
                                    "dataset_id": str(ds.id),
                                    "variable": var,
                                    "nan_count": nan_count,
                                    "nodata_value": nodata_value,
                                    "nodata_count": nodata_count,
                                    "total_missing": total_count,
                                    "total_pixels": total_pixels,
                                    "missing_ratio": missing_ratio,
                                    "year_start": year_start,
                                    "year_end": year_end,
                                    "time_start": time_start,
                                    "time_end": time_end,
                                    "x": x,
                                    "y": y,
                                    "path": path,
                                    "row": row,
                                }

                        new_row_df = pd.DataFrame([{col: new_row.get(col, pd.NA) for col in df.columns}])

                        df = pd.concat([df, new_row_df], ignore_index=True)
                    
                    if doing_previous_steps:
                        log.info(f"Processing previous year, for computing threshold --> {product} {time_range}: Processed tile {idx}/{total_ds} ({ds_pos})")
                    else:
                        log.info(f"{product} {time_range}: Processed tile {idx}/{total_ds} ({ds_pos})")

                break

            except:
                count += 1
                log.info(f"Try n.{count} for accessing {product}, {time_range}, {idx}/{total_ds}...")
                continue

    if "x" in df.columns and "y" in df.columns:
        df = df.sort_values(["x", "y"])
    elif "path" in df.columns and "row" in df.columns:
        df = df.sort_values(["path", "row"])

    if save_temp == True: # 
        # intermediary files (each individual time step) will be saved in temporary folder
        temp_output = os.path.join(temp_dir, f"{product}_{time_start}_{time_end}.csv".replace(":", "-"))
        df.to_csv(temp_output, index=False)
        log.info(f"[{run_id}]: Saved intermediary CSV to temporary path: {temp_output}")
        return temp_output # this is needed for then merging into one df of all time steps of interest

    else: # this is needed for _process_product_one_time_range_auto_thresholds
        return df



def _process_product_one_time_range_auto_thresholds(product, time_range, all_ranges_list, temp_dir):
    """
    Processes a single product over a specified time range. Include filtering using thresholds of
    previous five years, or all previous years if fewer than five.
    Saves a CSV file with missing data statistics for each dataset and band in the time range.
    """
    # first log
    log = logging.getLogger(__name__)
    input_params = locals()
    run_id = f"[{product}] [{time_range}]"
    log.info(f"{run_id}: Using parameters {input_params}")

    # get previous ranges
    previous_ranges = _five_previous_time_ranges(all_ranges_list, time_range)

    # generate threshold
    log.info(f"Generate threshold for [{run_id}], using {previous_ranges}")

    list_df = []
    for step in previous_ranges:
        list_df.append(_process_product_one_time_range(product, step, temp_dir, save_temp=False, doing_previous_steps=True)) # no need to save dataframe --> returns the dataframe itself --- temp_dir is also not necessary here, but it's a required input by the function

    # function to compute MAD, median absolute deviation to measure variability of no-data count
    def mad(series):
        med = np.median(series)
        return np.median(np.abs(series - med))

    # join all df from previous time steps
    df_all_prev = pd.concat(list_df, ignore_index=True)

    if "x" in df_all_prev.columns and "y" in df_all_prev.columns:
        group_cols = ["x", "y", "variable"]
    elif "path" in df_all_prev.columns and "row" in df_all_prev.columns:
        group_cols = ["path", "row", "variable"]

    # compute median and MAD per tile and variable
    stats = df_all_prev.groupby(group_cols)["missing_ratio"].agg(
        median_missing_ratio="median",
        mad_missing_ratio=mad
    ).reset_index()
    
    stats["threshold"] = stats["median_missing_ratio"] + 3 * stats["mad_missing_ratio"]
    
    df_current = _process_product_one_time_range(product, time_range, temp_dir, save_temp=False)
    
    df_merged = pd.merge(df_current, stats[group_cols + ["threshold"]], on=group_cols, how="left")
    
    mask_good = df_merged["missing_ratio"] <= df_merged["threshold"]

    cols_to_mask = ["nan_count", "nodata_count", "total_missing", "missing_ratio"]
    df_merged.loc[mask_good, cols_to_mask] = pd.NA

    log.info(f"{run_id}: Filtered {mask_good.sum()} normal tiles (set to NA) out of {len(df_merged)}")

    # intermediary files (each individual time step) will be saved in temporary folder (this must be the same logic of _process_product_one_time_range)
    ##### TO-DO: move this saving part to separate fucntion in io.py and call the same function both in _process_product_one_time_range and _process_product_one_time_range_auto_thresholds #####
    temp_output = os.path.join(temp_dir, f"{product}_{time_start}_{time_end}.csv".replace(":", "-"))
    df_merged.to_csv(temp_output, index=False)
    log.info(f"[{run_id}]: Saved intermediary CSV to temporary path: {temp_output}")
    return temp_output


def _merge_all_times_outputs(product, temp_dir, output_dir):
    """
    Merges all individual time range CSVs into a single output.
    """
    log = logging.getLogger(__name__)

    individual_files_pattern = os.path.join(temp_dir, f"{product}_*_*.csv") # use * instead of times to allow glob to find all
    all_csvs = sorted(glob.glob(individual_files_pattern))
    all_central_months = [_extract_central_month_year(fname) for fname in all_csvs]

    _check_for_duplicate_filenames(all_csvs)
    _check_missing_years_from_central_dates(all_central_months)

    list_df = []
    for csv in all_csvs:
        log.info(f'Merging outputs for {product}. Loading: {csv}')
        list_df.append(pd.read_csv(csv))

    joined = pd.concat(list_df, axis=0).reset_index(drop=True)

    if 'x' in joined.columns and 'y' in joined.columns:
        joined = joined.sort_values(['variable', 'x', 'y'])
    elif 'path' in joined.columns and 'row' in joined.columns:
        joined = joined.sort_values(['variable', 'path', 'row'])

    output_file = f'all-times-no-data-count-{product}.csv'
    temp_output = os.path.join(temp_dir, output_file)
    joined.to_csv(temp_output, index=False)

    _, output_file_path = _nodata_output_paths(product,all_times_folder_descriptor,output_dir)

    log.info(f"Writing merged CSV to {output_file_path}")
    _write_output(temp_output,output_file_path)

    return joined



def _merge_all_times_outputs_s3(product, temp_dir, output_dir):
    """
    Merge individual time range CSVs stored in S3 into a single CSV output on S3.
    This function is meant to work with intermediary files saved in S3.
    """
    log = logging.getLogger(__name__)

    # Get individual times folder path
    individual_dir, _ = _nodata_output_paths(product, individual_times_folder_descriptor, output_dir)

    # Setup filesystem and path for individual CSVs
    fs, individual_path = fsspec.core.url_to_fs(individual_dir)

    csv_pattern = f"{individual_path}/{product}_*_*.csv"
    all_csvs = sorted(fs.glob(csv_pattern))
    if not all_csvs:
        raise FileNotFoundError(f"No CSV files found for product '{product}' in {individual_dir}")

    # Read and concatenate all CSVs
    list_df = []
    for csv in all_csvs:
        log.info(f'Merging outputs for {product}. Loading: {csv}')
        with fs.open(csv, "rt") as f:
            list_df.append(pd.read_csv(f))

    joined = pd.concat(list_df, ignore_index=True)

    if 'x' in joined.columns and 'y' in joined.columns:
        joined = joined.sort_values(['variable', 'x', 'y'])
    elif 'path' in joined.columns and 'row' in joined.columns:
        joined = joined.sort_values(['variable', 'path', 'row'])

    # Save in temp directory
    output_file = f'all-times-no-data-count-{product}.csv'
    temp_output = os.path.join(temp_dir, output_file)
    joined.to_csv(temp_output, index=False)

    # Determine final output folder and CSV path
    _, output_file_path = _nodata_output_paths(product, all_times_folder_descriptor, output_dir)

    log.info(f"Writing merged CSV to {output_file_path}")
    _write_output(temp_output, output_file_path)

    return joined



def _nodata_same_for_all_bands(
    df, 
    temp_dir,
    output_dir,
    exclude_band=None, # e.g. for FCP is 'qa', for geoMAD is 'count', these are values we don't expect any pixels being no-data
    id_col='dataset_id', 
    missing_col='total_missing', 
    variable_col='variable', 
):
    """
    Checks consistency of missing data across bands for each dataset.
    """
    log = logging.getLogger(__name__)

    # check exclude_band exists in variable_col
    if exclude_band is not None and exclude_band not in df[variable_col].unique():
        raise ValueError(f"Exclude_band '{exclude_band}' not found in column '{variable_col}'")

    if exclude_band:
        non_excluded = df[df[variable_col] != exclude_band]
        excluded = df[df[variable_col] == exclude_band]

        non_excluded_consistent = (
            non_excluded.groupby(id_col)[missing_col]
            .nunique()
            .eq(1)
        )

        excluded_consistent = excluded.groupby(id_col)[missing_col] \
                              .first() \
                              .eq(0) # there shouldn't be any nodata in quality-related bands

        all_ids = df[id_col].unique()
        result_df = pd.DataFrame(index=all_ids)
        result_df['non_excluded_consistent'] = non_excluded_consistent.reindex(all_ids)\
            .astype('boolean').fillna(False).astype(bool)
        result_df['excluded_consistent'] = excluded_consistent.reindex(all_ids)\
            .astype('boolean').fillna(False).astype(bool)

    else:
        result_df = df.groupby(id_col)[missing_col].nunique().eq(1)
        result_df = result_df.to_frame('non_excluded_consistent')
        result_df['excluded_consistent'] = True

    failed_ids = result_df[~(result_df['non_excluded_consistent'] & result_df['excluded_consistent'])].index

    if failed_ids.empty:
        return True
    else:
        log.info('Some datasets have different number of no-data pixels across their bands, check output csv for more information')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S') 
        failed_rows = df[df[id_col].isin(failed_ids)]
        filename = f"{failed_rows['product'].iloc[0]}_nodata_consistency_issues_{timestamp}.csv"
        temp_filepath = os.path.join(temp_dir,filename)
        failed_rows.to_csv(temp_filepath, index=False)
        # move file to final directory
        if _is_s3(output_dir):
            output_file_path = f"{output_dir}/{all_times_folder_descriptor}/{filename}"
        else:
            output_file_path = os.path.join(output_dir, all_times_folder_descriptor, filename)
        _write_output(temp_filepath,output_file_path)
        return False

