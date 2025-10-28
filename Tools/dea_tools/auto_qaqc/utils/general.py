# general.py
"""
General utility functions for auto QA/QC module
"""

from datetime import datetime
import warnings
import logging
import os
import pandas as pd

from utils.io import _write_output, _is_s3

from config.constants import (
    variable_col,
    dataset_id_col,
    total_missing_col,
    product_col,
    time_start_col,
    time_end_col,
)

def _get_start_end(time_range):
    """
    Returns start and end years and dates by splitting a time range string input
    """
    year_start = int(time_range[0][:4])
    year_end = int(time_range[1][:4])
    time_start = time_range[0]  # e.g. '1987-01-01'
    time_end = time_range[1]  # e.g. '1987-12-31'
    return year_start, year_end, time_start, time_end



def _extract_central_month_year(filename):
    """
    Extracts the central month-year from a filename based on its embedded time range.
    """
    path_parts = filename.split('/')
    file_parts = path_parts[-1].rstrip('.csv').split('_')
    start_str = file_parts[-2]
    end_str = file_parts[-1]
    try:
        start_date = datetime.strptime(start_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_str, '%Y-%m-%d')
        # central month-year between start and end
        mid_date = start_date + (end_date - start_date) / 2
        return datetime(mid_date.year, mid_date.month, 1)
    except ValueError:
        raise ValueError(f"Invalid date format in filename: {filename}")



def _check_for_duplicate_filenames(filenames):
    """
    Raises an error if duplicate filenames are found in the list.
    """
    duplicates = set([f for f in filenames if filenames.count(f) > 1])
    if duplicates:
        raise ValueError(f"Duplicate filenames found: {sorted(duplicates)}")
    else:
        return



def _check_missing_years_from_central_dates(central_dates):
    """
    Warns if any years are missing from the list of central dates.
    """
    years = sorted(set([d.year for d in central_dates]))
    expected_years = list(range(min(years), max(years) + 1))
    missing_years = sorted(set(expected_years) - set(years))

    if missing_years:
        warnings.warn(f'Missing years: {missing_years}', UserWarning)
    else:
        return



def _adjust_time_range(all_ranges_list, focus_time_range, previous_steps, post_steps):
    """
    Adjusts the time range by including a specified number of previous and post time steps relative to the target range.
    - all_ranges_list: list of tuples (start_date, end_date), e.g. [('2010-01-01','2010-12-31'), ...]
    - focus_time_range: tuple (start_date, end_date) representing the target time range
    - previous_steps: int, number of time steps to include before the target (default: 0)
    - post_steps: int, number of time steps to include after the target (default: 0)
    """
    log = logging.getLogger(__name__)

    # if time ranges come from _generate_time_ranges() they should be already sorted, but just in case:
    sorted_ranges = sorted(all_ranges_list)

    try:
        target_index = sorted_ranges.index(focus_time_range)
    except ValueError:
        raise ValueError(f"Target time range {focus_time_range} not found in the list of all ranges.")

    # calculate start and end indices
    start_index = max(0, target_index - previous_steps)
    end_index = min(len(sorted_ranges) - 1, target_index + post_steps)

    # collect ranges
    selected_ranges = sorted_ranges[start_index:end_index + 1]

    # check number of previous years available
    if len(selected_ranges) == 0:
        raise ValueError(f"No ranges found for adjustment around {focus_time_range}.")
    elif len(selected_ranges) < 3:
        log.warning(f"\n!!!\nOnly {len(previous_ranges)} previous time ranges found before {focus_time_range}. Statistics might not be reliable with fewer than 3 years.\n!!!\n\n\n")

    # merge into one range
    final_range = (selected_ranges[0][0], selected_ranges[-1][1])
    
    # index of focus time step within selected subset, we need this to knwo what time step is the focus of the analysis
    # all other time steps are needed to compute the statistics to compare the focus time step with
    #focus_index = selected_ranges.index(focus_time_range) # NOTE: finding the focus index was moved inside process tile cube function, because occasionally tiles had fewer time steps than overall product (??)

    return final_range#, focus_index



def _get_dataset_centre(shape, transform):
    """ 
    Retrieves centre coordinates of a dataset (tile) given the shape (number of pixels) and transform
    """
    width, height = shape

    cx = width / 2
    cy = height / 2

    scale_x = transform[0]
    translate_x = transform[2]
    scale_y = transform[4]
    translate_y = transform[5]

    x = scale_x * cx + translate_x
    y = scale_y * cy + translate_y

    return x, y 



def _aggregate_df(group_df, names_cols_with_list, name_outlier_col):
    """
    Aggregates a dataframe using the mean, except for columns containing lists.
    The column with lists contain lineage information, which is the same for all bands in a group_df, so only first list of one band is taken.
    Outlier column is rounded to 0 or 1
    """
    
    agg_dict = {}

    # force conversion of non-list columns to numeric, to avoid possible dtype errors
    for col in group_df.columns:
        if col not in names_cols_with_list:
            group_df[col] = pd.to_numeric(group_df[col])

    for col in group_df.columns:
        if col in names_cols_with_list:
            agg_dict[col] = 'first'
        elif col == name_outlier_col:
            agg_dict[col] = lambda x: int(round(x.mean(skipna=True)))
        else:
            agg_dict[col] = 'mean'

    return agg_dict



def _safe_join_list(x):
    try:
        return ','.join(map(str, x)) # map string conversion for converting to string all elements in list, and merge them
    except:  
        return ''



def _scan_classes(df, group_cols, startswith_key):
    """
    OBSOLETE function created to work on a dataframe approach rather than current tile cubes approach.
    
    Returns a nested dictionary:
    {
        (x, y): {variable: count of classes with at least one non zero value in all time steps}
    }
    """
    result = {}

    grouped = df.groupby(group_cols) 

    # get all classes columns
    class_cols = [col for col in df.columns if col.startswith(startswith_key)]

    for (x, y, var), group in grouped: # basically a group is one tile, one band, across all time steps in df
        count_above_zero = sum(not (group[class_col] == 0).all() for class_col in class_cols)

        # initialise (x, y) key if not present
        if (x, y) not in result:
            result[(x, y)] = {}

        # add variable entry
        result[(x, y)][var] = count_above_zero
        
    return result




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