# general.py
"""
General utility functions for auto QA/QC module
"""

from datetime import datetime
import warnings
import logging
import pandas as pd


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



def _adjust_time_range_with_previous(all_ranges_list, focus_time_range):
    """
    Retrives the most recent 5 time steps (or fewer if 5 not available) prior to the target time step. 
    The adjust time range from start of previous ranges to end of target time step.
    Time ranges are tuples of strings (start_date, end_date) e.g ('2010-01-01','2010-12-31').
    """

    log = logging.getLogger(__name__)  

    # if time ranges come from _generate_time_ranges() they should be already sorted, but just in case:
    sorted_ranges = sorted(all_ranges_list)

    try:
        target_index = sorted_ranges.index(focus_time_range)
    except ValueError:
        raise ValueError(f"Target time range {focus_time_range} not found in the list of all ranges.")

    start_index = max(0, target_index - 5) # go back 5 time steps, if not enough then take all (i.e. start from 0)
    previous_ranges = sorted_ranges[start_index:target_index]

    # check number of previous years available
    if len(previous_ranges) == 0:
        raise ValueError(f"No previous time ranges found before {focus_time_range}. Cannot compute statistics.")
    elif len(previous_ranges) < 3:
        log.warning(f"\n!!!\nOnly {len(previous_ranges)} previous time ranges found before {focus_time_range}. Statistics might not be reliable with fewer than 3 years.\n!!!\n\n\n")

    # merge into one range
    final_range = (previous_ranges[0][0], focus_time_range[-1])

    return final_range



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