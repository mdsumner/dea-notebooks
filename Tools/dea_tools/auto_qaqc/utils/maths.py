# maths.py

"""
Maths and statistics utility functions for auto QA/QC module
"""

import pandas as pd
import numpy as np
import xarray as xr
from config.constants import const_mad, missing_ratio_col, median_missing_ratio_col, mad_missing_ratio_col, past_missing_ratio_col

# function to compute median and MAD (median absolute deviation) per group for modified z-score calculation
# MAD: https://www.sciencedirect.com/topics/mathematics/median-absolute-deviation
def _compute_stats_for_z_score(values, modified_z_score): 
    """
    values can be for example group[missing_ratio_col] for no-data outlier detection
    no NaN values are expected in values, as they are occurance ratios
    analysis_type --> 'no_data_count', or 'categorical_count'
    """
    # process `values` to make sure fucntion works with different formats of `values`
    values_list = values if isinstance(values, list) else values.tolist()
    values = pd.Series(values_list) 

    if modified_z_score:  # return median and MAD
        median = values.median()
        mad = (values - median).abs().median()
        return values_list, median, mad

    else:  # return mean and std dev
        mean = values.mean()
        std_dev = values.std()
        return values_list, mean, std_dev


def _z_score(x, median_mean, mad_stddev, modified_z_score): # to compare current year value to reference years
    """
    x: this is current year value
    median/mean, mad/std dev: these is from past and/or following years values
    if denominator is zero, fall back to use a very small float to allow division
    Assumed that median_mean and mad_stddev are sued to provide either
    median and MAD, or mean and std dev, depending if modified or standard z score is used
    """
    # check for NaN values because invalid and not expected
    if pd.isna(x) or pd.isna(median_mean) or pd.isna(mad_stddev): 
        return np.nan
        
    denom = mad_stddev if mad_stddev != 0 else 1e-6 # division not possible if 0, replace with very small number (output score will be very high)

    if modified_z_score:
        return (const_mad * (x - median_mean)) / denom
    else:
        return (x - median_mean) / denom



def _z_score_cube(da, var, focus_time_index, modified_z_score):
    """
    Compute z score across time dimension at pixel level.
    Returns a mean of the pixel z scores as a representative value for the tile
    no-data values are included, to pick changes between data and no data too.
    """
    arr = da[var]
    
    # split time steps with the focus one being the one to analyse for outliers
    focus_step = arr.isel(time=focus_time_index)
    other_steps = arr.isel(time=[i for i in range(arr.sizes['time']) if i != focus_time_index])

    if modified_z_score:
        # median and MAD for modified Z-score
        median_others = other_steps.median(dim='time', skipna=True)
        mad_others = np.abs(other_steps - median_others).median(dim='time', skipna=True)
        denom = xr.where(mad_others != 0, mad_others, np.nan) # replace with nan, which will propogate in division beloe and finally exlcuded from output
        z_focus = (const_mad * (focus_step - median_others)) / denom # 2d array with scores for every pixel
    else:
        # mean and std dev for standard Z-score
        mean_others = other_steps.mean(dim='time', skipna=True)
        std_others = other_steps.std(dim='time', skipna=True)
        denom = xr.where(std_others != 0, std_others, np.nan) # replace with nan, which will propogate in division beloe and finally exlcuded from output
        z_focus = (focus_step - mean_others) / denom # 2d array with scores for every pixel

    # mean to get one value for the whole tile
    return z_focus.mean(skipna=True).item()
