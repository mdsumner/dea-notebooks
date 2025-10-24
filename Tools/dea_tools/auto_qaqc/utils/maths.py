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
def _compute_median_mad(values): 
    """
    values can be for example group[missing_ratio_col] for 
    no-data count of previous years
    analysis_type --> 'no_data_count', or 'categorical_count'
    """
    # process `values` to make sure fucntion works with different formats of `values`
    values_list = values if isinstance(values, list) else values.tolist()
    values = pd.Series(values_list) 
    
    median = values.median()
    mad = (values - median).abs().median()
    
    return values_list, median, mad #to be used for past_missing_ratio_col,median_missing_ratio_col,mad_missing_ratio_col



def _modified_z_score(x, median, mad): # to compare current year value to previous years values
    """
    x: this is current year value
    median, mad: these is from past years values
    if MAD is zero, fall back to use a very small float to allow division
    """
    # check for NaN values because invalid and not expected
    if pd.isna(x) or pd.isna(median) or pd.isna(mad): 
        return np.nan
        
    denom = mad if mad != 0 else 1e-6 # division not possible if MAD is 0, replace with very small number (output score will be very high)
    return (const_mad * (x - median)) / denom



def _modified_z_score_cube(da, var):
    """
    Compute modified z score across time dimension at pixel level.
    Returns a mean of the pixel z scores as a representative value for the tile
    no-data values are included, to pick changes between data and no data too.
    """
    arr = da[var]
    
    # split current time step (focus of the analysis) and previous steps
    prev = arr.isel(time=slice(0, -1))
    curr = arr.isel(time= -1)  

    median_prev = prev.median(dim='time', skipna=True)
    mad_prev = np.abs(prev - median_prev).median(dim='time', skipna=True)

    denom = xr.where(mad_prev != 0, mad_prev, np.nan) # replace with nan, which will propogate in division beloe and finally exlcuded from output

    # 2d array with scores for every pixel
    z_last = (const_mad * (curr - median_prev)) / denom

    # mean to get one value for the whole tile
    return z_last.mean(skipna=True).item()
    



