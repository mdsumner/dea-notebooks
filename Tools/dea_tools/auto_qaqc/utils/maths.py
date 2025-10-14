# maths.py

"""
Maths and statistics utility functions for auto QA/QC module
"""

import pandas as pd
import numpy as np
from config.constants import const_mad, missing_ratio_col, median_missing_ratio_col, mad_missing_ratio_col, past_missing_ratio_col

# function to compute median and MAD (median absolute deviation) per group for modified z-score calculation
# MAD: https://www.sciencedirect.com/topics/mathematics/median-absolute-deviation
def _compute_median_mad(values, analysis_type): 
    '''
    values can be for example group[missing_ratio_col] for 
    no-data count of previous years
    analysis_type --> 'no_data_count', or 'categorical_count'
    '''
    # process `values` to make sure fucntion works with different formats of `values`
    values_list = values if isinstance(values, list) else values.tolist()
    values = pd.Series(values_list) 
    
    median = values.median()
    mad = (values - median).abs().median()
    
    if analysis_type == 'no_data_count':
        return pd.Series({
                past_missing_ratio_col: values_list,
                median_missing_ratio_col: median,
                mad_missing_ratio_col: mad,
            })

    if analysis_type == 'categorical_count':
        return median, mad



def _modified_z_score(x, median, mad): # to compare current year value to previous years values
    '''
    x: this is current year value
    median, mad: these is from past years values
    '''
    # check fro NaN values because invalid and not expected, check for mad is 0 because division cannot be done in that case
    if pd.isna(x) or pd.isna(median) or pd.isna(mad) or mad == 0: 
        return np.nan
    else:
        return (const_mad * (x - median)) / mad

