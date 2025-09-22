# maths.py

"""
Maths and statistics utility functions for auto QA/QC module
"""

import pandas as pd
from config.constants import const_mad

# function to compute median and MAD (median absolute deviation) per group for modified z-score calculation
# MAD: https://www.sciencedirect.com/topics/mathematics/median-absolute-deviation
def _compute_median_mad(group): 
    median = group["missing_ratio"].median()
    mad = (group["missing_ratio"] - median).abs().median()
    return pd.Series({"median_missing_ratio": median, "mad_missing_ratio": mad})


def _modified_z_score(df_current_row, df_all_prev, group_cols): # to compare current year value to previous years values
    x = df_current_row["missing_ratio"] # this is current year value
    median = df_current_row["median_missing_ratio"] # this is from past years values
    mad = df_current_row["mad_missing_ratio"] # this is from past years values
    if pd.isna(x) or pd.isna(median) or pd.isna(mad) or mad == 0:
        return pd.NA
    else:
        return (const_mad * (x - median)) / mad

