# maths.py

"""
Maths and statistics utility functions for auto QA/QC module
"""

import pandas as pd
from config.constants import const_mad, const_meanad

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
    if pd.isna(x) or pd.isna(median) or pd.isna(mad):
        return pd.NA
    if mad == 0:
        # if MAD is zero, fallback to mean absolute deviation (computed using median as measure of central tendency)
        mean_ad = (df_all_prev.loc[
            (df_all_prev[group_cols[0]] == df_current_row[group_cols[0]]) &
            (df_all_prev[group_cols[1]] == df_current_row[group_cols[1]]) &
            (df_all_prev[group_cols[2]] == df_current_row[group_cols[2]]),
            "missing_ratio"
        ].subtract(median).abs().mean())
        if mean_ad == 0 or pd.isna(mean_ad):
            return pd.NA
        return (x - median) / (const_meanad * mean_ad)
    else:
        return (x - median) / (const_mad * mad)

