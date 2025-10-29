# qaqc_tiles-whole-local.py

"""
Tools for assessing outliers in missing data (NaNs and NoData values)
and in change detection (categorical and continuous data) in DEA datasets
over specified time ranges of interest sequentially, and over all tiles using local parallel processing.

Outliers are identified using either z score or modified z score calculated on data from the previous
time steps and/or following time steps (default behaviour: 15 prior steps and 0 post steps).
For missing data, the z score is applied to the ratio of pixels being no-data for each tile, 
using the other time steps to retrieve median and MAD and the focus time step value for the final z score computation. 
For categorical data (e.g. Land Cover), the approach is similar but applied to all classes present
in the "tile cubes" containing the time step of interest and the other comparison steps. Then the mean
of the z score of all classes is calculated and returned.
For continuos data, the z score is computed per pixel across "tile cubes" and the averaged to obtain one value per tile.

This is not intended for use in distributed computing environments
(such as Kubernetes or Argo Workflows). Other scritps were developed for this application
enabling horizontal scalability by parallelising across multiple pods.

Key Features:
-------------
- Count missing data pixels within tiles for each product, band, and time period.
- Specific time periods can be defined, otherwise all available time periods are included.
- Process time steps in series.
- Process tiles in parallel.
- Optionally excludes quality control bands or other bands (e.g., 'qa' or 'count') 
  from main analysis and output figures (which report an average across all other bands).
  It still checks these bands for unexpected missing values.
- Supports detection of problematic tiles using the z-score or modified z-score (defaults to standard z score):
  *Z-score compares current (time step of interest) missing ratio (x) to previous and/or 
   following years (mean, standard deviation) using: (x - mean) / std_dev
   If std_dev is zero, fall back to use a very small float to allow division.
  *Modified z-score compares current (time step of interest) missing ratio (x) to previous and/or 
   following years (median, MAD) using: 0.6745*(x - median) / MAD
   If MAD is zero, fall back to use a very small float to allow division.
  *Tiles with a |z| value above the provided threshold are flagged as outliers.
   This indicates an unusual ratio of missing data points in either direction,
   either considerably more or considerably fewer than expected.
   Outlier tiles are marked in the output figure with a dot symbol overlay.
  *A similar approach is followed for identifying tiles with potential problematic change in pixel categorical values.
   With the difference of a mean z-score of all classes being compared with the threshold provided.
   For continous data, the z-score is calculated per pixel (the fallback solution to a small float in the 
   denominator is not applied, pixel's z score equal to NaN is return instead) and then the mean across all pixels
   is calculated and compared with the threshold.
  *If a tile is identified to be an outlier, its lineage ARD scenes number and metadata are extracted.
   ARD lineage is retrived automatically, unless a specific ARD product is provided.
  *Tiles with a missing data ration >90% are flagged as outliers in any case, as it is not an expected behaviour
- Saves intermediate CSV outputs in a temporary folder.
- Saves final CSV output summarising a product missing data for every tile and time step.
- Visualises results using spatial grid plots, saved as .png files.
  The figures show a mean of missing data across all bands of a product for each time step.
  For change detection, z scores of all bands are visualised separately.
- Exports vector file (GeoJSON) representing tile grid containing all info extracted,
  including outlier flags, and lineage metadata.
- Work for local output destinations.

Output Structure:
-----------------
- A merged CSV file for all time periods and tiles
- .png plots visualising results by tile (all bands averaged, expect qa ones)
- CSV with datasets showing details and maintaining information from all bands

License:
--------
The code in this module is licensed under the Apache License,
Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Digital Earth
Australia data is licensed under the Creative Commons by Attribution 4.0
license (https://creativecommons.org/licenses/by/4.0/).

Contact:
--------
If you need assistance, please post a question on the Open Data
Cube Discord chat (https://discord.com/invite/4hhBQVas5U) or on the GIS Stack
Exchange (https://gis.stackexchange.com/questions/ask?tags=open-data-cube)
using the `open-data-cube` tag (you can view previously asked questions
here: https://gis.stackexchange.com/questions/tagged/open-data-cube).

If you would like to report an issue with this script, you can file one on
GitHub (https://github.com/GeoscienceAustralia/dea-notebooks/issues/new).

Last modified: October 2025
"""

import click
import tempfile
import geopandas as gpd
import pandas as pd
from multiprocessing import Pool

from utils.dc import _generate_time_ranges
from utils.io import _qaqc_summary_prod_output_paths
from processing.qaqc_tiles import _process_tile_one_time_range, _merge_all_times_outputs
from plotting.qaqc_tiles_plots import _nodata_plot_and_save_summary, _change_plot_and_save_summary
from config.constants import (
    LS_C3_expanded_grid, 
    individual_times_folder_descriptor,
    product_col,
    time_start_col,
    time_end_col,
    year_start_col,
    year_end_col,
)

@click.command()
@click.option(
    "--product",
    type=click.STRING,
    required=True,
    help="The name of the product for the no-data count (e.g., 'ga_ls_landcover_class_cyear_3')."
)
@click.option(
    "--n_processes",
    type=click.INT,
    required=False,
    default=10,
    help="Number of parallel processes"
)
@click.option(
    "--output_dir",
    type=click.STRING,
    required=True,
    help="directory where to save output, a folder will be created"
)
@click.option(
    "--vmax_nodata_ratio",
    type=click.FLOAT,
    required=False,
    default=0.4,
    help="Max threshold of missing data ratio used for output figures."
    "Lower limits highlight smaller missing data ratios"
)
@click.option(
    "--use_modified_z_score/--no_use_modified_z_score",
    is_flag=True,
    default=False,
    show_default=True,
    help="Whether to use standard Z score or modified Z score for outlier detection, "
    "defaults to standard Z score. "
)
@click.option(
    "--z_score_threshold_nodata",
    type=click.INT,
    required=False,
    default=None,
    help="Set the threshold of Z score for missing data pixels ratio "
    "to flag an outlier tile. The thereshold might be different for "
    "different products. If not provided, outlier won't be detected and "
    "only raw counts will be included in output files."
)
@click.option(
    "--z_score_threshold_changedetection",
    type=click.INT,
    required=False,
    default=None,
    help="Set the threshold of Z score for change of pixels values "
    "to flag an outlier tile. The thereshold might be different for "
    "different products. If not provided, change detection will not happen."
)
@click.option(
    "--previous_steps",
    type=click.INT,
    required=False,
    default=15,
    help="Set the start of the time range to use for outlier detection. " 
    "I.e. the time steps before the one on which the outlier detection focuses on. "
    "If not provided, 15 is used. "
)
@click.option(
    "--post_steps",
    type=click.INT,
    required=False,
    default=0,
    help="Set the end of the time range to use for outlier detection. " 
    "I.e. the time steps after the one on which the outlier detection focuses on. "
    "If not provided, 0 is used."
)
@click.option(
    "--exclude_band",
    type=click.STRING,
    required=False,
    help="Band where we do not expect any missing data."
    "Or band needed to be considered apart from the rest"
)
@click.option(
    "--time_ranges",
    type=click.STRING,
    required=False,
    help="Optional semicolon-separated list of time ranges in the format "
    "'YYYY-MM-DD,YYYY-MM-DD;YYYY-MM-DD,YYYY-MM-DD'. "
    "Example: '2010-01-01,2010-12-31;2011-01-01,2011-12-31'. "
    "If not provided, all product's time steps are used."
)
@click.option(
    "--manual_lineage_ard_names",
    type=click.STRING,
    required=False,
    help="Optional string or comma-separated list of ARD products "
    "known to be the lineage of the derivative product analysed. "
    "Examples: 'ga_ls5t_ard_3' or 'ga_ls5t_ard_3,ga_ls7e_ard_3' "
    "If not provided, lineage is attempted to be retrieved automatically."
)



def process_product(
    product,
    n_processes,
    output_dir,
    vmax_nodata_ratio,
    use_modified_z_score,
    z_score_threshold_nodata=None,
    z_score_threshold_changedetection=None,
    previous_steps=15,
    post_steps=0,
    exclude_band=None,
    time_ranges=None,
    manual_lineage_ard_names=None,
):
    """
    Run a full missing data QA/QC workflow for a given DEA product.
    - Loads tile datasets for each time range.
    - Computes missing data and change detection statistics per band and tile.
    - Merges results across tiles and time.
    - Generates CSV summaries and spatial grid plots.
    - Saves outputs locally or to S3.

    Parameters:
    ----------
    product : str
        The name of the DEA product to analyse (e.g., 'ga_ls_landcover_class_cyear_3').

    n_processes : int
        Number of parallel processes to use for time step processing. Recommended: 10.

    output_dir : str
        Directory (local or S3) where output CSVs and plots will be saved.
        A subfolder will be created for each product.

    vmax_nodata_ratio : float
        Maximum threshold for missing data ratio in visualisations.
        Lower values highlight smaller missing data issues (e.g., 0.4).

    use_modified_z_score : bool
        Whether to use standard Z score or modified Z score for outlier detection.
        Defaults to standard Z score.

    z_score_threshold_nodata : int
        Set the threshold of Z score for missing data pixels ratio
        to flag an outlier tile. The thereshold might be different for different products. 
        If not provided, outlier won't be detected and only raw counts will be included in output files.
        If a threshold is provided, an outlier detection method based on z-score is applied
        (either z-score or modified z-score based on what defined):
        - The z-score compares current (time step of interest) missing ratio (x) to previous and/or 
          following years (mean, standard deviation) using: (x - mean) / std_dev
          If std_dev is zero, fall back to use a very small float to allow division.
        - The modified z-score compares the current missing ratio to previous and/or following time steps  
          using the formula: 0.6745*(x - median) / MAD,  
          where MAD is the median absolute deviation of no-data pixels ratios of other time steps (not the one of interest),
          median is also from other time steps' no-data pixels ratios,
          x is the no-data pixels ratio of the year of interest
        - A tile is flagged as an outlier if |z-score| is too high (according to threshold provided),
          this means the flag indicates an unusual ratio of no-data in either direction 
          (more missing data than `usual` or less than `usual`)
          Outlier tiles are marked in the output figure with a symbol overlay.

    z_score_threshold_changedetection : int
        Set the threshold of  Z score for change of pixels values
        to flag an outlier tile. The thereshold might be different for different products. 
        If not provided, change detection analysis will not happen.
        If a threshold is provided, an outlier detection method based on z-score is applied.
        This is similar to the approach used for no-data. With the difference that, 
        for categorical porducts (e.g. Land Cover), a mean z-score of all classes is compared to the threshold.
        For continous data, the z-score is calculated per pixel and then the mean across all pixels
        is calculated and compared with the threshold.

    previous_steps : int
        Set the start of the time range to use for outlier detection. 
        I.e. the time steps before the one on which the outlier detection focuses on 

    post_steps : int
        Set the end of the time range to use for outlier detection. 
        I.e. the time steps after the one on which the outlier detection focuses on 

    exclude_band : str, optional
        Name of a band to exclude from average missing data plots (e.g., 'qa' or 'count').
        These bands are still checked for unexpected missing values.

    time_ranges : str, optional
        A semicolon-separated string of time ranges in the format:
        "YYYY-MM-DD,YYYY-MM-DD;YYYY-MM-DD,YYYY-MM-DD".
        E.g., "2010-01-01,2010-12-31;2011-01-01,2011-12-31"
        This defines the temporal periods to analyse. If not provided,
        all available time ranges for the product will be used automatically.

    manual_lineage_ard_names : str , optional
        A string represting a single name or list of comma-separated names of ARD products
        known to be the lineage of the derivative product analysed. Format examples: 'ga_ls5t_ard_3' or 
        'ga_ls5t_ard_3,ga_ls7e_ard_3'. For instance, use 'ga_ls5t_ard_3' for Land Cover for
        time range '1990-01-01,1990-12-31'. This parameter is to be used if wanted to avoid
        automatic search for lineage.
        If not provided (default) ARD lineage is attempted to be retrieved automatically.
    """

    if time_ranges:
        try:
            # Parse format like: "2010-01-01,2010-12-31;2011-01-01,2011-12-31"
            time_ranges = [
                tuple(pair.strip().split(','))
                for pair in time_ranges.split(';')
                if pair
            ]
            # Basic validation: each range must have two dates
            for start, end in time_ranges:
                assert len(start) == 10 and len(end) == 10
        except Exception as e:
            raise click.BadParameter(f"Invalid --time_ranges format: {e}")
    else:
        # Use auto-generated default ranges if none provided
        time_ranges = _generate_time_ranges(product)

    
    with tempfile.TemporaryDirectory() as temp_dir: # work in a temporary directory to avoid saving intermediary files to disk

        ls_grid = gpd.read_file(LS_C3_expanded_grid) # read landsat grid
        xy_combos = list(ls_grid[['ix', 'iy']].drop_duplicates().itertuples(index=False, name=None)) # list of unique x/y combinations used to identify tiles in the grid

        all_time_ranges = None
        z_scores_nodata = False
        z_scores_change = False
        
        if z_score_threshold_nodata or z_score_threshold_changedetection:
            all_time_ranges = _generate_time_ranges(product)
        if z_score_threshold_nodata:
            z_scores_nodata = True
        if z_score_threshold_changedetection:
            z_scores_change = True

        # process time ranges sequentially (usually, only newly process time step is analysed so only one time range anyway)
        for time_range in time_ranges: 
            with Pool(processes=n_processes) as pool:
                results = pool.starmap(
                _process_tile_one_time_range, [(
                    product, 
                    time_range, 
                    xy_combo, 
                    temp_dir, 
                    all_time_ranges, 
                    z_scores_nodata, 
                    z_scores_change, 
                    use_modified_z_score, 
                    previous_steps, 
                    post_steps, 
                    False # False is for not saving intermediary files
                ) for xy_combo in xy_combos] # False is for not saving intermediary files
            )
            # extract dataframes (output path not needed here)
            list_df_tiles = [res[0] for res in results]
            # merge tiles from same time step into one df
            df_all_tiles = pd.concat(list_df_tiles, ignore_index=True)
            
            # save in temporary directory 
            _, output_file_path = _qaqc_summary_prod_output_paths(product,individual_times_folder_descriptor,temp_dir,time_start=time_range[0],time_end=time_range[1])

            df_all_tiles.to_csv(output_file_path, index=False)
            

        if manual_lineage_ard_names: # transform long string into list of individual string product names
            manual_lineage_ard_names = manual_lineage_ard_names.split(',')
            
        # merge all time steps into one (to limit number of output CSVs)   
        all_times_df = _merge_all_times_outputs(  # this also saves the file as CSV
            product, 
            temp_dir, 
            output_dir, 
            z_score_threshold_nodata=z_score_threshold_nodata, 
            z_score_threshold_changedetection=z_score_threshold_changedetection, 
            modified_z_score=use_modified_z_score,
            lineage_ard_products=manual_lineage_ard_names,
        )

        # output grids for missing data analysis
        _nodata_plot_and_save_summary(  # this will also save a geojson file
            product,
            all_times_df,
            output_dir,
            temp_dir,
            vmax=vmax_nodata_ratio,
            exclude_band=exclude_band,
            modified_z_score=use_modified_z_score,
        )

        # output grids for change detection
        _change_plot_and_save_summary(
            product,
            all_times_df,
            output_dir,
            temp_dir,
            modified_z_score=use_modified_z_score,
        )


if __name__ == "__main__":
    process_product()