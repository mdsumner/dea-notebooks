# nodata_count-whole-local.py

"""
Tools for assessing missing data (NaNs and NoData values) in DEA datasets
over specified time ranges using local parallel processing.

This is not intended for use in distributed computing environments
(such as Kubernetes or Argo Workflows). Other scritps were developed for this application
enabling horizontal scalability by parallelising across multiple pods.

Key Features:
-------------
- Count missing data pixels within tiles for each product, band, and time period.
- Specific time periods can be defined, otherwise all available time periods are included.
- Process time steps in parallel, and tiles within time steps in series.
- Saves intermediate CSV outputs in a temporary folder.
- Saves final CSV output summarising a product missing data for every tile and time step.
- Visualises missing data distributions using spatial grid plots, saved as .png files.
  The figures show a mean of missing data across all bands of a product for each time step.
- Exports vector file represeting tile grid containing output of missing-data analysis.
- Optionally excludes quality control bands or other bands (e.g., 'qa' or 'count') 
  from main analysis and output average figures. It still checks these bands for unexpected missing values.
- Supports detection of problematic tiles using the modified z-score:
  *Compares current missing ratio (x) to previous years (median, MAD) using: (x - median) / (1.486 × MAD)
  *If MAD is zero, a fallback to mean absolute deviation is used
  *Tiles with a |z| value above a the provided threshold are flagged as outliers.
   This indicates an unusual ratio of missing data points in either direction,
   either significantly more or significantly fewer than expected.
   Outlier tiles are marked in the output figure with a start symbol overlay.
- Work for local output destinations.

Output Structure:
-----------------
- A merged CSV file for all time periods and tiles
- .png plots visualising missing ratio by tile (all bands averaged, expect qa ones)
- CSV with datasets showing inconsistent missing values across bands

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

Last modified: September 2025
"""

import click
import tempfile
from multiprocessing import Pool

from utils.general import _generate_time_ranges
from processing.nodata import _process_product_one_time_range, _merge_all_times_outputs, _process_product_one_time_range_thresholds
from plotting.nodata_plots import _plot_and_save_per_product_variable_time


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
    help="Number of parallel processes within a node"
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
    "If not provided, default product time ranges will be used."
)
@click.option(
    "--z_score_threshold",
    type=click.INT,
    required=False,
    default=None,
    help="Set the threshold of Z score for missing data pixels ratio "
    "to flag an outlier tile. The thereshold might be different for "
    "different products. If not provided, outlier won't be detected and "
    "only raw counts will be included in output files."
)

def process_product(
    product,
    n_processes,
    output_dir,
    vmax_nodata_ratio,
    z_score_threshold=None,
    exclude_band=None,
    time_ranges=None,
):
    """
    Run a full missing data QA/QC workflow for a given DEA product.
    - Loads datasets for each time range.
    - Computes missing data statistics per band and tile.
    - Merges results across time.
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

    z_score_threshold : int
        Set the threshold of modified Z score for missing data pixels ratio
        to flag an outlier tile. The thereshold might be different for
        different products. 
        If not provided, outlier won't be detected and only raw counts will be included in output files.
        If a threshold is provided, an outlier detection method based on modified z-score is applied:
        - The modified z-score compares the current missing ratio to previous years  
          using the formula: (x - median) / (1.486 × MAD),  
          where MAD is the median absolute deviation of previous years' no-data pixels ratios,
          median is also of previous years' no-data pixels ratios,
          x is the no-data pixels ratio of the year of interest ("present" year)
        - If MAD is zero, a fallback to mean absolute deviation is used.   
        - A tile is flagged as an outlier if |z-score| is too high (according to threshold provided),
          this means the flag indicates an unusual ratio of no-data in either direction 
          (more missing data than `usual` or less than `usual`)
          Outlier tiles are marked in the output figure with a symbol overlay.

    exclude_band : str, optional
        Name of a band to exclude from average missing data plots (e.g., 'qa' or 'count').
        These bands are still checked for unexpected missing values.

    time_ranges : str, optional
        A semicolon-separated string of time ranges in the format:
        "YYYY-MM-DD,YYYY-MM-DD;YYYY-MM-DD,YYYY-MM-DD".
        E.g., "2010-01-01,2010-12-31;2011-01-01,2011-12-31"
        This defines the temporal periods to analyse. If not provided,
        all available time ranges for the product will be used automatically.
    """

    if time_ranges:
        try:
            # Parse format like: "2010-01-01,2010-12-31;2011-01-01,2011-12-31"
            time_ranges = [
                tuple(pair.strip().split(","))
                for pair in time_ranges.split(";")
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

    with tempfile.TemporaryDirectory() as temp_dir:

        if z_score_threshold:
            all_time_ranges = _generate_time_ranges(product)
            with Pool(processes=n_processes) as pool:
                pool.starmap(
                    _process_product_one_time_range_thresholds, [(product, time_range, all_time_ranges, temp_dir) for time_range in time_ranges] 
                )

        else:   
            with Pool(processes=n_processes) as pool:
                pool.starmap(
                    _process_product_one_time_range, [(product, time_range, temp_dir) for time_range in time_ranges]  
                )

        no_data_count_df = _merge_all_times_outputs(product, temp_dir, output_dir) # this also saves the file as CSV

        _plot_and_save_per_product_variable_time(  # this will also save a geojson file
            product,
            no_data_count_df,
            output_dir,
            temp_dir,
            vmax=vmax_nodata_ratio,
            exclude_band=exclude_band,
            z_score_threshold=z_score_threshold,
        )
        

if __name__ == "__main__":

    process_product()

