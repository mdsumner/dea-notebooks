# main.py
"""
Tools for assessing missing data (NaNs and NoData values) in DEA datasets
over specified time ranges.

Key Features:
-------------
- Count missing data pixels within tiles for each product, band, and time period.
- Specific time periods can be defined, otherwise all available time periods are included.
- Process time steps in parallel, and tiles within time steps in series.
- Saves intermediate CSV outputs in a temporary folder.
- Saves final CSV output summarising a product missing data for every tile and time step.
- Visualises missing data distributions using spatial grid plots, saved as .png files.
  The figures show a mean of missing data across all bands of a product for each time step.
- Optionally excludes quality control bands or other bands (e.g., 'qa' or 'count') 
  from main analysis and output average figures. It still checks these bands for unexpected missing values.
- Handles both local and S3 output destinations.

Output Structure:
-----------------
- A merged CSV file for all time periods and tiles
- .png plots visualising missing ratio by tile (all bands averaged, expect qa ones)
- CSV with datasets showing inconsistent missing values across bands

License: The code in this module is licensed under the Apache License,
Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Digital Earth
Australia data is licensed under the Creative Commons by Attribution 4.0
license (https://creativecommons.org/licenses/by/4.0/).

Contact: If you need assistance, please post a question on the Open Data
Cube Discord chat (https://discord.com/invite/4hhBQVas5U) or on the GIS Stack
Exchange (https://gis.stackexchange.com/questions/ask?tags=open-data-cube)
using the `open-data-cube` tag (you can view previously asked questions
here: https://gis.stackexchange.com/questions/tagged/open-data-cube).

If you would like to report an issue with this script, you can file one on
GitHub (https://github.com/GeoscienceAustralia/dea-notebooks/issues/new).

Last modified: August 2025
"""

import click
import tempfile
import json
from multiprocessing import Pool

from utils.general import _generate_time_ranges
from processing.no_data import _process_product_one_time_range, _merge_all_times_outputs
from plotting.no_data_plots import _plot_and_save_per_product_variable_time



@click.command()
@click.option(
    "--product",
    type=str,
    required=True,
    help="The name of the product for the no-data count (e.g., 'ga_ls_landcover_class_cyear_3')."
)
@click.option(
    "--n_processes",
    type=int,
    required=True,
    default=10,
    help="Number of parallel processes within a node"
)
@click.option(
    "--output_dir",
    type=str,
    required=True,
    help="directory where to save output, a folder will be created"
)
@click.option(
    "--vmax_nodata_ratio",
    type=float,
    default=0.4,
    required=False,
    help="Max threshold of missing data ratio used for output figures."
    "Lower thresholds highlight smaller missing data ratios"
)
@click.option(
    "--exclude_band",
    type=str,
    required=False,
    help="Band where we do not expect any missing data."
    "Or band needed to be considered apart from the rest"
)
@click.option(
    "--time_ranges",
    type=str,
    required=False,
    help="Optional JSON-formatted list of time ranges. Each range should be a two-element list "
    "of ISO date strings. Example: "
    "'[[\"2010-01-01\", \"2010-12-31\"], [\"2011-01-01\", \"2011-12-31\"]]'. "
    "If not provided, all available time periods for the product will be used."
)

def process_product(
    product,
    n_processes,
    output_dir,
    vmax_nodata_ratio,
    exclude_band=None,
    time_ranges=None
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

    exclude_band : str, optional
        Name of a band to exclude from average missing data plots (e.g., 'qa' or 'count').
        These bands are still checked for unexpected missing values.

    time_ranges : str, optional
        A JSON-formatted string representing a list of time ranges.
        Each time range should be a two-element list of ISO date strings:
        '[["2010-01-01", "2010-12-31"], ["2011-01-01", "2011-12-31"]]'
        This defines the temporal periods to analyse. If not provided, all available
        time ranges for the product will be used automatically.
    """

    if time_ranges:
        if isinstance(time_ranges, str):
            # from JSON string to a Python list
            try:
                time_ranges = json.loads(time_ranges)
            except Exception as e:
                raise click.BadParameter(f"Invalid JSON string for --time_ranges: {e}")
        elif not isinstance(time_ranges, list):
            raise click.BadParameter("Expected time_ranges as a list or JSON string.")

        # check that time_ranges is a list of pairs (start and end dates)
        try:
            assert all(isinstance(t, list) and len(t) == 2 for t in time_ranges)
            # convert inner lists to tuples for consistent use later
            time_ranges = [tuple(t) for t in time_ranges]
        except Exception as e:
            raise click.BadParameter(f"Invalid structure for --time_ranges: {e}")

    else:
        # If no input provided, generate default time ranges for the product
        time_ranges = _generate_time_ranges(product)

    with tempfile.TemporaryDirectory() as temp_dir:

        with Pool(processes=n_processes) as pool:
            pool.starmap(
                _process_product_one_time_range, [(product, time_range, temp_dir) for time_range in time_ranges]
            )

        no_data_count_df = _merge_all_times_outputs(product, temp_dir, output_dir) # this also saves the file as CSV

        _plot_and_save_per_product_variable_time(
            no_data_count_df,
            output_dir,
            temp_dir,
            vmax=vmax_nodata_ratio,
            exclude_band=exclude_band,
        )
    

if __name__ == "__main__":
    process_product()