# no_data_merge_and_plot.py

"""
Script to merge missing data CSV outputs from per-time-step processing,
and generate summary plots for a given DEA product.

Designed to run after distributed processing saves per-time-step CSVs in:
    <output_dir>/<individual_times_folder_descriptor>/

Merged CSV and plots saved to:
    <output_dir>/<all_times_folder_descriptor>/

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

import os
import tempfile
import click

from processing.no_data import _merge_all_times_outputs_s3
from plotting.no_data_plots import _plot_and_save_per_product_variable_time
from config.constants import individual_times_folder_descriptor, all_times_folder_descriptor



@click.command()
@click.option(
    "--product",
    type=str,
    required=True,
    help="DEA product name, e.g., 'ga_ls_landcover_class_cyear_3'."
)
@click.option(
    "--output_dir",
    type=str,
    required=True,
    help="Base output directory where individual time-step CSVs are stored."
)
@click.option(
    "--vmax_nodata_ratio",
    type=float,
    default=0.4,
    help="Max missing data ratio for plots (default 0.4)."
)
@click.option(
    "--exclude_band",
    type=str,
    default=None,
    help="Band to exclude from average missing data plots (e.g., 'qa' or 'count')."
)

def merge_and_plot(product, output_dir, vmax_nodata_ratio, exclude_band):
    """
    Merge per-time-step CSVs and generate plots,
    using a temporary working directory for intermediate results.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        
        no_data_count_df = _merge_all_times_outputs_s3(product, temp_dir, output_dir)

        ### TO DO: create new fucntion adn sub functions for adjusting the part below to work on saved intermediary files rather than temp directory

        _plot_and_save_per_product_variable_time(
            product,
            no_data_count_df,
            output_dir,
            temp_dir,
            vmax=vmax_nodata_ratio,
            exclude_band=exclude_band,
        )


if __name__ == "__main__":
    merge_and_plot()


