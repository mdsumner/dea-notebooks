# qaqc_tiles-merge_and_plot-argo.py

"""
Script to merge missing data CSV outputs from per-time-step processing,
and generate summary plots for a given DEA product.

Designed to run after distributed processing saves per-time-step CSVs in:
    <output_dir>/<individual_times_folder_descriptor>/

CSV and plots saved to:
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

Last modified: October 2025
"""

import tempfile
import click

from processing.qaqc_tiles import _merge_all_times_outputs
from plotting.qaqc_tiles_plots import _nodata_plot_and_save_summary, _change_plot_and_save_summary


@click.command()
@click.option(
    "--product",
    type=click.STRING,
    required=True,
    help="DEA product name, e.g., 'ga_ls_landcover_class_cyear_3'."
)
@click.option(
    "--output_dir",
    type=click.STRING,
    required=True,
    help="Base output directory where individual time-step CSVs are stored."
)
@click.option(
    "--vmax_nodata_ratio",
    type=click.FLOAT,
    default=0.4,
    help="Max missing data ratio for plots (default 0.4)."
)
@click.option(
    "--exclude_band",
    type=click.STRING,
    default=None,
    help="Band to exclude from average missing data plots (e.g., 'qa' or 'count')."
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
    "--use_modified_z_score/--no_use_modified_z_score",
    is_flag=True,
    default=False,
    show_default=True,
    help="Whether to use standard Z score or modified Z score for outlier detection, "
    "defaults to standard Z score. "
)
@click.option(
    "--manual_lineage_ard_names",
    type=click.STRING,
    required=False,
    help="Optional string or comma-separated list of ARD products "
    "known to be the lineage of the derivative product analysed. "
    "Examples: 'ga_ls5t_ard_3' or 'ga_ls5t_ard_3,ga_ls7e_ard_3' "
    "This parameters should be used for products that "
    "do not list lineage (e.g. Land Cover). "
    "If not provided, ARD lineage is retrieved automatically."
)


def merge_and_plot(
    product, 
    output_dir, 
    vmax_nodata_ratio, 
    exclude_band,
    z_score_threshold_nodata=None,
    z_score_threshold_changedetection=None,
    use_modified_z_score=False,
    manual_lineage_ard_names=None,
):
    """
    Merge per-time-step CSVs and generate plots and GeoJSON vectors,
    using a temporary working directory for intermediate results.
    Applies outlier detection if z score threshold is provided.
    Automatically retrieves metadata from lineage ARD scenes of outlier tiles,
    or applies a manual ARD search if manual_lineage_ard_names is provided.
    """

    with tempfile.TemporaryDirectory() as temp_dir:

        if manual_lineage_ard_names: # transform long string into list of individual string product names
            manual_lineage_ard_names = manual_lineage_ard_names.split(',')

        # this merges all times and all tiles
        all_times_df = _merge_all_times_outputs(
            product, 
            temp_dir, 
            output_dir,  
            z_score_threshold_nodata=z_score_threshold_nodata, 
            z_score_threshold_changedetection=z_score_threshold_changedetection, 
            modified_z_score=use_modified_z_score,
            lineage_ard_products=manual_lineage_ard_names,
        )

        # output grids for missing data analysis
        _nodata_plot_and_save_summary(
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
    merge_and_plot()


