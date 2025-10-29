# qaqc_tiles-process_tile_time_step-argo.py

"""
First step for QA/QC analysis of DEA datasets over a specified time range and tile.

This script is designed for distributed execution (e.g., one pod per time range in Argo Workflows).
It computes QA/QC statistics for a single product, tile and time range.

It requires an Argo template that iterate all xy tiles.

For details on the processing pipeline, refer to the description in qaqc_tile-whole-local.py, as the main logic is the same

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
import pandas as pd
from processing.qaqc_tiles import _process_tile_one_time_range
from config.constants import individual_times_folder_descriptor, LS_C3_expanded_grid
from utils.io import _qaqc_summary_prod_output_paths, _write_output
from utils.dc import _generate_time_ranges


@click.command()
@click.option(
    "--product",
    type=click.STRING,
    required=True,
    help="The name of the DEA product (e.g., 'ga_ls_landcover_class_cyear_3')."
)
@click.option(
    "--x_tile",
    type=click.INT,
    required=True,
    help="The x path of the tile of interest (e.g., '48')."
)
@click.option(
    "--y_tile",
    type=click.INT,
    required=True,
    help="The y path of the tile of interest (e.g., '62')."
)
@click.option(
    "--start_date",
    type=click.STRING,
    required=True,
    help="Start date for the time range (YYYY-MM-DD)."
)
@click.option(
    "--end_date",
    type=click.STRING,
    required=True,
    help="End date for the time range (YYYY-MM-DD)."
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
    "--output_dir",
    type=click.STRING,
    required=True,
    help="Directory where the output CSV will be saved. Should be shared across jobs."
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
    "--use_z_score_nodata/--no_z_score_nodata",
    is_flag=True,
    default=False,
    show_default=True,
    help="Whether to compute Z score for missing data pixels ratio "
    "to then flag an outlier tile. Z score is computed using time range defined "
    "Defaults to False. "
)
@click.option(
    "--use_z_score_change/--no_z_score_change",
    is_flag=True,
    default=False,
    show_default=True,
    help="Whether to compute Z score for change detection "
    "to then flag an outlier tile. Z score is computed using time range defined "
    "Defaults to False. "
)

def process_single_tile_time_step(
    product, 
    x_tile,
    y_tile,
    start_date, 
    end_date, 
    previous_steps,
    post_steps,
    output_dir, 
    use_modified_z_score,
    use_z_score_nodata,
    use_z_score_change,
):
    """
    Process missing data statistics for a single DEA product over a specified time range.

    This function:
    - Processes one product for one tile and time interval.
    - Uses a temporary directory to store intermediate CSV output.
    - After processing, moves or copies the temporary CSV to a permanent shared output directory.
    - Is intended to be run independently for distributed workflows (e.g., Argo Workflow pods).

    Parameters
    ----------
    product : str
        DEA product name, e.g., 'ga_ls_landcover_class_cyear_3'.

    x_tile : int
        The x path of the tile of interest.

    y_tile : int
        The y path of the tile of interest.

    start_date : str
        Start date of the time range, in 'YYYY-MM-DD' format.

    end_date : str
        End date of the time range, in 'YYYY-MM-DD' format.

    previous_steps : int
        Set the start of the time range to use for outlier detection. 
        I.e. the time steps before the one on which the outlier detection focuses on 

    post_steps : int
        Set the end of the time range to use for outlier detection. 
        I.e. the time steps after the one on which the outlier detection focuses on 

    output_dir : str
        Base directory for storing final CSV output. This directory should be
        accessible by all workers in distributed execution.

    use_modified_z_score : bool
        Whether to use standard Z score or modified Z score for outlier detection.
        Defaults to standard Z score.

    use_z_score_nodata : bool
        Whether to compute Z score for missing data pixels ratio to then flag an outlier tile. 
        Z score is computed using time range provided.
        Defaults to False. 
        If False, only raw counts will be included in output files.

    use_z_score_change : bool
        Whether to compute Z score for missing data pixels ratio to then flag an outlier tile. 
        Z score is computed using time range provided.
        Defaults to False. 
        If False, only raw counts will be included in output files.

    Outputs
    -------
    Writes a CSV file to:
        <output_dir>/<individual_times_folder_descriptor>/<product>_<start_date>_<end_date>_<xy_combo>.csv
    """

    time_range = (start_date, end_date)
    xy_combo = (x_tile, y_tile)

    all_time_ranges = None
    
    if use_z_score_nodata or use_z_score_change:
        all_time_ranges = _generate_time_ranges(product)

    # Use a temporary directory for intermediate CSV output
    with tempfile.TemporaryDirectory() as temp_dir:
        
        # just need to run fucntion which saves the df in the temporary directory provided
        df_one_tile, temp_csv = _process_tile_one_time_range(
            product, 
            time_range, 
            xy_combo, 
            temp_dir, 
            all_time_ranges, 
            use_z_score_nodata, 
            use_z_score_change, 
            use_modified_z_score, 
            previous_steps, 
            post_steps, 
            True
        )

        # df_one_tile is empty if tile is not in the product (the references grid includes tiles outside main continent and they are not necessarily included in products)
        # continue only if tile exists, do not save empty dataframe
        if not df_one_tile.empty: 
            # Determine final output path (filename)
            _, final_output_path = _qaqc_summary_prod_output_paths(
                product,
                individual_times_folder_descriptor,
                output_dir,
                time_start=start_date,
                time_end=end_date,
                xy_combo=xy_combo,
            )
    
            # Write/move temp CSV to final output location
            # assuming Argo workflow is used to iterate multipe time ranges and all tiles, 
            # this saves a CSV per time_range-tile
            _write_output(temp_csv, final_output_path)


if __name__ == "__main__":
    process_single_tile_time_step()
