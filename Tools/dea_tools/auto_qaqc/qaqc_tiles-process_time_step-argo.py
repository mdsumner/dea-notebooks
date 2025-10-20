# qaqc_tiles-process_time_step-argo.py

"""
First step for QA/QC analysis of DEA datasets over a specified time range.

This script is designed for distributed execution (e.g., one pod per time range in Argo Workflows).
It computes QA/QC statistics for a single product and time range, and it is meant to save results 
to a shared output directory.

Supports detection of problematic tiles using the modified z-score:
  *Compares current missing ratio (x) to previous years (median, MAD) using: 0.6745*(x - median) / MAD
   MAD is zero, fall back to use a very small float to allow division
  *Tiles with a |z| value above a the provided threshold are flagged as outliers.
   This indicates an unusual ratio of missing data points in either direction,
   either considerably more or considerably fewer than expected.
   Outlier tiles are marked in the output figure with a dot symbol overlay.
  *A similar approach is followed for identifying tiles with potential problematic change in pixel categorical values.
   With the difference of a mean modified z-score of all classes being compared with the threshold provided.
   For continous data, the modified z-score is calculated per pixel and then the mean across all pixels
   is calculated anf compared with the threshold.
  *If a tile is identified to be an outlier, its lineage ARD scenes number and metadata are extracted.
   ARD lineage is retrived automatically, unless a specific ARD product is provided.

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
import geopandas as gpd
from processing.qaqc_tiles import _process_product_one_time_range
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
    "--output_dir",
    type=click.STRING,
    required=True,
    help="Directory where the output CSV will be saved. Should be shared across jobs."
)
@click.option(
    "--calculate_z_score/--no_z_score",
    is_flag=True,
    default=False,
    show_default=True,
    help="Whether to compute Z score for missing data pixels ratio "
    "to then flag an outlier tile. Z score is computed using 5 previous "
    "time steps. Defaults to False. "
)

def process_single_time_step(
    product, 
    start_date, 
    end_date, 
    output_dir, 
    calculate_z_score,
):
    """
    Process missing data statistics for a single DEA product over a specified time range.

    This function:
    - Processes one product for one time interval.
    - Uses a temporary directory to store intermediate CSV output.
    - After processing, moves or copies the temporary CSV to a permanent shared output directory.
    - Is intended to be run independently for distributed workflows (e.g., Argo Workflow pods).

    Parameters
    ----------
    product : str
        DEA product name, e.g., 'ga_ls_landcover_class_cyear_3'.

    start_date : str
        Start date of the time range, in 'YYYY-MM-DD' format.

    end_date : str
        End date of the time range, in 'YYYY-MM-DD' format.

    output_dir : str
        Base directory for storing final CSV output. This directory should be
        accessible by all workers in distributed execution. The final CSV will
        be saved under a subdirectory defined by `individual_times_folder_descriptor`.

    calculate_z_score : bool
        Whether to compute Z score for missing data pixels ratio to then flag an outlier tile. 
        Z score is computed using 5 previous time steps.
        Defaults to False. 
        If False, only raw counts will be included in output files.

    Outputs
    -------
    Writes a CSV file to:
        <output_dir>/<individual_times_folder_descriptor>/<product>_<start_date>_<end_date>.csv
    """

    time_range = (start_date, end_date)

    # Use a temporary directory for intermediate CSV output
    with tempfile.TemporaryDirectory() as temp_dir:
        ls_grid = gpd.read_file(LS_C3_expanded_grid) # read landsat grid
        xy_combos = list(ls_grid[['ix', 'iy']].drop_duplicates().itertuples(index=False, name=None)) # list of unique x/y combinations used to identify tiles in the grid

        all_time_ranges = None
        z_scores = False
        if calculate_z_score:
            all_time_ranges = _generate_time_ranges(product)
            z_scores = True
        
        temp_csv = _process_product_one_time_range(product, time_range, xy_combos, temp_dir, all_time_ranges, z_scores)

        # Determine final output path (filename)
        _, final_output_path = _nodata_output_paths(
            product,
            individual_times_folder_descriptor,
            output_dir,
            time_start=start_date,
            time_end=end_date
        )

        # Write/move temp CSV to final output location
        _write_output(temp_csv, final_output_path)



if __name__ == "__main__":
    process_single_time_step()
