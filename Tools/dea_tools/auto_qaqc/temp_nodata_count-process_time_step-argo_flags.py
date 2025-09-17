# nodata_count-process_time_step-argo.py
"""
First step for assessing missing data (NaNs and NoData values) in DEA datasets
over a specified time range.

This script is designed for distributed execution (e.g., one pod per time range in Argo Workflows).
It computes missing data statistics for a single product and time range, and it is meant to save results 
to a shared output directory.
Supports automatic thresholds for acceptable missing data ratios per tile. Thresholds are computed 
dynamically as median + 3 × MAD (median absolute deviation).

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

Last modified: September 2025
"""
import click
import tempfile
from processing.nodata import _process_product_one_time_range, _process_product_one_time_range_auto_thresholds
from config.constants import individual_times_folder_descriptor
from utils.io import _nodata_output_paths, _write_output
from utils.general import _generate_time_ranges

@click.command()
@click.option(
    "--product",
    type=str,
    required=True,
    help="The name of the DEA product (e.g., 'ga_ls_landcover_class_cyear_3')."
)
@click.option(
    "--start_date",
    type=str,
    required=True,
    help="Start date for the time range (YYYY-MM-DD)."
)
@click.option(
    "--end_date",
    type=str,
    required=True,
    help="End date for the time range (YYYY-MM-DD)."
)
@click.option(
    "--output_dir",
    type=str,
    required=True,
    help="Directory where the output CSV will be saved. Should be shared across jobs."
)
@click.option(
    "--auto_thresholds/--no_thresholds",
    is_flag=True,
    default=False,
    help="Whether to use automatic thresholds of acceptable "
         "no-data count per tile, or just return raw counts. "
         "Defaults to no thresholds."
)


def process_single_time_step(
    product, 
    start_date, 
    end_date, 
    output_dir, 
    auto_thresholds,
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

    auto_thresholds : bool  
        Whether to use automatic thresholds of acceptable no-data count per tile,  
        or just return raw counts.  
        If True, thresholds are computed as median + 3 × MAD (median absolute deviation)  
        of missing ratios from the previous five time steps (or all previous if fewer than five).  
        Tiles with missing ratios below or equal to the threshold are considered normal and will be masked (set to NA),  
        so only suspicious (potentially problematic) tiles remain in the output.

    Outputs
    -------
    Writes a CSV file to:
        <output_dir>/<individual_times_folder_descriptor>/<product>_<start_date>_<end_date>.csv
    """

    time_range = (start_date, end_date)

    # Use a temporary directory for intermediate CSV output
    with tempfile.TemporaryDirectory() as temp_dir:
        if auto_thresholds:
            all_time_ranges = _generate_time_ranges(product)
            temp_csv = _process_product_one_time_range_auto_thresholds(product, time_range, all_time_ranges, temp_dir)

        else:
            temp_csv = _process_product_one_time_range(product, time_range, temp_dir)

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
