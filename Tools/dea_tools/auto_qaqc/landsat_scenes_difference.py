# landsat_scenes_difference.py
"""
Tools for comparing spatial-temporal coverage between two scene-based Landsat products
(e.g., DEA Landsat ARD vs derived products like water observations).

While this script is designed with ARD vs derived product comparisons in mind,
it is generalisable to any two compatible scene-based products with path/row metadata.
It enables to quantify missing scenes, assess quality via fmask statistics,
and visualise spatial gaps across the DEA Landsat grid.
It can assist with understanding why baseline scenes were excluded from the computation
of a derived product.

This can be used in distributed computing environments (such as Kubernetes or Argo Workflows).
However, it does not have large computational requirements, so caution is needed to not waste resources and costs.

Key Features:
-------------
- Selects datasets (scenes) for each product over a defined time range.
- Counts scenes per Landsat path/row and save output as CSVs for each product.
- Computes absolute and percentage differences in scene counts between products in each path/row.
- Identifies specific reference scenes (e.g. ARD scenes) missing in the comparison product (e.g. Water Observations) and extracts cloud/shadow fmask values.
- Summarises fmask statistics (cloud, shadow, combined) for missing scenes by path/row and save them in a CSV.
- Generates annotated heatmaps showing missing scene counts and average cloud+shadow percentages in each path/row.

Output Structure:
-----------------
- CSVs with scene counts per product and difference metrics.
- CSV listing unmatched reference scenes with cloud/shadow metadata.
- CSV summarising fmask statistics for missing scenes.
- PNG heatmap visualising missing scene counts and cloud+shadow coverage.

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

Last modified: August 2025
"""

import click
import tempfile
import logging

from config.constants import rowpath_all_ocean, rowpath_all_land, rowpath_coast
from utils.general import _select_scenes
from processing.scenes import _count_scenes, _reduce_to_common_scenes, _diff_scenes, _missing_scenes_info, _fmask_summary
from plotting.scenes_plots import _plot_and_save_missing_scenes_and_fmask

@click.command()
@click.option(
    "--reference_products",
    type=click.STRING,
    required=True,
    help="Comma-separated list of reference products. "
    "Commonly, ARD products (e.g., ga_ls8c_ard_3,ga_ls9c_ard_3). "
    "Should be equivalent product, as their scenes will be considered as one product. "
    "Can also be one product only"
)
@click.option(
    "--compared_products",
    type=click.STRING,
    required=True,
    help="Comma-separated list of products that are compared to reference once. "
    "Commonly, derived summary products (e.g., ga_ls_wo_3). "
    "Should be equivalent product, as their scenes will be considered as one product. "
    "Usually, one product only rather than a list"
)
@click.option(
    "--start_date",
    type=click.STRING,
    required=True,
    help="Start date of period of interest "
    "in the format YYYY-MM-DD."
)
@click.option(
    "--end_date",
    type=click.STRING,
    required=True,
    help="End date of period of interest "
    "in the format YYYY-MM-DD."
)
@click.option(
    "--maturity",
    type=click.STRING,
    required=False,
    help="Maturity of scenes to consider - final, interim, nrt'. "
    "Do not include it if no filtering is needed"
)
@click.option(
    "--output_dir",
    type=click.STRING,
    required=True,
    help="Directory where to save output, a folder will be created."
)
@click.option(
    "--vmax",
    type=click.STRING,
    required=False,
    help="Upper limit of number of unmatched scenes to be used for the colour scheme of output figures."
)

def scenes_difference(
    reference_products,
    compared_products,
    start_date,
    end_date,
    maturity,
    output_dir,
    vmax,
):
    """
    Compare scene availability between two sets of DEA products over a given time range.
    - Loads datasets for each product within the specified date range.
    - Counts scenes per path/row for both reference and comparison products (e.g. ARD product and derived product).
    - Computes absolute and percentage differences in scene counts.
    - Identifies reference product scenes missing from the comparison product.
    - Summarises cloud and shadow coverage using fmask for missing scenes.
    - Generates visual outputs for different geographic filters (e.g., land-only, coastal scenes).

    Parameters:
    ----------
    reference_products : str
        Comma-separated list of DEA product names to use as the reference baseline
        Should be equivalent product, as their scenes will be considered as one product
        (e.g., 'ga_ls8c_ard_3,ga_ls9c_ard_3').

    compared_products : str
        Comma-separated list of DEA product names to compare against the reference
        Should be equivalent product, as their scenes will be considered as one product
        (e.g., 'ga_ls_wo_3').

    start_date : str
        Start date of the analysis period in 'YYYY-MM-DD' format.

    end_date : str
        End date of the analysis period in 'YYYY-MM-DD' format.

    maturity : str
        Maturity level of the datasets to include (e.g., 'final', 'interim', 'nrt').
        Use 'all' if no maturity filtering is needed.

    output_dir : str
        Directory path where output CSVs and plots will be saved.
        Sub-folders will be created

    vmax : int
        Upper limit of number of unmatched scenes to be used for colour scheme
        of output figures 

    Returns:
    -------
    None
        Outputs are saved to the specified directory and include:
        - CSVs of scene counts and differences.
        - CSVs of missing scenes and Fmask summaries.
        - Plots visualising scene differences and cloud/shadow statistics.
    """

    log = logging.getLogger(__name__)
    input_params = locals()
    log.info(f"Running comparison of number of scenes for the parameters: {input_params}")

    # if no `maturity` is defined, use all maturities
    if not maturity:
        maturity = 'all'

    # if no `vmax` is defined, default to 20
    if not vmax:
        vmax = 20

    # process input product list
    reference_products_list = [i.strip() for i in reference_products.split(',')]
    compared_products_list = [i.strip() for i in compared_products.split(',')]

    # define names that can be used in file paths
    ref_prod_name = reference_products.replace(',','-')
    comp_prod_name = compared_products.replace(',','-')

    with tempfile.TemporaryDirectory() as temp_dir:

        # get datasets (i.e. scenes) within period of interest
        log.info("Identifying all scenes within the period of interest...\n")
        all_ref_prod_ds = _select_scenes(reference_products_list, start_date, end_date)
        all_comp_prod_ds = _select_scenes(compared_products_list, start_date, end_date)

        # count the scenes for each path/row in the period of interest
        log.info("Counting scenes in each path/row combination within the period of interest...\n")
        ref_count = _count_scenes(all_ref_prod_ds, temp_dir, output_dir, f"count_{ref_prod_name}_maturity_{maturity}_{start_date}_{end_date}", maturity)
        comp_count = _count_scenes(all_comp_prod_ds, temp_dir, output_dir, f"count_{comp_prod_name}_maturity_{maturity}_{start_date}_{end_date}", maturity)

        # reduce to scenes in common (in case grids are slighlty different)
        log.info("Matching scenes grids...\n")
        ref_count, comp_count = _reduce_to_common_scenes(ref_count, comp_count)

        # calculate the differences between scenes of referenc eporduct and the one to compare
        log.info("Calculating differences between products...\n")
        diff_filename = f"absolute_diff_{ref_prod_name}_vs_{comp_prod_name}_maturity_{maturity}_{start_date}_{end_date}" # name for subtraction: reference scenes - product to compare
        perc_filename = f"percentage_diff_{comp_prod_name}_vs_{ref_prod_name}_maturity_{maturity}_{start_date}_{end_date}" # name for ratio: product to compare / reference scenes
        diff_df, perc_df = _diff_scenes(ref_count, comp_count, temp_dir, output_dir, diff_filename, perc_filename)

        # identify scenes of reference product that are not in derived product
        log.info(f"Identifying {ref_prod_name} not used in {comp_prod_name}...\n")
        missing_scenes_filename = f"scenes_of_{ref_prod_name}_not_in_{comp_prod_name}"
        unmatched_df, cloud_by_path_row, shadow_by_path_row, cloud_plus_shadow_by_path_row = _missing_scenes_info(all_ref_prod_ds, all_comp_prod_ds, temp_dir, output_dir, missing_scenes_filename)
        
        # extract cloud and shadows information from fmask
        log.info("Extracting fmaks info...\n")
        cloud_info_filename = f"average_fmask_of_{ref_prod_name}_not_in_{comp_prod_name}"
        cloud_df = _fmask_summary(comp_count, cloud_by_path_row, shadow_by_path_row, cloud_plus_shadow_by_path_row, temp_dir, output_dir, cloud_info_filename)

        # generate final ouptut figures
        log.info("Generating output figures...\n")
        for scenes_included, rowpath_to_exclude in zip(
            ["ALL SCENES", "LAND ONLY", "INLAND AND COAST", "COAST ONLY"],
            [
                None,
                rowpath_all_ocean + rowpath_coast,
                rowpath_all_ocean,
                rowpath_all_land + rowpath_all_ocean,
            ]):

            _plot_and_save_missing_scenes_and_fmask(diff_df, cloud_df, ref_prod_name, comp_prod_name, scenes_included, temp_dir, output_dir, start_date, end_date, rowpath_exclude=rowpath_to_exclude, vmax=vmax)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    scenes_difference()

