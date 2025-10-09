# dc.py 
"""
Datacube-related utility functions for auto QA/QC module
"""

from datetime import datetime
import warnings
import datacube
import logging 
import numpy as np

from utils.general import _get_start_end, _get_dataset_centre

from config.constants import (
    x_col, y_col, path_col, row_col,
)

# global datacube connection
DC = None
def _get_dc():
    global DC
    if DC is None:
        DC = datacube.Datacube(app="auto_qaqc")
    return DC


def _extract_spatial_index(ds):
    """
    Extracts spatial index (x/y or path/row) from dataset metadata.
    """
    region_code = getattr(ds.metadata, 'region_code')
    if 'x' in region_code and 'y' in region_code:
        x = int(region_code[1:3])
        y = int(region_code[-2:])
        return {x_col: x, y_col: y}
    else:
        props = ds.metadata_doc.get('properties', {})
        path = int(props.get('landsat:wrs_path'))
        row = int(props.get('landsat:wrs_row'))
        return {path_col: path, row_col: row}



def _generate_time_ranges(product_name):
    """
    Retrieves all available time ranges for a product from the datacube index.
    """
    dc = _get_dc()
    datasets = dc.index.datasets.search(product=product_name)
    time_ranges = set()
    for ds in datasets:
        time_ranges.add((ds.time.begin.date().isoformat(), ds.time.end.date().isoformat()))
    return sorted(time_ranges)



def _select_scenes(list_products, start_date, end_date, x=None, y=None, crs=None):
    """
    Retrieves datasets for a list of products within a specified time range.
    It takes a list of products, ideally similar products that can be combined (e.g., ga_ls8c_ard_3,ga_ls9c_ard_3)
    Dates format: YYYY-MM-DD
    When x, y are None all spatial extent is searched, when crs is None use default lat/lon
    """
    # individual instance every process to avoid issues accessing data
    dc = datacube.Datacube(app=f"{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}") 

    time_range = (start_date, end_date)

    all_prod_ds = dc.find_datasets(product=list_products, time=time_range, x=x, y=y, crs=crs)

    return all_prod_ds



def _walk_to_ard(dataset_id):
    """
    Recursively searches upstream lineage until ARD datasets are found.
    Returns a list of ARD dataset IDs (product names containing 'ard_3').
    """
    dc = _get_dc()
    lineage = dc.index.datasets.get(dataset_id, include_sources=True).sources

    ard_lineage_ids = []

    for source in lineage.values():
        if 'ard_3' in source.product.name:
            ard_lineage_ids.append(source.id)
        else:
            # recursive search upstream
            ard_lineage_ids.extend(_walk_to_ard(source.id))

    return ard_lineage_ids



def _get_lineage_ard_ids(deriv_tile_id, ard_products=None, start_date=None, end_date=None):
    """
    Retrieves all the IDs of ARD scenes used to generate a derivative product tile.
    This information is included in the metadata as 'lineage'.
    Some products use other derivative products as inputs,
    in these cases the function will keep searching upstream until reaching the ARD scenes.
    Some products (e.g. land cover) do not list any 'lineage', so it is possible
    to define what ARD to look for and use coordinates and time range to find the ARD tile IDs
    """
    if ard_products:
        # get centre coords from derivative tile
        dc = _get_dc()
        metadata_doc = dc.index.datasets.get(deriv_tile_id).metadata_doc
        
        shape, transform = metadata_doc['grids']['default'].values()
        centre_x, centre_y = _get_dataset_centre(shape, transform)
        
        crs = metadata_doc['crs']
        
        lineage = _select_scenes(ard_products, start_date, end_date, x=centre_x, y=centre_y, crs=crs)
        ard_lineage_ids = list(map(lambda x: x.metadata_doc.get('id'), lineage))
    else:
        # automaticlaly retrive lineage
        # recursively walk upstream until ARD datasets found
        ard_lineage_ids = _walk_to_ard(deriv_tile_id)

    return ard_lineage_ids