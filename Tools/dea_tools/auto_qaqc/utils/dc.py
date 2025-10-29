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
    x_col, y_col, 
    nodata_outlier_col, 
    change_outlier_col,
    ard_lineage_ids_col,
    gqa_mean_list_col,
    gqa_mean_mean_col,
    fmask_clear_list_col,
    fmask_clear_mean_col,
    fmask_cloud_list_col,
    fmask_cloud_mean_col,
    fmask_water_list_col,
    fmask_water_mean_col,
    fmask_cloud_shadow_list_col,
    fmask_cloud_shadow_mean_col,
    fmask_snow_list_col,
    fmask_snow_mean_col,
)

logging.basicConfig(
    level=logging.INFO,  
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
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
        return (x, y)
    else:
        props = ds.metadata_doc.get('properties', {})
        path = int(props.get('landsat:wrs_path'))
        row = int(props.get('landsat:wrs_row'))
        return (path, row)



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



# def _generate_time_ranges_for_tile(dc, product_name, xy_combo):
#     """
#     Retrieves available time ranges for a product restricted to a specific tile (xy_combo).
#     """
#     dc = _get_dc()
#     datasets = dc.index.datasets.search(product=product_name)
#     time_ranges = set()
#     for ds in datasets:
#         if _extract_spatial_index(ds) == xy_combo:
#             time_ranges.add((ds.time.begin.date().isoformat(), ds.time.end.date().isoformat()))
#     return sorted(time_ranges)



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
    If ard_products is provided, the search will be forced to look for those datasets only.
    ard_products defines what ARD to look for and use coordinates and time range to find the ARD tile IDs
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



def _extract_gqa_and_fmask(df, nodata_outlier_col=None, change_outlier_col=None):
    """
    For each row in df['ard_lineage_ids'] generated in processing/qaqc_tiles.py, extract:
      - list and mean of gqa:mean_xy
      - list and mean of fmask values
    Returns four lists, to be added as columns in df
    """  
    dc = _get_dc()
    # create cache dictionary to store fmask and GQA metadata and avoid duplicating this process in case same ARD IDs occur more than once
    cache = {}  # key: tuple from list of ARD IDs, value: extracted metadata
    
    # prepare lists that will be used to populate df, with None as value all rows initially
    n = len(df)
    gqa_lists, gqa_mean = [None]*n, [None]*n
    clear_lists, clear_mean = [None]*n, [None]*n
    cloud_lists, cloud_mean = [None]*n, [None]*n
    water_lists, water_mean = [None]*n, [None]*n
    shadow_lists, shadow_mean = [None]*n, [None]*n
    snow_lists, snow_mean = [None]*n, [None]*n

    # exclude None values, so the check below to skip non-outliers does not break
    outlier_cols = [i for i in [nodata_outlier_col, change_outlier_col] if i] 

    for idx, row in df.iterrows():
        if all(row[col]==0 for col in outlier_cols): # no outliers in any outlier column (1==outlier, 0==ok)
            continue  # skip non-outliers, move to next row

        # above if condition not realised: consider row as outlier and extract data
        ids = row[ard_lineage_ids_col]

        key = tuple(sorted(ids))
        
        if key in cache: # assign fmask and gqa values to the ones already stored in cache
            gqa_vals, clear_vals, cloud_vals, water_vals, shadow_vals, snow_vals, gqa_m, clear_m, cloud_m, water_m, shadow_m, snow_m = cache[key]
            
        else: # need to extract data and store them in cache
            gqa_vals, clear_vals, cloud_vals, water_vals, shadow_vals, snow_vals = [], [], [], [], [], []
    
            for i in ids:
                props = dc.index.datasets.get(i).metadata_doc['properties']
                gqa_vals.append(props['gqa:mean_xy'])
                clear_vals.append(props['fmask:clear'])
                cloud_vals.append(props['fmask:cloud'])
                water_vals.append(props['fmask:water'])
                shadow_vals.append(props['fmask:cloud_shadow'])
                snow_vals.append(props['fmask:snow'])

            # convert to floats, to avoid dtype error
            gqa_vals = np.array(gqa_vals, dtype='float64')
            clear_vals = np.array(clear_vals, dtype='float64')
            cloud_vals = np.array(cloud_vals, dtype='float64')
            water_vals = np.array(water_vals, dtype='float64')
            shadow_vals = np.array(shadow_vals, dtype='float64')
            snow_vals = np.array(snow_vals, dtype='float64')
            
            gqa_m = np.nanmean(gqa_vals)
            clear_m = np.nanmean(clear_vals)
            cloud_m = np.nanmean(cloud_vals)
            water_m = np.nanmean(water_vals)
            shadow_m = np.nanmean(shadow_vals)
            snow_m = np.nanmean(snow_vals)

            # cache data extracted
            cache[key] = gqa_vals, clear_vals, cloud_vals, water_vals, shadow_vals, snow_vals, gqa_m, clear_m, cloud_m, water_m, shadow_m, snow_m

        # add outlier metadata in the lists at same position of corresponding df row
        gqa_lists[idx] = gqa_vals
        clear_lists[idx] = clear_vals
        cloud_lists[idx] = cloud_vals
        water_lists[idx] = water_vals
        shadow_lists[idx] = shadow_vals
        snow_lists[idx] = snow_vals

        # add mean values
        gqa_mean[idx] = gqa_m
        clear_mean[idx] = clear_m
        cloud_mean[idx] = cloud_m
        water_mean[idx] = water_m
        shadow_mean[idx] = shadow_m 
        snow_mean[idx] = snow_m

    return {
        gqa_mean_list_col: gqa_lists,
        gqa_mean_mean_col: gqa_mean,
        fmask_clear_list_col: clear_lists,
        fmask_clear_mean_col: clear_mean,
        fmask_cloud_list_col: cloud_lists,
        fmask_cloud_mean_col: cloud_mean,
        fmask_water_list_col: water_lists,
        fmask_water_mean_col: water_mean,
        fmask_cloud_shadow_list_col: shadow_lists,
        fmask_cloud_shadow_mean_col: shadow_mean,
        fmask_snow_list_col: snow_lists,
        fmask_snow_mean_col: snow_mean,
    }
