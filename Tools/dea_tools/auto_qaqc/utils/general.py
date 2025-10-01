# general.py
"""
General utility functions for auto QA/QC module
"""

from datetime import datetime
import warnings
import datacube
import logging


def _get_start_end(time_range):
    """
    Returns start and end years and dates by splitting a time range string input
    """
    year_start = int(time_range[0][:4])
    year_end = int(time_range[1][:4])
    time_start = time_range[0]  # e.g. '1987-01-01'
    time_end = time_range[1]  # e.g. '1987-12-31'
    return year_start, year_end, time_start, time_end



def _extract_spatial_index(ds):
    """
    Extracts spatial index (x/y or path/row) from dataset metadata.
    """
    region_code = getattr(ds.metadata, 'region_code')
    if 'x' in region_code and 'y' in region_code:
        x = int(region_code[1:3])
        y = int(region_code[-2:])
        return {'x': x, 'y': y}
    else:
        props = ds.metadata_doc.get('properties', {})
        path = int(props.get('landsat:wrs_path'))
        row = int(props.get('landsat:wrs_row'))
        return {'path': path, 'row': row}



def _extract_central_month_year(filename):
    """
    Extracts the central month-year from a filename based on its embedded time range.
    """
    path_parts = filename.split('/')
    file_parts = path_parts[-1].rstrip('.csv').split('_')
    start_str = file_parts[-2]
    end_str = file_parts[-1]
    try:
        start_date = datetime.strptime(start_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_str, '%Y-%m-%d')
        # central month-year between start and end
        mid_date = start_date + (end_date - start_date) / 2
        return datetime(mid_date.year, mid_date.month, 1)
    except ValueError:
        raise ValueError(f"Invalid date format in filename: {filename}")



def _check_for_duplicate_filenames(filenames):
    """
    Raises an error if duplicate filenames are found in the list.
    """
    duplicates = set([f for f in filenames if filenames.count(f) > 1])
    if duplicates:
        raise ValueError(f"Duplicate filenames found: {sorted(duplicates)}")
    else:
        return



def _check_missing_years_from_central_dates(central_dates):
    """
    Warns if any years are missing from the list of central dates.
    """
    years = sorted(set([d.year for d in central_dates]))
    expected_years = list(range(min(years), max(years) + 1))
    missing_years = sorted(set(expected_years) - set(years))

    if missing_years:
        warnings.warn(f'Missing years: {missing_years}', UserWarning)
    else:
        return



def _generate_time_ranges(product_name):
    """
    Retrieves all available time ranges for a product from the datacube index.
    """
    dc = datacube.Datacube(app="get_times_qaqc")
    datasets = dc.index.datasets.search(product=product_name)
    time_ranges = set()
    for ds in datasets:
        time_ranges.add((ds.time.begin.date().isoformat(), ds.time.end.date().isoformat()))
    return sorted(time_ranges)



def _five_previous_time_ranges(all_ranges_list, target_time_range):
    """
    Retrives most recent 5 time steps of the target time step. Or fewer if 5 not available.
    Time steps are treated as time ranges (start and end date of summary product)
    Time ranges are tuples of (start_date, end_date) as ISO strings.
    """

    log = logging.getLogger(__name__)  

    # if time ranges come from _generate_time_ranges() they should be already sorted, but just in case:
    sorted_ranges = sorted(all_ranges_list)

    try:
        target_index = sorted_ranges.index(target_time_range)
    except ValueError:
        raise ValueError(f"Target time range {target_time_range} not found in the list of all ranges.")

    start_index = max(0, target_index - 5) # go back 5 time steps, if not enough then take all (i.e. start from 0)
    previous_ranges = sorted_ranges[start_index:target_index]

    # check number of previous years available
    if len(previous_ranges) == 0:
        raise ValueError(f"No previous time ranges found before {target_time_range}. Cannot compute statistics.")
    elif len(previous_ranges) < 3:
        log.warning(f"\n!!!\nOnly {len(previous_ranges)} previous time ranges found before {target_time_range}. Statistics might not be reliable with fewer than 3 years.\n!!!\n\n\n")

    return previous_ranges



def _select_scenes(list_products, start_date, end_date, x=None, y=None, crs=None):
    """
    Retrieves datasets for a list of products within a specified time range.
    It takes a list of products, ideally similar products that can be combined (e.g., ga_ls8c_ard_3,ga_ls9c_ard_3)
    Dates format: YYYY-MM-DD
    When x, y are None all spatial extent is searched, when crs is None use default lat/lon
    """

    # individual instance every process to avoid issues accessing data
    dc = datacube.Datacube(
        app=f"{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    ) 

    time_range = (start_date, end_date)

    all_prod_ds = dc.find_datasets(product=list_products, time=time_range, x=x, y=y, crs=crs)

    return all_prod_ds



def _get_dataset_centre(shape, transform):
    """ 
    Retrieves centre coordinates of a dataset (tile) given the shape (number of pixels) and transform
    """
    width, height = shape

    cx = width / 2
    cy = height / 2

    scale_x = transform[0]
    translate_x = transform[2]
    scale_y = transform[4]
    translate_y = transform[5]

    x = scale_x * cx + translate_x
    y = scale_y * cy + translate_y

    return x, y 



def _walk_to_ard(dataset_id):
    """
    Recursively searches upstream lineage until ARD datasets are found.
    Returns a list of ARD dataset IDs (product names containing 'ard_3').
    """
    lineage = dc.index.datasets.get(dataset_id, include_sources=True).sources

    ard_lineage_ids = []

    for source in lineage.values():
        if 'ard_3' in source.product.name:
            ard_lineage_ids.append(source.id)
        else:
            # recurse upstream
            ard_lineage_ids.extend(_walk_to_ard(source.id))

    return ard_lineage_ids



def _get_lineage_ard_ids(deriv_product, deriv_tile_id, ard_products=None, time_range=None):
    """
    Retrieves all the IDs of ARD scenes used to generate a derivative product tile.
    This information is included in the metadata as 'lineage'.
    Some products use other derivative products as inputs,
    in these cases the function will keep searching upstream until reaching the ARD scenes.
    Some products (e.g. land cover) do not list any 'lineage', so it is possible
    to define what ARD to look for and use coordinates and time range to find the ARD tile IDs
    """

    if ard_products and time_range:
        # get centre coords from derivative tile
        shape, transform = dc.find_datasets(product=deriv_product, id=deriv_tile_id)[0].metadata_doc['grids']['default'].values() # hard-coded [0] because when search with ID get only one dataset anyway
        centre_x, centre_y = _get_dataset_centre(shape, transform)
        _, _, start_date, end_date = _get_start_end(time_range)
        lineage = _select_scenes(ard_products, start_date, end_date, x=centre_x, y=centre_y, crs='epsg:3577')
        ard_lineage_ids = list(map(lambda x: x.metadata_doc.get("id"), lineage))

    else:
        # automaticlaly retrive lineage
        # recursively walk upstream until ARD datasets found
        ard_lineage_ids = _walk_to_ard(deriv_tile_id)

    return ard_lineage_ids
