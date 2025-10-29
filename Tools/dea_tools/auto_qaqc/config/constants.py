# constants.py

"""
Shared constants for auto QA/QC module.
"""

# names of output folder used in no-data count functionality
individual_times_folder_descriptor = 'tile_qaqc_one_time_range'
all_times_folder_descriptor = 'tile_qaqc_all_times'

# for modified z-score
const_mad = 0.6745

# URL to Landsat collection 3 expanded grid
LS_C3_expanded_grid = 'https://data.dea.ga.gov.au/derivative/ga_summary_grid_c3_expanded.geojson'

# ARD metadata columns added when outlier derivative product tile is identified
# the same names are repeated in processing.nodata.py _extract_gqa_and_fmask()
ard_metadata_list_cols = ['gqa_mean_list','fmask_clear_list','fmask_cloud_list','fmask_water_list','fmask_cloud_shadow_list','fmask_snow_list']
ard_metadata_mean_cols = ['gqa_mean_mean','fmask_clear_mean','fmask_cloud_mean','fmask_water_mean','fmask_cloud_shadow_mean','fmask_snow_mean'] # single value

# columns names (for nodata pipeline) - this is useful if needed to change the names without editing multiple scripts
# however, a name change should not change the logic of the content. 
# E.g., 'time_start' could be changed to 'Start Time', but the column will still contain a date representing the start of the time range of interest
product_col = 'product'
dataset_id_col = 'dataset_id'
variable_col = 'variable'
nan_count_col = 'nan_count'
nodata_value_col = 'nodata_value'
nodata_count_col = 'nodata_count'
total_missing_col = 'total_missing'
total_pixels_col = 'total_pixels'
missing_ratio_col = 'missing_ratio'
year_start_col = 'year_start'
year_end_col = 'year_end'
time_start_col = 'time_start'
time_end_col = 'time_end'
x_col = 'x'
y_col = 'y'
path_col = 'path'
row_col = 'row'
z_score_threshold_nodata_col = 'z_score_threshold_nodata'
z_score_threshold_change_col = 'z_score_threshold_changedetection'
nodata_outlier_col = 'outlier_missing_data'
change_outlier_col = 'outlier_change_detection'
past_missing_ratio_col = 'past_missing_ratio'
median_missing_ratio_col = 'median_missing_ratio'
mad_missing_ratio_col = 'mad_missing_ratio'
mean_missing_ratio_col = 'mean_missing_ratio'
stddev_missing_ratio_col = 'stddev_missing_ratio'
nodata_z_score_col = 'nodata_{}_z_score' #{} will be filled with either `standard` or `modified` depending on z score chosen
cat_change_z_score_col = 'categorical_changes_{}_z_score'
cont_change_z_score_col = 'continuous_changes_{}_z_score'
ard_lineage_ids_col = 'ard_lineage_ids'
ard_lineage_count_col = 'ard_lineage_count'
gqa_mean_list_col = 'gqa_mean_list'
gqa_mean_mean_col = 'gqa_mean_mean'
fmask_clear_list_col = 'fmask_clear_list'
fmask_clear_mean_col = 'fmask_clear_mean'
fmask_cloud_list_col = 'fmask_cloud_list'
fmask_cloud_mean_col = 'fmask_cloud_mean'
fmask_water_list_col = 'fmask_water_list'
fmask_water_mean_col = 'fmask_water_mean'
fmask_cloud_shadow_list_col = 'fmask_cloud_shadow_list'
fmask_cloud_shadow_mean_col = 'fmask_cloud_shadow_mean'
fmask_snow_list_col = 'fmask_snow_list'
fmask_snow_mean_col = 'fmask_snow_mean'

# Dictionary with all possible values of categorical products (for each band), except no-data
dea_prod_classes = {
    'ga_ls_landcover_class_cyear_3': {
        'level3': [111,112,124,215,216,220],
        'level4':  [ 
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
            11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
            31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
            41, 42, 43, 44, 50, 51, 52, 53, 54, 55,
            56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
            66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
            76, 77, 78, 79, 80, 81, 82, 83, 84, 85,
            86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
            96, 97, 98, 99, 100, 101, 102, 103, 104,
        ],
    },
}

# Landsat row/path tuples of scenes with only ocean in them
rowpath_all_ocean = [
    (67,123),(67,122),(68,128),(68,97),(69,111),(70,112),(70,111),
    (71,94),(71,93),(72,113),(72,112),(72,94),(72,93),
    (72,92),(72,91),(72,89),(73,93),(73,91),(74,91),(74,89),
    (75,90),(75,89),(75,88),(76,88),(80,79),(82,84)
]

# Landsat row/path tuples of scenes on land only
rowpath_all_land = [
    (72,102),(73,102),(74,102),(75,102),(76,102),(77,102),(78,102),
    (79,102),(80,102),(81,102),(76,93),(77,93),(78,93),(79,93),(80,93),
    (81,93),(82,93),(83,93),(84,93),(85,93),(73,109),(74,109),(75,109),
    (76,109),(77,109),(78,109),(79,109),(80,109),(81,109),(82,109),(73,100),
    (74,100),(75,100),(76,100),(77,100),(78,100),(79,100),(80,100),(81,100),
    (82,100),(78,91),(79,91),(80,91),(81,91),(82,91),(83,91),(84,91),(85,91),
    (72,107),(73,107),(74,107),(75,107),(76,107),(77,107),(78,107),(79,107),
    (80,107),(81,107),(82,107),(73,98),(74,98),(75,98),(76,98),(77,98),
    (78,98),(79,98),(80,98),(81,98),(82,98),(76,114),(77,114),(70,105),
    (71,105),(72,105),(73,105),(74,105),(75,105),(76,105),(77,105),
    (78,105),(79,105),(80,105),(81,105),(73,96),(74,96),(75,96),(76,96),
    (77,96),(78,96),(79,96),(80,96),(81,96),(82,96),(83,96),(84,96),
    (75,112),(76,112),(77,112),(78,112),(79,112),(80,112),(81,112),(71,103),
    (72,103),(73,103),(74,103),(75,103),(76,103),(77,103),(78,103),(79,103),
    (80,103),(81,103),(75,94),(76,94),(77,94),(78,94),(79,94),(80,94),(81,94),
    (82,94),(83,94),(84,94),(85,94),(86,94),(74,110),(75,110),(76,110),
    (77,110),(78,110),(79,110),(80,110),(81,110),(82,110),(72,101),(73,101),
    (74,101),(75,101),(76,101),(77,101),(78,101),(79,101),(80,101),(81,101),
    (77,92),(78,92),(79,92),(80,92),(81,92),(82,92),(83,92),(84,92),(85,92),
    (71,108),(72,108),(73,108),(74,108),(75,108),(76,108),(77,108),(78,108),
    (79,108),(80,108),(81,108),(82,108),(73,99),(74,99),(75,99),(76,99),
    (77,99),(78,99),(79,99),(80,99),(81,99),(82,99),(79,90),(80,90),(81,90),
    (82,90),(72,106),(73,106),(74,106),(75,106),(76,106),(77,106),(78,106),
    (79,106),(80,106),(81,106),(71,97),(72,97),(73,97),(74,97),(75,97),
    (76,97),(77,97),(78,97),(79,97),(80,97),(81,97),(82,97),(83,97),(75,113),
    (76,113),(77,113),(78,113),(79,113),(70,104),(71,104),(72,104),(73,104),
    (74,104),(75,104),(76,104),(77,104),(78,104),(79,104),(80,104),(81,104),
    (74,95),(75,95),(76,95),(77,95),(78,95),(79,95),(80,95),(81,95),(82,95),
    (83,95),(84,95),(85,95),(75,111),(76,111),(77,111),(78,111),(79,111),
    (80,111),(81,111),(82,111),(83,111)
]

# Landsat row/path tuples of scenes on the coast (containing both ocean and land)
rowpath_coast = [
    (68,102),(69,102),(70,102),(71,102),(82,102),(83,102),(74,93),(75,93),
    (86,93),(87,93),(88,93),(69,109),(70,109),(71,109),(72,109),(83,109),
    (84,109),(66,100),(67,100),(71,100),(72,100),(83,100),(84,100),(75,116),
    (76,116),(77,116),(78,116),(75,91),(76,91),(77,91),(86,91),(87,91),
    (88,91),(89,91),(90,91),(91,91),(67,107),(68,107),(69,107),(70,107),
    (71,107),(83,107),(84,107),(77,89),(78,89),(79,89),(80,89),(81,89),
    (82,89),(83,89),(84,89),(85,89),(86,89),(88,89),(89,89),(90,89),(66,98),
    (67,98),(68,98),(69,98),(70,98),(71,98),(72,98),(83,98),(84,98),(85,98),
    (74,114),(75,114),(78,114),(79,114),(80,114),(81,114),(67,105),(68,105),
    (69,105),(82,105),(83,105),(70,96),(71,96),(72,96),(85,96),(86,96),
    (87,96),(73,112),(74,112),(82,112),(83,112),(84,112),(85,112),(67,103),
    (68,103),(69,103),(70,103),(82,103),(73,94),(74,94),(87,94),(70,110),
    (71,110),(72,110),(73,110),(83,110),(84,110),(85,110),(70,101),(71,101),
    (82,101),(83,101),(84,101),(74,92),(75,92),(76,92),(86,92),(87,92),(88,92),
    (89,92),(90,92),(69,108),(70,108),(83,108),(84,108),(66,99),(67,99),(68,99),
    (69,99),(70,99),(71,99),(72,99),(83,99),(84,99),(85,99),(74,115),(75,115),
    (76,115),(77,115),(78,115),(79,115),(80,115),(76,90),(77,90),(78,90),(83,90),
    (84,90),(85,90),(86,90),(87,90),(88,90),(89,90),(90,90),(91,90),(67,106),
    (68,106),(69,106),(70,106),(71,106),(82,106),(83,106),(84,106),(79,88),
    (80,88),(81,88),(82,88),(83,88),(67,97),(69,97),(70,97),(84,97),(85,97),
    (73,113),(74,113),(80,113),(81,113),(82,113),(83,113),(84,113),(68,104),
    (69,104),(82,104),(83,104),(71,95),(72,95),(73,95),(86,95),(87,95),(71,111),
    (72,111),(73,111),(74,111),(84,111),(85,111)
]