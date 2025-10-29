# nodata_plots.py
"""
Plotting utilities for visualising missing data in a tiles grid.
"""

import os
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import logging

from utils.io import _is_s3, _qaqc_summary_prod_output_paths, _write_output, _save_plot
from utils.general import _aggregate_df, _nodata_same_for_all_bands, _safe_join_list

from config.constants import (
    all_times_folder_descriptor, 
    LS_C3_expanded_grid,
    ard_metadata_list_cols,
    ard_metadata_mean_cols,
    ard_lineage_ids_col,
    x_col, y_col, path_col, row_col,
    product_col, 
    dataset_id_col,
    variable_col,
    missing_ratio_col,
    time_start_col,
    time_end_col,
    nodata_outlier_col,
    change_outlier_col,
    nodata_z_score_col,
    cat_change_z_score_col,
    cont_change_z_score_col,
    z_score_threshold_nodata_col,
    z_score_threshold_change_col,
    median_missing_ratio_col,
    mad_missing_ratio_col,
    mean_missing_ratio_col,
    stddev_missing_ratio_col,
    past_missing_ratio_col,
)

logging.basicConfig(
    level=logging.INFO,  
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)



def _get_grid_and_add_results(df):
    """
    Loads a grid from DEA GeoJSON and adds result values from a DataFrame.
    If outlier column is in df, it also adds an 'outlier' attribute.
    Returns a GeoDataFrame.
    """
    x_tile_col, y_tile_col = x_col, y_col
    ix_col, iy_col = 'ix', 'iy' # these are from the GeoJSON

    gdf = gpd.read_file(LS_C3_expanded_grid)

    # merge grid with values on tile coordinates
    # this part decides what columns are included in ouptu GeoJSON
    merged = gdf.merge(
        df,
        left_on=[ix_col, iy_col],
        right_on=[x_tile_col, y_tile_col],
        how="left",
    )
    return merged



def _plot_missing_grid(df, col_to_plot, outlier_col, vmax=1, title=None):
    """
    Generates a grid plot of missing data ratios across tiles.
    """
    if {x_col, y_col}.issubset(df.columns):
        x_tile_col, y_tile_col = x_col, y_col
    else:
        raise ValueError("dataframe must contain (x,y) columns")

    pivot = df.pivot(index=y_tile_col, columns=x_tile_col, values=col_to_plot)
    pivot = pivot.sort_index(ascending=False)
    pivot = pivot.sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(8, 7))

    # mask nans for main plot (so they are transparent)
    main_data = np.ma.masked_invalid(pivot.values)

    # plot main data with gnuplot colormap
    cax = ax.imshow(main_data, cmap='gnuplot', vmin=0, vmax=vmax,
                    interpolation='none', aspect='auto')

    # mask everything except exact zeros
    zero_mask = (pivot.values != 0)

    # create overlay: 1 where value == 0, masked elsewhere
    overlay = np.ma.masked_array(np.ones_like(pivot.values), mask=zero_mask)

    gray_cmap = ListedColormap([[0.75, 0.75, 0.75, 1.0]])

    # overlay gray where values == 0
    ax.imshow(overlay, cmap=gray_cmap, interpolation='none', aspect='auto')

    # if included outliers, add dots to indicate those
    if outlier_col in df.columns:
        df_outliers = df.loc[df[outlier_col]==1, [x_tile_col, y_tile_col, outlier_col]]

        for _, row in df_outliers.iterrows():
            x = row[x_tile_col]
            y = row[y_tile_col]
            # find column and row indices of outlier tile
            if x in pivot.columns and y in pivot.index:
                x_idx = pivot.columns.get_loc(x)
                y_idx = pivot.index.get_loc(y)
                ax.scatter(
                    x_idx, y_idx,
                    color='#c0f9ff',      
                    edgecolors='black', 
                    s=10,
                    marker='o',
                    linewidth=0.5
                )


    ax.set_xlabel(x_tile_col)
    ax.set_ylabel(y_tile_col)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticklabels(pivot.index)
    plt.setp(ax.get_xticklabels(), rotation=90)

    # grid lines between tiles
    ax.set_xticks(np.arange(-0.5, len(pivot.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(pivot.index), 1), minor=True)
    ax.grid(which='minor', color='gray', linestyle='--', linewidth=0.5)
    ax.tick_params(which='minor', bottom=False, left=False)

    fig.colorbar(cax, ax=ax, label=col_to_plot)

    if title:
        ax.set_title(title)

    plt.tight_layout()

    return fig


def _nodata_plot_and_save_summary(
    product,
    df,
    output_dir, 
    temp_dir,
    vmax=1,
    exclude_band=None,
    modified_z_score=False,
):
    """
    Create and save grids for each product-time_range combination:
    - Mean missing ratio across main bands per tile, outliers highlighted with dots drawn over tiles
    - Optional plot for excluded band if it has missing data (e.g., quality bands such as 'qa' for FCP and 'count' for geoMAD are excluded except if there are missing data)
    Outputs: PNG figure and GeoJSON file.
    """
    log = logging.getLogger(__name__)

    # get same folder where joined no_data count CSV was saved
    output_dir, _ = _qaqc_summary_prod_output_paths(product,all_times_folder_descriptor,output_dir)

    # group by product and time (ignore variable for now)
    grouped = df.groupby([product_col, time_start_col, time_end_col])

    for (product, t_start, t_end), group_df in grouped:
        log.info(f"no-data plots for product={product}, time={t_start} to {t_end}")

        # check for consistency and trigger csv output if inconsistent
        _nodata_same_for_all_bands(group_df, temp_dir, output_dir, exclude_band)

        # separate quality band if provided
        exclude_rows = group_df[group_df[variable_col] == exclude_band] if exclude_band else pd.DataFrame()
        group_df = group_df[group_df[variable_col] != exclude_band] if exclude_band else group_df

        # determine tile columns
        if {x_col, y_col}.issubset(group_df.columns):
            x_tile_col, y_tile_col = x_col, y_col
        else:
            raise ValueError('Could not determine tile columns (expected x/y)')
        
        # calculate mean missing across bands
        if nodata_outlier_col in group_df.columns:
            cols_to_include = (
                [
                    x_tile_col,
                    y_tile_col,
                    missing_ratio_col,
                    nodata_z_score_col.format('modified' if modified_z_score else 'standard'),
                    z_score_threshold_nodata_col,
                    nodata_outlier_col,
                    past_missing_ratio_col,
                    (median_missing_ratio_col if modified_z_score else mean_missing_ratio_col),
                    (mad_missing_ratio_col if modified_z_score else stddev_missing_ratio_col),
                    ard_lineage_ids_col,
                ]
                + ard_metadata_list_cols
                + ard_metadata_mean_cols
            )
            agg_dict = _aggregate_df(
                group_df[cols_to_include],
                names_cols_with_list=ard_metadata_list_cols+[past_missing_ratio_col,ard_lineage_ids_col],
                name_outlier_col=nodata_outlier_col,
            )
            mean_df = group_df.groupby([x_tile_col, y_tile_col], as_index=False).agg(agg_dict)[cols_to_include]

        else:
            mean_df = group_df.groupby([x_tile_col, y_tile_col], as_index=False)[missing_ratio_col].mean() 

        # outputs
        filename = f"{product}_{t_start}_to_{t_end}"

        # convert columns with lists to strings for compatibility with GeoJSON   
        for col in ard_metadata_list_cols+[ard_lineage_ids_col]:
            mean_df[col] = mean_df[col].apply(_safe_join_list) 

        # generate GeoJSON
        log.info(f"Creating GeoJSON mean missing ratio: {filename}")
        geojson_temp_path = os.path.join(temp_dir, f"mean_missing_{filename}.geojson")
        
        _get_grid_and_add_results(mean_df).to_file(geojson_temp_path, driver='GeoJSON') # create and save figure

        geojson_output_path = f"{output_dir}/plots/mean_missing_{filename}.geojson" if _is_s3(output_dir) else os.path.join(output_dir, 'plots', f"mean_missing_{filename}.geojson")
        _write_output(geojson_temp_path, geojson_output_path) # save in final destination

        # plot and save main bands
        title = f"{product}\nmean missing ratio of all main bands\n{t_start} to {t_end}\nvmax {vmax}"
        log.info(f"Plotting: {title}")
        fig = _plot_missing_grid(mean_df, missing_ratio_col, nodata_outlier_col, vmax=vmax, title=title)
        _save_plot(fig, f"mean_missing_{filename}_vmax{vmax}.png", output_dir, temp_dir)

        # plot and save excluded band if there is missing data (which shouldn't happen and requires investigation)
        if not exclude_rows.empty and not (exclude_rows[missing_ratio_col] == 0).all():
            excl_title = f"{product}\nindividually analysed band: {exclude_band}\n{t_start} to {t_end}\nvmax {vmax}"
            log.info(f"Plotting: {excl_title}")
            fig = _plot_missing_grid(exclude_rows, missing_ratio_col, nodata_outlier_col, vmax=vmax, title=excl_title)
            _save_plot(fig, f"{exclude_band}_{filename}_vmax{vmax}.png", output_dir, temp_dir)



def _change_plot_and_save_summary(
    product,
    df,
    output_dir, 
    temp_dir,
    modified_z_score=False,
):
    """
    Create and save grids for each product-time_range-band combination:
    - z-score per tile, outliers highlighted with dots drawn over tiles
    Outputs: PNG figure and GeoJSON file.
    """
    log = logging.getLogger(__name__)

    if change_outlier_col not in df.columns:
        # change detection column are only functional to detecting outlier, 
        # no columns present if outlier detection was not activated
        return # do nothing

    # get same folder where joined no_data count CSV was saved
    output_dir, _ = _qaqc_summary_prod_output_paths(product,all_times_folder_descriptor,output_dir)

    # group by product-time-band combos
    grouped = df.groupby([product_col, time_start_col, time_end_col, variable_col])

    for (product, t_start, t_end, band), group_df in grouped:
        log.info(f"Plot for change detection z score for product={product}, time={t_start} to {t_end}, band={band}")

        # determine tile columns
        if {x_col, y_col}.issubset(group_df.columns):
            x_tile_col, y_tile_col = x_col, y_col
        else:
            raise ValueError('Could not determine tile columns (expected x/y)')
        
        # outputs
        filename = f"{product}_{band}_{t_start}_to_{t_end}"

        # convert columns with lists to strings for compatibility with GeoJSON   
        for col in ard_metadata_list_cols+[ard_lineage_ids_col]:
            group_df[col] = group_df[col].apply(_safe_join_list) 

        # generate GeoJSON
        log.info(f"Creating GeoJSON change detection: {filename}")
        geojson_temp_path = os.path.join(temp_dir, f"change_detection_{filename}.geojson")
        
        _get_grid_and_add_results(group_df).to_file(geojson_temp_path, driver='GeoJSON') # create and save figure

        geojson_output_path = f"{output_dir}/plots/change_detection_{filename}.geojson" if _is_s3(output_dir) else os.path.join(output_dir, 'plots', f"change_detection_{filename}.geojson")
        _write_output(geojson_temp_path, geojson_output_path) # save in final destination

        # plot and save main bands
        title = f"{product}\nchange detection {'modified' if modified_z_score else 'standard'} z scores\nband={band}\n{t_start} to {t_end}"
        log.info(f"Plotting: {title}")
        col_to_plot = (
            cat_change_z_score_col.format('modified' if modified_z_score else 'standard') 
            if cat_change_z_score_col.format('modified' if modified_z_score else 'standard') 
            in group_df.columns 
            else cont_change_z_score_col.format('modified' if modified_z_score else 'standard')
        )
        fig = _plot_missing_grid(group_df, col_to_plot, change_outlier_col, vmax=None, title=title) # vmax set to None --> trigger default behaviour for vmax
        _save_plot(fig, f"change_detection_{filename}.png", output_dir, temp_dir)