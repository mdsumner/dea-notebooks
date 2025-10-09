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

from utils.io import _is_s3, _nodata_output_paths, _write_output
from utils.general import _aggregate_df
from processing.nodata import _nodata_same_for_all_bands

from config.constants import (
    all_times_folder_descriptor, 
    LS_C3_expanded_grid,
    ard_metadata_list_cols,
    ard_metadata_mean_cols,
    x_col, y_col, path_col, row_col,
    product_col, 
    dataset_id_col,
    variable_col,
    missing_ratio_col,
    time_start_col,
    time_end_col,
    outlier_col,
    z_score_col,
    median_missing_ratio_col,
    mad_missing_ratio_col,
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
    if {x_col, y_col}.issubset(df.columns):
        x_tile_col, y_tile_col = x_col, y_col
        ix_col, iy_col = 'ix', 'iy' # these are from the GeoJSON
        path_to_grid = LS_C3_expanded_grid
    elif {path_col, row_col}.issubset(df.columns):
        x_tile_col, y_tile_col = path_col, row_col
        #ix_col, iy_col =
        #path_to_grid = 
    else:
        raise ValueError("dataframe must contain either (x,y) or (path,row) columns")

    gdf = gpd.read_file(path_to_grid)

    # merge grid with values on tile coordinates
    # this part decides what columns are included in ouptu GeoJSON
    merged = gdf.merge(
        df[
            [x_tile_col, y_tile_col, missing_ratio_col]
            + (
                [
                    outlier_col,
                    past_missing_ratio_col,
                    median_missing_ratio_col,
                    mad_missing_ratio_col,
                    z_score_col,
                ]
                + ard_metadata_list_cols
                + ard_metadata_mean_cols
                if outlier_col in df.columns
                else []
            )
        ],
        left_on=[ix_col, iy_col],
        right_on=[x_tile_col, y_tile_col],
        how="left",
    )
    return merged



def _plot_missing_grid(df, vmax=1, title=None):
    """
    Generates a grid plot of missing data ratios across tiles.
    """
    if {x_col, y_col}.issubset(df.columns):
        x_tile_col, y_tile_col = x_col, y_col
    elif {path_col, row_col}.issubset(df.columns):
        x_tile_col, y_tile_col = path_col, row_col
    else:
        raise ValueError("dataframe must contain either (x,y) or (path,row) columns")

    pivot = df.pivot(index=y_tile_col, columns=x_tile_col, values=missing_ratio_col)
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

    fig.colorbar(cax, ax=ax, label=missing_ratio_col)

    if title:
        ax.set_title(title)

    plt.tight_layout()

    return fig



def _plot_and_save_summary(
    product,
    df,
    output_dir, 
    temp_dir,
    vmax=1,
    exclude_band=None,
):
    """
    create and save plots for each product-time range combination
    average missing ratio across all non-quality bands
    still check for inconsistent nodata counts across bands and output warning csv if needed
    quality bands such as 'qa' for FCP and 'count' for geoMAD are excluded except if there are missing data,
    as we don't expect any missing data in those bands.
    Outputs are .png figure and GeoJSON vector file.
    """
    log = logging.getLogger(__name__)

    # get same folder where joined no_data count CSV was saved
    output_dir, _ = _nodata_output_paths(product,all_times_folder_descriptor,output_dir)

    # group by product and time (ignore variable for now)
    grouped = df.groupby([product_col, time_start_col, time_end_col])

    for (product, t_start, t_end), group_df in grouped:
        log.info(f"processing product={product}, time={t_start} to {t_end}")

        # check for consistency and trigger csv output if inconsistent
        _nodata_same_for_all_bands(
            df=group_df,
            temp_dir=temp_dir,
            output_dir=output_dir,
            exclude_band=exclude_band,
        )

        # separate quality band
        if exclude_band is not None:
            exclude_rows = group_df[(group_df[variable_col] == exclude_band)]
            group_df = group_df[group_df[variable_col] != exclude_band]
        else:
            exclude_rows = pd.DataFrame()

        # determine tile columns
        if {x_col, y_col}.issubset(group_df.columns):
            x_tile_col, y_tile_col = x_col, y_col
        elif {path_col, row_col}.issubset(group_df.columns):
            x_tile_col, y_tile_col = path_col, row_col
        else:
            raise ValueError('Could not determine tile columns (expected x/y or path/row)')
        
        # calculate mean missing across bands
        if outlier_col in group_df.columns:
            cols_to_include = (
                [
                    x_tile_col,
                    y_tile_col,
                    missing_ratio_col,
                    z_score_col,
                    outlier_col,
                    past_missing_ratio_col,
                    median_missing_ratio_col,
                    mad_missing_ratio_col,
                ]
                + ard_metadata_list_cols
                + ard_metadata_mean_cols
            )

            # force columns to numeric format to avoid dtype errors
            group_df[cols_to_include] = group_df[cols_to_include].apply(pd.to_numeric).astype(float)
            
            agg_dict = _aggregate_df(
                group_df[cols_to_include],
                names_cols_with_list=ard_metadata_list_cols,
                name_outlier_col=outlier_col,
            )
            mean_df = group_df.groupby([x_tile_col, y_tile_col], as_index=False).agg(agg_dict)[cols_to_include]

        else:
            # force columns to numeric format to avoid dtype errors
            group_df[missing_ratio_col] = pd.to_numeric(group_df[missing_ratio_col]).astype(float)
            
            mean_df = group_df.groupby([x_tile_col, y_tile_col], as_index=False)[missing_ratio_col].mean() 

        # generate GeoJSON output
        grid = _get_grid_and_add_results(mean_df)

        # save GeoJSON output
        safe_filename = f"{product}_mean_missing_{t_start}_to_{t_end}".replace(":", "-").replace(" ", "_")
        log.info(f"Creating GeoJSON mean missing ratio: {safe_filename}")
        
        geojson_temp_path = os.path.join(temp_dir, f"{safe_filename}.geojson")
        grid.to_file(geojson_temp_path, driver='GeoJSON')

        if _is_s3(output_dir):
            geojson_output_path = f"{output_dir}/plots/{safe_filename}.geojson"
        else:
            geojson_output_path = os.path.join(output_dir, 'plots', f"{safe_filename}.geojson")
        _write_output(geojson_temp_path, geojson_output_path)


        # generate figure
        title = f"{product}\nmean missing ratio of all main bands\n{t_start} to {t_end}"
        log.info(f"Plotting mean missing ratio: {title}")
        fig = _plot_missing_grid(mean_df, vmax=vmax, title=title)

        safe_filename = f"{product}_mean_missing_{t_start}_to_{t_end}_vmax{vmax}".replace(":", "-").replace(" ", "_")
        temp_filepath = os.path.join(temp_dir, f"{safe_filename}.png")
        
        # save figure
        fig.savefig(temp_filepath) # in temporary directory
        plt.close(fig)
        # move file to final directory
        if _is_s3(output_dir):
            output_file_path = f"{output_dir}/plots/{safe_filename}.png"
        else:
            output_file_path = os.path.join(output_dir, 'plots', f"{safe_filename}.png")
        _write_output(temp_filepath,output_file_path)

        # plot if special band (e.g. quality band) has any missing values
        if not exclude_rows.empty and not (exclude_rows[missing_ratio_col] == 0).all():
            title = f"{product}\nindividually analysed band: {exclude_band}\n{t_start} to {t_end}"
            log.info(f"plotting quality band with missing data: {title}")
            fig = _plot_missing_grid(exclude_rows, vmax=vmax, title=title)
            safe_filename = f"{product}_{exclude_band}_{t_start}_to_{t_end}_vmax{vmax}".replace(":", "-").replace(" ", "_")
            temp_filepath = os.path.join(temp_dir, f"{safe_filename}.png")
            fig.savefig(temp_filepath)  # in temporary directory
            plt.close(fig)
            # move file to final directory
            if _is_s3(output_dir):
                output_file_path = f"{output_dir}/plots/{safe_filename}.png"
            else:
                output_file_path = os.path.join(output_dir, 'plots', f"{safe_filename}.png")
            _write_output(temp_filepath,output_file_path)



