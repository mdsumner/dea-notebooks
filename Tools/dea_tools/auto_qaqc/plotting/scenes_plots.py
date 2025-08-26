"""
Plotting utilities for visualising differences between number of scenes of two Landsat products
"""

import os
import matplotlib.pyplot as plt
#import seaborn as sns
import pandas as pd
import numpy as np

from utils.io import _write_output, _diff_scenes_output_paths

def _plot_and_save_missing_scenes_and_fmask(
    diff_df, 
    cloud_df, 
    ref_scenes_name, 
    compare_scenes_name, 
    scenes_included,
    temp_dir,
    output_dir,
    start_date,
    end_date,
    rowpath_exclude = None,
    vmax = 20
):
    """
    Generates a heatmap showing missing scene counts with annotated 
    mean cloud+shadow percentages. Optionally masks excluded tiles (e.g., ocean) 
    Saves the plot as a PNG.
    Examples of `scenes_included`: "ALL SCENES","LAND ONLY","INLAND AND COAST","COAST ONLY"
    """
    # ensure path and row are integers in both df
    diff_df.columns = diff_df.columns.astype(int)
    diff_df.index = diff_df.index.astype(int)
    cloud_df['path'] = cloud_df['path'].astype(int)
    cloud_df['row'] = cloud_df['row'].astype(int)

    # create mask
    mask = pd.DataFrame(
        False, # start by filling with all False values
        index=diff_df.index, # use same structure of diff_df
        columns=diff_df.columns
    )
    if rowpath_exclude:
        for (row, path) in rowpath_exclude:
            if row in mask.index and path in mask.columns:
                mask.at[row, path] = True

    # apply mask 
    diff_df_masked = diff_df.mask(mask)

    # create empty matrix to be filled with text for the figure
    annot_matrix = pd.DataFrame(
        data=np.full(diff_df.shape, '', dtype=object),
        index=diff_df.index,
        columns=diff_df.columns
    )

    # fill annotation matrix with avg cloud+shadow % values
    for _, row in cloud_df.iterrows():
        path = row['path']
        r = row['row']
        val = row['avg_cloud_plus_shadow_fmask']
        annot_matrix.at[r, path] = f"{val:.1f}"

    # apply mask
    annot_matrix_masked = annot_matrix.mask(mask)

    # heatmap using matplotlib
    fig, ax = plt.subplots(figsize=(14, 10))

    data_array = diff_df_masked.values
    img = ax.imshow(data_array, cmap='YlOrRd', vmin=0, vmax=vmax)

    # add colorbar
    cbar = plt.colorbar(img, ax=ax)
    cbar.set_label('Missing Scenes Count')

    # set ticks and labels
    ax.set_xticks(np.arange(len(diff_df.columns)))
    ax.set_yticks(np.arange(len(diff_df.index)))
    ax.set_xticklabels(diff_df.columns)
    ax.set_yticklabels(diff_df.index)
    ax.set_xlabel('Path')
    ax.set_ylabel('Row')
    plt.setp(ax.get_xticklabels(), rotation=90)

    # add grid lines between cells
    ax.set_xticks(np.arange(-0.5, len(diff_df.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(diff_df.index), 1), minor=True)
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
    ax.tick_params(which='minor', bottom=False, left=False)

    # add annotations
    for i in range(len(diff_df.index)):
        for j in range(len(diff_df.columns)):
            if not pd.isna(data_array[i, j]):
                text_val = annot_matrix_masked.iat[i, j]
                if text_val != '':
                    ax.text(
                        j, i, text_val,
                        ha='center', va='center',
                        fontsize=8, color='black'
                    )

    ax.set_title(f'Missing {ref_scenes_name} Scenes compared to {compare_scenes_name}\n(Color = Count, Text = Avg Cloud+Shadow %)\n{scenes_included}\n{start_date} to {end_date}', fontsize=14)
    plt.tight_layout()

    # define output file name
    out_file_name = f"missing_{ref_scenes_name}_from_{compare_scenes_name}_{scenes_included.replace(' ','_'.lower())}_{start_date}_to_{end_date}.png"
    # save to temporary directory
    temp_file_path = os.path.join(temp_dir,out_file_name)
    plt.savefig(temp_file_path)
    # copy it into final local destination or S3
    final_output_path = _diff_scenes_output_paths(output_dir,out_file_name, plots=True) 
    _write_output(temp_file_path, final_output_path)


def _plot_and_save_missing_scenes_and_fmask_OLD(
    diff_df, 
    cloud_df, 
    ref_scenes_name, 
    compare_scenes_name, 
    scenes_included,
    temp_dir,
    output_dir,
    rowpath_exclude = None,
    vmax = 20
):
    """
    Generates a heatmap showing missing scene counts with annotated 
    mean cloud+shadow percentages. Optionally masks excluded tiles (e.g., ocean) 
    Saves the plot as a PNG.
    Examples of `scenes_included`: "ALL SCENES","LAND ONLY","INLAND AND COAST","COAST ONLY"
    """
    # ensure path and row are integers in both df
    diff_df.columns = diff_df.columns.astype(int)
    diff_df.index = diff_df.index.astype(int)
    cloud_df['path'] = cloud_df['path'].astype(int)
    cloud_df['row'] = cloud_df['row'].astype(int)

    # create mask
    mask = pd.DataFrame(
        False, # start by filling with all False values
        index=diff_df.index, # use same structure of diff_df
        columns=diff_df.columns
    )
    if rowpath_exclude:
        for (row, path) in rowpath_exclude:
            if row in mask.index and path in mask.columns:
                mask.at[row, path] = True

    # apply mask 
    diff_df_masked = diff_df.mask(mask)

    # create empty matrix to be filled with text for the figure
    annot_matrix = pd.DataFrame(
        data=np.full(diff_df.shape, '', dtype=object),
        index=diff_df.index,
        columns=diff_df.columns
    )

    # fill annotation matrix with avg cloud+shadow % values
    for _, row in cloud_df.iterrows():
        path = row['path']
        r = row['row']
        val = row['avg_cloud_plus_shadow_fmask']
        annot_matrix.at[r, path] = f"{val:.1f}"

    # apply mask
    annot_matrix_masked = annot_matrix.mask(mask)

    # heatmap
    plt.figure(figsize=(14, 10))
    sns.set(style="whitegrid")

    ax = sns.heatmap(
        diff_df_masked, # this will define the colour hue based on the number of reference scenes missing from product to compare
        annot=annot_matrix_masked, # info on mean cloud+shadow cover per path/row of reference scenes missing from product to compare
        fmt='',
        cmap='YlOrRd',
        linewidths=0.5,
        linecolor='gray',
        square=True,
        cbar_kws={'label': 'Missing Scenes Count'},
        annot_kws={'size': 8, 'color': 'black'},
        vmin=0,      
        vmax=vmax     
    )

    ax.set_title(f'Missing {ref_scenes_name} Scenes compared to {compare_scenes_name}\n(Color = Count, Text = Avg Cloud+Shadow %)\n{scenes_included}', fontsize=14)
    ax.set_xlabel('Path')
    ax.set_ylabel('Row')
    plt.tight_layout()
    
    # define output file name
    out_file_name = f"missing_{ref_scenes_name}_from_{compare_scenes_name}_{scenes_included.replace(' ','_'.lower())}.png"
    # save to temporary directory
    temp_file_path = os.path.join(temp_dir,out_file_name)
    plt.savefig(temp_file_path)
    # copy it into final local destination or S3
    final_output_path = _diff_scenes_output_paths(output_dir,out_file_name, plots=True) 
    _write_output(temp_file_path, final_output_path)
