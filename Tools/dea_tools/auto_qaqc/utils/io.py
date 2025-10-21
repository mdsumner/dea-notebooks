"""
Utility functions for handling input/output operations.
"""

import os
import shutil
import subprocess
import logging
import matplotlib.pyplot as plt
from urllib.parse import urlparse


logging.basicConfig(
    level=logging.INFO,  
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
log = logging.getLogger(__name__)

def _is_s3(path):
    """
    Checks if a given path is an S3 URI.
    """
    uu = urlparse(path)
    return uu.scheme == "s3"



def _qaqc_summary_prod_output_paths(product,folder_descriptor,output_dir,time_start=None,time_end=None,xy_combo=None):
    """
    Used in no-data count pipeline.
    Constructs output folder path and CSV file path based on product, time range, and defined output main directory.
    """
    output_dir = output_dir.rstrip("/")
    if _is_s3(output_dir):
        output_dir = f"{output_dir}/{product}_{folder_descriptor}"
        if all([time_start, time_end]):
            output_file_name = (
                f"{product}_{time_start}_{time_end}_{xy_combo}.csv".replace(":", "-") if xy_combo
                else f"{product}_{time_start}_{time_end}.csv".replace(":", "-")
            )
            output_file_path = f"{output_dir}/{output_file_name}"
        else:
            output_file_path = f"{output_dir}/{product}.csv"
    else:
        output_dir = os.path.join(output_dir, f"{product}_{folder_descriptor}")
        if all([time_start, time_end]):
            output_file_path = (
                os.path.join(output_dir, f"{product}_{time_start}_{time_end}_{xy_combo}.csv".replace(":", "-")) if xy_combo
                else os.path.join(output_dir, f"{product}_{time_start}_{time_end}.csv".replace(":", "-"))
            )
        else:
            output_file_path = os.path.join(output_dir, f"{product}.csv")

    return output_dir, output_file_path



def _diff_scenes_output_paths(output_dir,file_name,plots=False):
    """
    Used in scenes difference pipeline.
    Constructs output path either in local file system of S3
    """
    output_dir = output_dir.rstrip("/")
    if _is_s3(output_dir):
        if plots:
            output_file_path = f"{output_dir}/scenes_differences_qaqc/plots/{file_name}"
        else:
            output_file_path = f"{output_dir}/scenes_differences_qaqc/{file_name}"
    else:
        if plots:
            output_file_path = os.path.join(output_dir,"scenes_differences_qaqc","plots",file_name)
        else:
            output_file_path = os.path.join(output_dir,"scenes_differences_qaqc",file_name)
    return output_file_path



def _write_output(temp_output_path,final_output_path):
    """
    Copies a temporary output file to its final destination, handling both local and S3 paths.
    """
    log.info(f"Writing output at {final_output_path}...")
    if _is_s3(final_output_path): # copy output to S3
        subprocess.run(
            [
                "aws",
                "s3",
                "cp",
                "--only-show-errors",
                "--acl",
                "bucket-owner-full-control",
                str(temp_output_path),
                str(final_output_path),
            ],
            check=True,
        )
    else: # copy locally to output folder
        output_dir = os.path.dirname(final_output_path)
        os.makedirs(output_dir, exist_ok=True) # create output folder (which was added to pre-defined output dir)
        shutil.copy(temp_output_path, final_output_path)

    log.info(f"... Done!")




def _save_plot(fig, filename, output_dir, temp_dir):
    """Save figure to temp and move to correct final path (S3 or local)."""
    temp_path = os.path.join(temp_dir, filename)
    fig.savefig(temp_path)
    plt.close(fig)

    # Handle S3 vs local explicitly
    if _is_s3(output_dir):
        final_path = f"{output_dir}/plots/{filename}"
    else:
        final_path = os.path.join(output_dir, 'plots', filename)

    _write_output(temp_path, final_path)


