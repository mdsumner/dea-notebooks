"""
Module: utils_io.py

Utility functions for handling input/output operations.
"""

import os
import shutil
import subprocess
from urllib.parse import urlparse


def _is_s3(path):
    """
    Checks if a given path is an S3 URI.
    """
    uu = urlparse(path)
    return uu.scheme == "s3"


def _output_folder_and_csv_path(product,folder_descriptor,output_dir,time_start=None,time_end=None):
    """
    Constructs output folder path and CSV file path based on product, time range, and defined output main directory.
    """
    output_dir = output_dir.rstrip("/")
    if _is_s3(output_dir):
        output_dir = f"{output_dir}/{product}_{folder_descriptor}"
        if all([time_start, time_end]):
            output_file_path = f"{output_dir}/{product}_{time_start}_{time_end}.csv".replace(":", "-")
        else:
            output_file_path = f"{output_dir}/{product}.csv"
    else:
        output_dir = os.path.join(output_dir, f"{product}_{folder_descriptor}")
        if all([time_start, time_end]):
            output_file_path = os.path.join(output_dir, f"{product}_{time_start}_{time_end}.csv".replace(":", "-"))
        else:
            output_file_path = os.path.join(output_dir, f"{product}.csv")

    return output_dir, output_file_path



def _write_output(temp_output_path,final_output_path):
    """
    Copies a temporary output file to its final destination, handling both local and S3 paths.
    """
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

