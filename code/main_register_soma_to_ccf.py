#!/usr/bin/env python3
"""
Main script for registering soma coordinates to CCF space.

This script takes a dataset_id as a command-line argument and processes
the soma coordinates through the registration pipeline.
"""

import argparse
import glob
import json
import logging
import os
from datetime import datetime
from typing import Optional
from pathlib import Path

import ants
import numpy as np
import pandas as pd
import s3fs
from botocore import UNSIGNED
from botocore.config import Config
from urllib.parse import urlparse
import boto3
import ast

# Import custom modules
from aind_exaspim_register_cells import ImageVisualizer, RegistrationPipeline


def create_logger(output_log_path: str) -> logging.Logger:
    """
    Creates a logger that generates output logs to a specific path.

    Parameters
    ----------
    output_log_path : str
        Path where the log is going to be stored

    Returns
    -------
    logging.Logger
        Created logger pointing to the file path.
    """
    CURR_DATE_TIME = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    LOGS_FILE = f"{output_log_path}/register_soma_process.log"

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(levelname)s : %(message)s",
        datefmt="%Y-%m-%d %H:%M",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_FILE, "a"),
        ],
        force=True,
    )

    logging.disable(logging.DEBUG)
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    logger.info(f"Execution datetime: {CURR_DATE_TIME}")

    return logger

def load_somas_from_s3(dataset_id: str,  logger: logging.Logger) -> pd.DataFrame:
    """
    Load soma coordinates from S3.
    
    Parameters
    ----------
    dataset_id : str
        Dataset identifier
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing soma coordinates
    """
    bucket_name = 'aind-msma-morphology-data'
    prefix = f"exaspim_soma_detection/{dataset_id}"
    prefix_list = list_s3_prefixes(bucket_name, prefix)

    # Find most recent result
    if prefix_list:
        dirname = find_most_recent_dirname(prefix_list)
        path = f"s3://{bucket_name}/{prefix}/{dirname}/somas-{dataset_id}.csv"
        logger.info(f"Loading somas from {path}")
        
        lpath = f"/results/soma_detection/somas_locations_raw.csv"
        fs = s3fs.S3FileSystem(anon=True)
        fs.download(path, lpath)

        return list(pd.read_csv(path)["xyz"].apply(ast.literal_eval))
    else:
        # return None
        sentence = f"The raw soma locations for {dataset_id} does NOT exist!"
        with open(f"{dataset_id}_failed.txt", "w", encoding="utf-8") as f:
            f.write(sentence + "\n")  # add newline if you want


def list_s3_prefixes(bucket_name, prefix):
    """
    Lists all immediate subdirectories of a given S3 path (prefix).

    Parameters
    -----------
    bucket_name : str
        Name of the S3 bucket to search.
    prefix : str
        S3 prefix to search within.

    Returns:
    --------
    List[str]
        Immediate subdirectories under the specified prefix.
    """
    # Check prefix is valid
    if not prefix.endswith("/"):
        prefix += "/"

    # Call the list_objects_v2 API
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    response = s3.list_objects_v2(
        Bucket=bucket_name, Prefix=prefix, Delimiter="/"
    )
    if "CommonPrefixes" in response:
        return [cp["Prefix"] for cp in response["CommonPrefixes"]]
    else:
        return list()


def find_most_recent_dirname(results_prefix_list):
    dates = list()
    for prefix in results_prefix_list:
        dirname = prefix.split("/")[-2]
        dates.append(dirname.replace("results_", ""))
    return "results_" + sorted(dates)[-1]



def process_dataset(dataset_id: str, output_dir: str, logger: logging.Logger):
    """
    Process a single dataset through the registration pipeline.
    
    Parameters
    ----------
    dataset_id : str
        Dataset identifier
    output_dir: str
        Output folder to save aligned somas
    logger : logging.Logger
        Logger instance
    """
    logger.info(f"Processing dataset: {dataset_id}")
    
    #-------------------------------------#
    exaspim_to_ccf_transform_path = [
        os.path.abspath("/data/reg_exaspim_template_to_ccf_25um_v1.4/0GenericAffine.mat"),
        os.path.abspath("/data/reg_exaspim_template_to_ccf_25um_v1.4/1InverseWarp.nii.gz"),
    ]
    ccf_path = os.path.abspath('/data/allen_mouse_ccf/average_template/average_template_25.nii.gz')
    # exaspim_template_path = os.path.abspath("/data/exaspim_template_7subjects_nomask_10um_round6_template_only/fixed_median.nii.gz")
    exaspim_template_path = os.path.abspath("/data/exaSPIM_template_25um/exaspim_template_7sujects_nomask_25um_round6.nii.gz")
    transform_res = [25.0, 25.0, 25.0]
    ccf_ch_level = 3
    #-------------------------------------#
    
    # Define paths based on dataset_id
    transform_dir = f"/data/ccf_alignment"
    
    # Check if required files exist
    required_files = [
        f"{transform_dir}/registration_metadata/acquisition_{dataset_id}.json",
        f"{transform_dir}/registration_metadata/{dataset_id}_loaded_zarr_img.nii.gz",
        f"{transform_dir}/registration_metadata/{dataset_id}_resampled_zarr_img.nii.gz",
        f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_0GenericAffine.mat",
        f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_1InverseWarp.nii.gz"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        logger.error(f"Missing required files for dataset {dataset_id}:")
        for file_path in missing_files:
            logger.error(f"  - {file_path}")
        return
    

    # Define file paths
    acquisition_file = f"{transform_dir}/registration_metadata/acquisition_{dataset_id}.json"
    brain_path = f"{transform_dir}/registration_metadata/{dataset_id}_loaded_zarr_img.nii.gz"
    resampled_brain_path = f"{transform_dir}/registration_metadata/{dataset_id}_resampled_zarr_img.nii.gz"
    
    # Define transform paths
    brain_to_exaspim_transform_path = [
        os.path.abspath(f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_0GenericAffine.mat"),
        os.path.abspath(f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_1InverseWarp.nii.gz")
    ]
    
    logger.info(f"acquisition_file={acquisition_file}")
    logger.info(f"brain_path={brain_path}")
    logger.info(f"resampled_brain_path={resampled_brain_path}")
    logger.info(f"transform_res={transform_res}")
    logger.info(f"ccf_ch_level={ccf_ch_level}")
    logger.info(f"ccf_path={ccf_path}")
    logger.info(f"exaspim_template_path={exaspim_template_path}")
    logger.info(f"brain_to_exaspim_transform_path={brain_to_exaspim_transform_path}")
    logger.info(f"exaspim_to_ccf_transform_path={exaspim_to_ccf_transform_path}")
    
    try:
        pipeline = RegistrationPipeline(
            dataset_id=dataset_id,
            output_dir=output_dir,
            acquisition_file=acquisition_file,
            brain_path=brain_path,
            resampled_brain_path=resampled_brain_path,
            brain_to_exaspim_transform_path=brain_to_exaspim_transform_path,
            exaspim_to_ccf_transform_path=exaspim_to_ccf_transform_path,
            ccf_path=ccf_path,
            exaspim_template_path=exaspim_template_path,
            transform_res=transform_res,
            level=ccf_ch_level
        )
        ccf, ants_exaspim, brain_img, resampled_img = pipeline.load_images()

        coords = load_somas_from_s3(dataset_id, logger)
        logger.info(f"The number of somas for {dataset_id} is {len(coords)}")

        resampled_cells = pipeline.preprocess_coords(coords, brain_img.numpy(), resampled_img.numpy(), dataset_id)
        idx_pts = pipeline.apply_transforms_to_points(resampled_cells, resampled_img, ants_exaspim, ccf, dataset_id)
        
        logger.info(f"The number of aligned somas for {dataset_id} is {len(idx_pts[0])}")
        
        #----------------------------
        # Save xyz physical coordinates to CSV file
        #----------------------------
        final_coords = []
        for index, node in enumerate(idx_pts[0]):
            c = (node[0] * transform_res[0], node[1] * transform_res[1], node[2] * transform_res[2])
            tp = [c]
            final_coords.append(tp)
        logger.info(f"output_dir: {output_dir}")
        output_csv_path = os.path.join(output_dir, "soma_locations_ccf.csv")
        df_final = pd.DataFrame(final_coords, columns=['xyz'])
        df_final.to_csv(output_csv_path, index=False)
        logger.info(f"Saved {len(final_coords)} soma locations to {output_csv_path}")
        
        #----------------------------
        # Save xyz index coordinates to CSV file
        #----------------------------
        final_coords = []
        for index, node in enumerate(idx_pts[0]):
            c = (node[0], node[1], node[2])
            tp = [c]
            final_coords.append(tp)
        logger.info(f"output_dir: {output_dir}")
        output_csv_path = os.path.join(output_dir, "soma_locations_ccf_index.csv")
        df_final = pd.DataFrame(final_coords, columns=['xyz'])
        df_final.to_csv(output_csv_path, index=False)
        logger.info(f"Saved {len(final_coords)} soma locations to {output_csv_path}")
        
        #----------------------------
        # Merge into a single CSV 
        #-----------------------------
        # Load the two CSV files
        raw_df = pd.read_csv(f"{output_dir}/somas_locations_raw.csv")
        ccf_df = pd.read_csv(f"{output_dir}/soma_locations_ccf.csv")

        # Rename the "xyz" columns
        if "xyz" in raw_df.columns:
            raw_df = raw_df.rename(columns={"xyz": "xyz_raw"})
        if "xyz" in ccf_df.columns:
            ccf_df = ccf_df.rename(columns={"xyz": "xyz_ccf"})

        # Merge into a single CSV (assuming side-by-side merge by row index)
        merged_df = pd.concat([raw_df, ccf_df], axis=1)

        # Save the merged CSV
        output_path =f"{output_dir}/merged_soma_locations.csv"
        merged_df.to_csv(output_path, index=False)
        logger.info(f"Merge soma locations to {output_path}")

        #-----------------------------
        # Write the SWC for sanity check
        #-----------------------------
        swc_path = Path("/results/soma_detection/aligned/soma_locations_ccf.swc")
        csv_path = "/results/soma_detection/soma_locations_ccf.csv"
        df = pd.read_csv(csv_path)
        logger.info(f"Write soma locations to a swc file {swc_path}")

        triples = df["xyz"].apply(lambda s: ast.literal_eval(s) if isinstance(s, str) else s)
        logger.info(f"The number of loaded somas {len(triples)}")

        with open(swc_path, "w") as f:
            f.write("#n,type,x,y,z,radius,parent\n")
            for n, (x, y, z) in enumerate(triples):
                node_type = 2      # TODO find the node type for soma 
                radius = 1.0       # change if you have real soma radii
                # parent = -1 if n == 0 else n - 1
                parent = -1
                f.write(f"{n} {node_type} {x:.4f} {y:.4f} {z:.4f} {radius:.4f} {parent}\n")

    except Exception as e:
        logger.error(f"Error processing dataset {dataset_id}: {e}")
        raise


def main():
    """Main function to process datasets."""
    RESULTS_FOLDER = os.path.abspath("../results")
    DATA_FOLDER = os.path.abspath("../data")
    # Setup output directory
    output_dir = f"{RESULTS_FOLDER}/soma_detection/"
    os.makedirs(output_dir, exist_ok=True)
    logger = create_logger(output_log_path=output_dir)

    reg_path = os.path.abspath(glob.glob(f"{DATA_FOLDER}/ccf_alignment/*_to_exaSPIM_SyN_0GenericAffine.mat")[0])
    dataset_id = str(reg_path.split("/")[-1][:6])
    logger.info(f"Get registration for dataset: {reg_path}")
    logger.info(f"Starting soma registration for dataset: {dataset_id}")

    try:
        # Process the dataset
        process_dataset(dataset_id, output_dir, logger)
        logger.info("Soma registration completed successfully")
        
    except Exception as e:
        logger.error(f"Failed to process dataset {dataset_id}: {e}")
        raise


if __name__ == "__main__":
    main() 