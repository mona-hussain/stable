#!/usr/bin/env python3
#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

"""
Standalone script to export raw force measurements to Excel files.

This script extracts raw force measurements from the database and saves them as Excel files
with one file per patient (naming convention: BT00XX.xlsx). Each measurement is stored
as a separate sheet within the patient's file (sheet naming: XXX_VY_Z, e.g., Rom_EO_V0_0).

The export process runs in parallel using multiple CPU cores for improved performance.

Usage:
    python export_raw_force_to_excel.py <config_file> [--output-dir DIR] [--n-jobs N]

Example:
    python export_raw_force_to_excel.py config/Healthy.yaml
    python export_raw_force_to_excel.py config/Healthy.yaml --n-jobs 4
"""

import argparse
import os
import sys
import logging
from core.utils.io_utils import load_config
from core.utils.database_utils import export_raw_force_measurements_to_excel

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)


def main(argv):
    """
    Main function to export raw force measurements to Excel.

    Args:
        argv: Command-line arguments.
    """
    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Export raw force measurements to Excel files."
    )
    parser.add_argument(
        "config_file",
        help="Path to the configuration file (e.g., config/Healthy.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional: Override output directory from config file",
        default=None,
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        help="Optional: Number of parallel workers (default: all available CPUs)",
        default=None,
    )
    args = parser.parse_args(argv)

    # Load configuration
    logger.info(f"Loading config file '{args.config_file}'.")
    config = load_config(args.config_file)

    # Extract paths from config
    input_directory = config.get("input_directory", "data/raw/BrainTrain")
    output_directory = config.get("output_directory", "output")
    patient_list = config.get("patients", ["all"])
    experiment_list = config.get("experiments", ["all"])

    # Validate input directory
    if not os.path.exists(input_directory):
        logger.error(f"Input directory '{input_directory}' does not exist.")
        return 1

    # Set up paths
    input_data_directory = os.path.join(input_directory, "RawData")
    patient_metadata_file = os.path.join(input_directory, "patient_data.csv")

    # Check if patient metadata exists
    if not os.path.exists(patient_metadata_file):
        logger.error(
            f"Patient metadata file not found: {patient_metadata_file}\n"
            "Please run the main pipeline first with 'rebuild_database: True' to generate it."
        )
        return 1

    # Determine output directory
    if args.output_dir:
        excel_output_directory = args.output_dir
    else:
        excel_output_directory = os.path.join(output_directory, "raw_force_excel")

    # Create output directory
    os.makedirs(excel_output_directory, exist_ok=True)

    # Export raw force measurements
    logger.info("Starting export of raw force measurements to Excel...")
    logger.info(f"Input directory: {input_data_directory}")
    logger.info(f"Output directory: {excel_output_directory}")
    logger.info(f"Patients: {patient_list}")
    logger.info(f"Experiments: {experiment_list}")

    try:
        export_raw_force_measurements_to_excel(
            input_directory=input_data_directory,
            patient_metadata_file=patient_metadata_file,
            output_directory=excel_output_directory,
            patient_list=patient_list if patient_list != ["all"] else None,
            experiment_list=experiment_list if experiment_list != ["all"] else None,
            n_jobs=args.n_jobs,
        )
        logger.info("Export completed successfully!")
        return 0
    except Exception as e:
        logger.error(f"Error during export: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
