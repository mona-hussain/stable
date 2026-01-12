#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import logging
import numpy as np
import os
import pandas as pd
from rich.console import Console
import sys
from tqdm import tqdm
from typing import Any, Dict, List, Tuple

from core.utils.plot_utils import *
from core.utils.io_utils import *
from core.utils.patient_fall_detector import *
from core.utils.post_processing import run_post_processing
from core.utils.database_utils import (
    generate_patient_database,
    move_files_and_cleanup,
    export_raw_force_measurements_to_excel,
)
from core.utils.mechanographe_utils import (
    read_leonardo_file,
    compute_CoP,
    calibrate_sensor_positions,
)
from core.analysis_pipelines.geometric_analysis_pipeline import (
    GeometricAnalysisPipeline,
)
from core.analysis_pipelines.spectral_analysis_pipeline import (
    SpectralAnalysisPipeline,
)
from core.analysis_pipelines.nonlinear_analysis_pipeline import (
    NonlinearAnalysisPipeline,
)

# Set up global logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


class StableDataProcessor:
    """
    StableDataProcessor is the main class responsible for processing biomechanical data.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the StableDataProcessor.

        Args:
            config (Dict[str, Any]): Configuration dictionary containing paths and parameters.
        """

        output_directory = config.get("output_directory", "output")
        signal_offset = config.get("signal_offset", 10)
        self.patient_list = config.get("patients", ["all"])
        self.experiment_list = config.get("experiments", ["all"])
        self.excel_file_writer = ExcelFileWriter(output_directory)
        self.npz_file_writer = NPZFileWriter(output_directory)
        self.patient_file_writer = CsvPatientWriter(output_directory)
        self.start_idx = signal_offset
        self.end_idx = -signal_offset if signal_offset != 0 else None
        self.logger = logging.getLogger(__name__)
        self.sample_rate = config.get("sample_rate", 500)  # in [Hz]
        self.cutoff_frequency = config.get("cutoff_frequency", 10.0)  # in [Hz]

        # Instantiate analysis modules
        self.geometric_analysis = GeometricAnalysisPipeline(config)
        self.spectral_analysis = SpectralAnalysisPipeline(config)
        self.nonlinear_analysis = NonlinearAnalysisPipeline(config)

        # Show off
        print_info()

    @staticmethod
    def _preprocess_dataframe(
        decoded_data,
        patient_data,
        sample_rate,
        start_idx,
        end_idx,
        identified_parameters,
        cutoff_frequency=10.0,
    ) -> Tuple[Dict[str, Any], bool]:
        """
        Process a data frame containing biomechanical data.

        Args:
            decoded_data (np.ndarray): Decoded data from the force plate.
            patient_data (dict): Patient metadata.
            sample_rate (int): Sampling rate of the data.
            start_idx (int): Start index of the data.
            end_idx (int): End index of the data.
            identified_parameters (dict): Identified parameters for calibration.
            cutoff_frequency (float): Cutoff frequency for filtering in Hz (default 10.0).
        """
        data = {}

        # Time in [s] and sampling frequency in [Hz]
        data["t"] = (np.arange(decoded_data.shape[0]) / sample_rate)[
            start_idx:end_idx
        ]  # Generate time axis based on sample rate  # in [s]
        data["fs"] = sample_rate  # in [Hz]
        dt = 1 / sample_rate  # in [s]

        # Measured force in [kN]
        data["F_tot"] = (
            decoded_data[start_idx:end_idx, 0]
            + decoded_data[start_idx:end_idx, 1]
            + decoded_data[start_idx:end_idx, 2]
            + decoded_data[start_idx:end_idx, 3]
        )
        data["F_left"] = (
            decoded_data[start_idx:end_idx, 0] + decoded_data[start_idx:end_idx, 3]
        )
        data["F_right"] = (
            decoded_data[start_idx:end_idx, 1] + decoded_data[start_idx:end_idx, 2]
        )

        # Compute the Center of Pressure (CoP) in [m] with calibrated
        CoP = compute_CoP(
            decoded_data[:, 0:4], identified_parameters, sample_rate, cutoff_frequency
        )

        # Total Center of Pressure (CoP) in [m]
        data["CoP_X"] = CoP[start_idx:end_idx, 0]
        data["CoP_Y"] = CoP[start_idx:end_idx, 1]

        # CoP heading in [rad] following Rhea et al. 2014
        # Use gradients to preserve array lengths (avoid N-1 issues with np.diff)
        # A new measure of the CoP trajectory in postural sway: Dynamics of heading change
        dX_dt = np.gradient(data["CoP_X"], dt)
        dY_dt = np.gradient(data["CoP_Y"], dt)
        heading = np.arctan2(dY_dt, dX_dt)
        data["CoP_heading"] = heading
        data["CoP_heading_change"] = np.gradient(heading, dt)

        # Compute the CoP values, in [m], centered around the mean of each signal
        data["CoP_X_centered"] = data["CoP_X"] - np.mean(data["CoP_X"])
        data["CoP_Y_centered"] = data["CoP_Y"] - np.mean(data["CoP_Y"])

        # Compute the CoP velocity in [m/s]
        data["CoP_vel"] = np.gradient(
            np.linalg.norm(CoP[start_idx:end_idx, :], axis=1), dt
        )
        data["CoP_vel_X"] = np.gradient(data["CoP_X"], dt)
        data["CoP_vel_Y"] = np.gradient(data["CoP_Y"], dt)

        # Filter out invalid data points
        valid = np.all(abs(data["CoP_vel"]) < 50.0) and len(data["t"]) > 4000

        # Kinetic Energy E = 0.5 * m*v^2 in [kJ]
        data["E_kin"] = 0.5 * patient_data["Mass_kg"] * data["CoP_vel"] ** 2

        # Power P = F*v in [kW]
        data["P_tot"] = data["F_tot"] * data["CoP_vel"]

        return data, valid 

    def process_data(self, config: Dict[str, Any]) -> None:
        """
        Process all data files in the input directory.

        Args:
            config (Dict[str, Any]): Configuration dictionary containing paths and parameters.
        """
        self.logger.info("Starting data processing.")
        input_directory = config.get("input_directory", "data/raw/BrainTrain")
        output_directory = config.get("output_directory", "output")
        preprocessed_directory = config.get(
            "preprocessed_directory", "data/preprocessed/BrainTrain"
        )
        run_geom_analysis = config["geometric_analysis"].get("activated", False)
        run_spectral_analysis = config["spectral_analysis"].get("activated", False)
        run_nonlinear_analysis = config["nonlinear_analysis"].get("activated", False)
        generate_plots = config.get("generate_plots", False)
        generate_video = config.get("generate_video", False)
        rebuild_database = config.get("rebuild_database", False)
        export_raw_excel = config.get("export_raw_force_to_excel", False)

        # Tidy up the input directory
        input_data_directory = os.path.join(input_directory, "RawData")
        move_files_and_cleanup(input_data_directory)

        # Build patient database
        database_file = os.path.join(input_directory, "NovStratDB100.mdb")
        patient_metadata_file = os.path.join(input_directory, "patient_data.csv")
        if rebuild_database or not os.path.exists(patient_metadata_file):
            generate_patient_database(
                database_file=database_file,
                patient_metadata_file=patient_metadata_file,
            )

        # Export raw force measurements to Excel if requested
        if export_raw_excel:
            self.logger.info("Exporting raw force measurements to Excel files.")
            excel_output_directory = os.path.join(output_directory, "raw_force_excel")
            export_raw_force_measurements_to_excel(
                input_directory=input_data_directory,
                patient_metadata_file=patient_metadata_file,
                output_directory=excel_output_directory,
                patient_list=self.patient_list,
                experiment_list=self.experiment_list,
            )

        # Preprocess raw data files and build the compressed HDF5 database
        compressed_data_file = os.path.join(
            preprocessed_directory, "force_plate_data.h5"
        )
        if rebuild_database or not os.path.exists(compressed_data_file):
            self._preprocess_force_plate_data(
                input_directory=input_data_directory,
                patient_metadata_file=patient_metadata_file,
                compressed_data_file=compressed_data_file,
            )

        # Process data files
        self._process_force_plate_data(
            patient_metadata_file=patient_metadata_file,
            compressed_data_file=compressed_data_file,
            output_directory=output_directory,
            run_geom_analysis=run_geom_analysis,
            run_spectral_analysis=run_spectral_analysis,
            run_nonlinear_analysis=run_nonlinear_analysis,
            generate_plots=generate_plots,
            generate_video=generate_video,
        )

    @staticmethod
    def _preprocess_file(
        input_file,
        patient_data,
        sample_rate,
        start_idx,
        end_idx,
        patient_id,  # Pass these to track in the future
        exp,
        visit,
        version,
        identified_parameters,
        cutoff_frequency=10.0,
    ):
        """
        Preprocess a single data file and return the processed data.

        Args:
            input_file (str): Path to the input file.
            patient_data (dict): Patient metadata.
            sample_rate (int): Sampling rate of the data.
            start_idx (int): Start index of the data.
            end_idx (int): End index of the data.
            patient_id (str): Patient identifier.
            exp (str): Experiment type.
            visit (int): Visit number.
            version (str): Version identifier.
            identified_parameters (dict): Identified parameters for calibration.
            cutoff_frequency (float): Cutoff frequency for filtering in Hz (default 10.0).

        Returns:
            pd.DataFrame: Processed data frame.
            str: Patient identifier.
            str: Experiment type.
            int: Visit number.
            str: Version identifier
        """
        # Load force plate data
        try:
            _, force_plate_data_frame = read_leonardo_file(input_file, num_channels=5)
            force_plate_data, valid = StableDataProcessor._preprocess_dataframe(
                force_plate_data_frame,
                patient_data,
                sample_rate,
                start_idx,
                end_idx,
                identified_parameters,
                cutoff_frequency,
            )
            if valid:
                frame = pd.DataFrame(force_plate_data)
            else:
                print(f"INVALID: {patient_id}_{exp}_V{visit}_{version}")
                frame = None
        except Exception as e:
            print(f"Error reading file {input_file}: {e}")
            frame = None

        return frame, patient_id, exp, visit, version

    def _preprocess_force_plate_data(
        self,
        input_directory: str,
        patient_metadata_file: str,
        compressed_data_file: str,
        max_workers: int = os.cpu_count(),
    ) -> None:
        """
        Preprocess biomechanical dataset and store the result in a compressed HDF5 format.

        Args:
            input_directory (str): Path to the input folder.
            patient_metadata_file (str): Path to the file containing the netadata.
            compressed_data_file (str): Path to the output HDF5 file.
            max_workers (int): Number of parallel workers.
        """
        # Read patient data from CSV
        exp_data_frame = read_csv_data(patient_metadata_file)

        # Use reference data to calibrate the position of force sensors
        identified_parameters = calibrate_sensor_positions(
            plot_result=False,
            sample_rate=self.sample_rate,
            cutoff_freq=self.cutoff_frequency,
        )

        # Prepare the output HDF5 file
        with pd.HDFStore(compressed_data_file, mode="w") as hdf5_store:
            # Create a list to store future objects
            futures = []

            # Use a ProcessPoolExecutor to parallelize data processing
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                for (
                    input_file,
                    patient_id,
                    exp,
                    visit,
                    version,
                    gender,
                    mass,
                    height,
                    bmi,
                    age,
                ) in zip(
                    exp_data_frame["DataFileName"],
                    exp_data_frame["apkPatientID"],
                    exp_data_frame["ExperimentType"],
                    exp_data_frame["Version"],
                    exp_data_frame["Repetition"],
                    exp_data_frame["Gender"],
                    exp_data_frame["BodyMass"],
                    exp_data_frame["PatHeight"],
                    exp_data_frame["BMI"],
                    exp_data_frame["AgeExact"],
                ):
                    # Prepare patient data
                    patient_data = {
                        "Age": age,
                        "Gender": gender,
                        "Mass_kg": mass,
                        "Size_m": height,
                        "BMI": bmi,
                    }

                    # Submit the file processing to the executor
                    input_path = os.path.join(input_directory, input_file)
                    futures.append(
                        executor.submit(
                            StableDataProcessor._preprocess_file,
                            input_path,
                            patient_data,
                            self.sample_rate,
                            self.start_idx,
                            self.end_idx,
                            patient_id,  # Pass these to track in the future
                            exp,
                            visit,
                            version,
                            identified_parameters,
                            self.cutoff_frequency,
                        )
                    )

                # Collect the processed data and write to HDF5 sequentially
                for future in tqdm(
                    as_completed(futures), total=len(futures), desc="Writing to HDF5"
                ):
                    result, patient_id, exp, visit, version = future.result()
                    if result is not None:
                        # Generate a unique dataset key for each processed result
                        dataset_key = f"{patient_id}_{exp}_V{visit}_{version}"
                        hdf5_store.put(
                            dataset_key,
                            result,
                            format="table",
                            data_columns=True,
                            complevel=9,
                        )

    def _process_force_plate_data(
        self,
        patient_metadata_file: str,
        compressed_data_file: str,
        output_directory: str,
        run_geom_analysis: bool = False,
        run_spectral_analysis: bool = False,
        run_nonlinear_analysis: bool = False,
        generate_plots: bool = False,
        generate_video: bool = False,
    ) -> None:
        """
        Process biomechanical data from a CSV file, compute metrics, and generate plots.

        Args:
            patient_metadata_file (str): Path to the patient metadata file.
            compressed_data_file (str): Path to the compressed HDF5 file.
            output_directory (str): Path to the output folder.
            run_geom_analysis (bool): If True, runs the geometric analysis.
            run_spectral_analysis (bool): If True, runs the spectral analysis.
            run_nonlinear_analysis (bool): If True, runs the nonlinear analysis.
            generate_plots (bool): If True, generates plots.
            generate_video (bool): If True, generates videos (not implemented).
        """
        # For all data files in the patient database
        exp_data_frame = read_csv_data(patient_metadata_file)
        with pd.HDFStore(compressed_data_file, mode="r") as hdf5_store:
            # Define the experiments that may require data truncation
            experiments_with_hold = [
                "1L_EO",
                "1L_EO_BP",
                "1L_EC",
                "1L_EC_BP",
                "Tan_EO",
                "Tan_EC",
            ]

            for (
                input_file,
                patient_id,
                exp,
                visit,
                version,
                gender,
                mass,
                height,
                bmi,
                age,
            ) in tqdm(
                zip(
                    exp_data_frame["DataFileName"],
                    exp_data_frame["apkPatientID"],
                    exp_data_frame["ExperimentType"],
                    exp_data_frame["Version"],
                    exp_data_frame["Repetition"],
                    exp_data_frame["Gender"],
                    exp_data_frame["BodyMass"],
                    exp_data_frame["PatHeight"],
                    exp_data_frame["BMI"],
                    exp_data_frame["AgeExact"],
                ),
                total=len(exp_data_frame["AgeExact"]),
                desc="Processing data files",
            ):
                if (
                    self.patient_list == ["all"] or patient_id in self.patient_list
                ) and (self.experiment_list == ["all"] or exp in self.experiment_list):
                    # Load patient data
                    file_name = os.path.basename(input_file).split(".")[0]

                    patient_data = {
                        "Age": age,
                        "Gender": gender,
                        "Mass_kg": mass,
                        "Size_m": height,
                        "BMI": bmi,
                    }

                    dataset_key = f"/{patient_id}_{exp}_V{visit}_{version}"
                    try:
                        force_plate_data = hdf5_store[dataset_key]
                    except Exception as e:
                        self.logger.warning(
                            f"Dataset {dataset_key} not found. Skipping."
                        )
                        continue

                    # Set up directories
                    experiment_directory = os.path.join(
                        output_directory,
                        patient_id,
                        exp,
                        "V_" + str(visit),
                        str(version),
                    )
                    print(patient_id, exp, "V_" + str(visit), str(version))

                    # Initialize variables
                    force_plate_data_new = None
                    test_type_suffix_original = ""
                    test_type_suffix_no_hold = "_No_Hold"

                    # Check if the experiment requires resolving holding periods
                    # if exp in experiments_with_hold:
                    #     # Identify and resolve holding periods
                    #     force_plate_data_new = resolve_hold_tight_domain(
                    #         force_plate_data,
                    #         "hold_tight_domain",
                    #         experiment_directory
                    #         + test_type_suffix_no_hold,  # Use experiment_directory for plots
                    #         patient_data["Mass_kg"],
                    #         plot=generate_plots,
                    #     )

                    # Run analyses on the original data
                    self.logger.debug("Running analyses on original data.")
                    self._run_analyses_and_plotting(
                        patient_data=patient_data,
                        force_plate_data=force_plate_data,
                        experiment_directory=experiment_directory,
                        file_name=file_name,
                        patient_id=patient_id,
                        exp=exp,
                        visit=visit,
                        version=version,
                        run_geom_analysis=run_geom_analysis,
                        run_spectral_analysis=run_spectral_analysis,
                        run_nonlinear_analysis=run_nonlinear_analysis,
                        generate_plots=generate_plots,
                        generate_video=generate_video,
                        test_type_suffix=test_type_suffix_original,
                    )
                    # try:
                    #     # Set up directories
                    #     experiment_directory = os.path.join(
                    #         output_directory,
                    #         patient_id,
                    #         exp,
                    #         "V_" + str(visit),
                    #         str(version),
                    #     )
                    #     print(patient_id, exp, "V_" + str(visit), str(version))

                    #     # Initialize variables
                    #     force_plate_data_new = None
                    #     test_type_suffix_original = ""
                    #     test_type_suffix_no_hold = "_No_Hold"

                    #     # Check if the experiment requires resolving holding periods
                    #     # if exp in experiments_with_hold:
                    #     #     # Identify and resolve holding periods
                    #     #     force_plate_data_new = resolve_hold_tight_domain(
                    #     #         force_plate_data,
                    #     #         "hold_tight_domain",
                    #     #         experiment_directory
                    #     #         + test_type_suffix_no_hold,  # Use experiment_directory for plots
                    #     #         patient_data["Mass_kg"],
                    #     #         plot=generate_plots,
                    #     #     )

                    #     # Run analyses on the original data
                    #     self.logger.debug("Running analyses on original data.")
                    #     self._run_analyses_and_plotting(
                    #         patient_data=patient_data,
                    #         force_plate_data=force_plate_data,
                    #         experiment_directory=experiment_directory,
                    #         file_name=file_name,
                    #         patient_id=patient_id,
                    #         exp=exp,
                    #         visit=visit,
                    #         version=version,
                    #         run_geom_analysis=run_geom_analysis,
                    #         run_spectral_analysis=run_spectral_analysis,
                    #         run_nonlinear_analysis=run_nonlinear_analysis,
                    #         generate_plots=generate_plots,
                    #         generate_video=generate_video,
                    #         test_type_suffix=test_type_suffix_original,
                    #     )

                    #     # If truncated data is available, run analyses on it
                    #     if force_plate_data_new is not None:
                    #         self.logger.debug(
                    #             "Running analyses on truncated data (without holding periods)."
                    #         )
                    #         self._run_analyses_and_plotting(
                    #             patient_data=patient_data,
                    #             force_plate_data=force_plate_data_new,
                    #             experiment_directory=experiment_directory
                    #             + test_type_suffix_no_hold,
                    #             file_name=file_name,
                    #             patient_id=patient_id,
                    #             exp=exp,
                    #             visit=visit,
                    #             version=version,
                    #             run_geom_analysis=run_geom_analysis,
                    #             run_spectral_analysis=run_spectral_analysis,
                    #             run_nonlinear_analysis=run_nonlinear_analysis,
                    #             generate_plots=generate_plots,
                    #             generate_video=generate_video,
                    #             test_type_suffix=test_type_suffix_no_hold,
                    #         )

                    # except Exception as e:
                    #     self.logger.warning(
                    #         f"Critical exception met with {dataset_key}: {e}. Skipping..."
                    #     )
                    #     continue

        # Write results
        self.excel_file_writer.write_file()
        self.npz_file_writer.write_file()
        self.logger.info("Data processing completed.")

    def _run_analyses_and_plotting(
        self,
        patient_data,
        force_plate_data,
        experiment_directory,
        file_name,
        patient_id,
        exp,
        visit,
        version,
        run_geom_analysis,
        run_spectral_analysis,
        run_nonlinear_analysis,
        generate_plots,
        generate_video,
        test_type_suffix,
    ) -> None:
        """
        Runs geometric, spectral, and nonlinear analyses on the given data.
        Generates plots and appends results to the Excel file.

        Args:
            patient_data (dict): Patient metadata.
            force_plate_data (dict): Data from the force plate.
            experiment_directory (str): Directory to save outputs.
            file_name (str): Name of the data file.
            patient_id (str): Patient identifier.
            exp (str): Experiment type.
            visit (int): Visit number.
            version (str): Version identifier.
            run_geom_analysis (bool): Whether to run geometric analysis.
            run_spectral_analysis (bool): Whether to run spectral analysis.
            run_nonlinear_analysis (bool): Whether to run nonlinear analysis.
            generate_plots (bool): Whether to generate plots.
            generate_video (bool): Whether to generate videos.
            test_type_suffix (str): Suffix to append to the test type.
        """
        os.makedirs(experiment_directory, exist_ok=True)
        results = {"File_Name": file_name}

        # Run geometric analysis
        if run_geom_analysis:
            self.logger.debug(f"Geometric analysis {test_type_suffix}.")
            geom_results = self.geometric_analysis.run_analysis(
                patient_data,
                force_plate_data,
                generate_plots=generate_plots,
                generate_video=generate_video,
                output_directory=experiment_directory,
            )
            results.update(geom_results)
        else:
            geom_results = None

        # Run spectral analysis
        if run_spectral_analysis:
            self.logger.debug(f"Spectral analysis {test_type_suffix}.")
            spectral_results = self.spectral_analysis.run_analysis(
                patient_data,
                force_plate_data,
                generate_plots=generate_plots,
                generate_video=generate_video,
                output_directory=experiment_directory,
            )
            results.update(spectral_results)
        else:
            spectral_results = None

        # Run nonlinear analysis
        if run_nonlinear_analysis:
            self.logger.debug(f"Nonlinear analysis {test_type_suffix}.")
            nonlinear_results = self.nonlinear_analysis.run_analysis(
                patient_data,
                force_plate_data,
                generate_plots=generate_plots,
                generate_video=generate_video,
                output_directory=experiment_directory,
            )
            results.update(nonlinear_results)
        else:
            nonlinear_results = None

        # Generate plots
        if generate_plots:
            plot_directory = os.path.join(experiment_directory, "measurements")
            os.makedirs(plot_directory, exist_ok=True)
            plot_raw_data(force_plate_data, "raw_data", plot_directory)
            plot_force_histogram(force_plate_data, "force_vel_power", plot_directory)
            plot_velocity_histogram(force_plate_data, "velocity_hist", plot_directory)
            if (
                run_geom_analysis
                and run_spectral_analysis
                and run_nonlinear_analysis
                and geom_results is not None
                and spectral_results is not None
            ):
                plot_mechanograph_output(
                    force_plate_data,
                    geom_results,
                    spectral_results,
                    "mechanograph_output",
                    plot_directory,
                )

        # Generate video if required
        if generate_video:
            # Implement video generation if needed
            pass

        # Append results to Excel
        test_type = f"{exp}{test_type_suffix}_V{visit}_{version}"
        duration = (
            force_plate_data["t"].to_numpy()[-1] - force_plate_data["t"].to_numpy()[0]
        )
        self.excel_file_writer.append_data_field(
            results=results,
            patient_id=patient_id,
            test_type=test_type,
            duration=duration,
        )

        # Append results to npz
        self.npz_file_writer.append_data_field(
            results=results,
            patient_id=patient_id,
            test_type=test_type,
            duration=duration,
        )

    def _build_database_of_patient_data(self, input_directory: str) -> None:
        """
        Build a database of patient morphological data from all files in the input directory.

        Args:
            input_directory (str): Path to the input directory containing data files.
        """
        self.logger.info("Building patient database.")

        # List all .csv files in the input directory recursively
        csv_paths = glob.glob(
            os.path.join(input_directory, "**", "*.csv"), recursive=True
        )

        # Iterate over files to build the patient database
        for input_file in tqdm(csv_paths, desc="Processing patient data files"):
            file_name, patient_id, _, _, _ = self._extract_patient_id(input_file)
            self.logger.debug(
                f"Processing patient data for file {file_name} (Patient ID: {patient_id})."
            )

            try:
                data_frame = read_csv_data(input_file)
            except Exception as e:
                self.logger.error(f"Error reading file {input_file}: {e}")
                continue  # Skip to the next file

            # Extract patient data
            try:
                patient_age = int(
                    data_frame.get("Age_Exact_[years]", pd.Series([np.nan])).iloc[0]
                )
                gender_value = str(
                    data_frame.get("Gender_(0=male,_1=female)", pd.Series([""])).iloc[0]
                )
                patient_gender = (
                    "0" if "0" in gender_value else "1" if "1" in gender_value else None
                )
                patient_mass_kg = float(
                    data_frame.get("Body_Mass_[kg]", pd.Series([np.nan])).iloc[0]
                )
                patient_size_m = float(
                    data_frame.get("Patient_Height_[m]", pd.Series([np.nan])).iloc[0]
                )

                # Compute BMI if possible
                bmi = (
                    self._compute_bmi(patient_mass_kg, patient_size_m)
                    if patient_mass_kg and patient_size_m
                    else None
                )

                # Update the patient data in the data file writer
                self.patient_file_writer.update_data_field(
                    file_name=file_name,
                    patient_age=patient_age,
                    patient_gender=patient_gender,
                    patient_mass_kg=patient_mass_kg,
                    patient_size_m=patient_size_m,
                    bmi=bmi,
                )
                self.logger.debug(f"Patient data updated for Patient ID: {patient_id}.")

            except Exception as e:
                self.logger.error(
                    f"Error processing patient data in file {file_name}: {e}"
                )
                continue  # Skip to the next file

        # Write patient data to CSV
        self.patient_file_writer.write_file()
        self.logger.info("Patient database built successfully.")

    @staticmethod
    def _cm_to_m(x: np.ndarray) -> np.ndarray:
        """
        Convert centimeters to meters.

        Args:
            x (np.ndarray): Input data in centimeters.

        Returns:
            np.ndarray: Data in meters.
        """
        return x / 100.0

    @staticmethod
    def _extract_patient_id(input_file: str) -> Tuple[str, str, str, str, str]:
        """
        Extract the file name and patient ID from the input file string.

        Args:
            input_file (str): Path to the input file.

        Returns:
            str: File name.
            str: Patient ID.
            str: Visit number.
            str: Version number.
        """
        file_name = os.path.basename(input_file).split(".")[0]
        components = file_name.split("_")
        patient_id = components[0]
        exp = components[1]
        visit = components[-2]
        version = components[-1]
        return file_name, patient_id, exp, visit, version

    @staticmethod
    def _compute_bmi(
        weight_kg: float,
        height_m: float,
    ) -> float:
        """
        Compute Body Mass Index (BMI).

        Args:
            weight_kg (float): Weight in kilograms.
            height_m (float): Height in meters.

        Returns:
            float: Calculated BMI.
        """
        bmi = weight_kg / (height_m**2)

        return bmi

    @staticmethod
    def _compute_statistics(data: np.ndarray) -> Dict[str, Any]:
        """
        Compute basic statistics of a data array.

        Args:
            data (np.ndarray): Input data.

        Returns:
            Dict[str, Any]: Dictionary containing mean, median, std, var, range, and histogram.
        """
        stats_dict = {
            "mean": np.mean(data),
            "median": np.median(data),
            "std": np.std(data),
            "var": np.var(data),
            "range": np.ptp(data),
            "histogram": np.histogram(data, bins=100),
        }
        return stats_dict


####################################################################################################
##############################                 Main                #################################
####################################################################################################


def main(argv: List[str]) -> None:
    """
    Main function to process biomechanical data files using the Stable framework.

    Args:
        argv (List[str]): Command-line arguments.
    """
    np.random.seed(1234567)
    logger = logging.getLogger(__name__)
    console = Console()

    # Parse arguments
    parser = argparse.ArgumentParser(description="Process biomechanical data files.")
    parser.add_argument(
        "config_file",
        help="Path to the file that contains the experiment configuration.",
    )
    args = parser.parse_args(argv)

    # Load configuration
    logger.info(f"Loading config file '{ args.config_file}'.")
    config = load_config(args.config_file)

    # Validate directories
    input_dir = config["input_directory"]
    if not os.path.exists(input_dir):
        logger.error(f"Input directory '{input_dir}' does not exist.")
        raise FileNotFoundError(
            f"Input directory '{input_dir}' does not exist."
        )
    os.makedirs(config["preprocessed_directory"], exist_ok=True)
    os.makedirs(config["output_directory"], exist_ok=True)
    save_experiment_params(args, config["output_directory"])

    # Create StableDataProcessor instance
    stable_processor = StableDataProcessor(config)

    # Process all data
    console.rule("[bold]Processing data...")
    stable_processor.process_data(config)

    # Run post-processing
    console.rule("[bold]Post-processing...")
    run_post_processing(config["output_directory"], "results.xlsx")

    console.rule("[bold]Done.")


if __name__ == "__main__":
    main(sys.argv[1:])
