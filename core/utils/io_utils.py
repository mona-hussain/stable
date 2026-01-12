#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

import os
import re
import threading
import logging
import gzip
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rootutils
import subprocess
import csv
import json
import yaml


MAX_SEQUENCE_PREVIEW = 12


def _coerce_scalar(value: Any) -> Any:
    """Convert numpy and pandas scalar values to plain Python types."""

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (np.datetime64, np.timedelta64)):
        return str(value)

    return value


def _format_scalar(value: Any) -> str:
    value = _coerce_scalar(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        return f"{value:.6g}"
    return str(value)


def _format_sequence_for_excel(value: Any, max_elems: int = MAX_SEQUENCE_PREVIEW) -> Any:
    """Represent iterable data in a compact form suitable for Excel exports."""

    arr = np.asarray(value, dtype=object).ravel()
    if arr.size == 0:
        return None

    if arr.size == 1:
        return _coerce_scalar(arr[0])

    if arr.size <= max_elems:
        return "[" + ", ".join(_format_scalar(item) for item in arr) + "]"

    numeric: List[float] = []
    for item in arr:
        coerced = _coerce_scalar(item)
        if isinstance(coerced, (int, float)) and not isinstance(coerced, bool):
            if isinstance(coerced, float) and (math.isnan(coerced) or math.isinf(coerced)):
                continue
            numeric.append(float(coerced))

    if numeric:
        numeric_arr = np.asarray(numeric, dtype=float)
        mean_val = float(np.mean(numeric_arr))
        std_val = float(np.std(numeric_arr))
        min_val = float(np.min(numeric_arr))
        max_val = float(np.max(numeric_arr))
        return (
            f"len={arr.size}; mean={mean_val:.6g}; std={std_val:.6g}; "
            f"min={min_val:.6g}; max={max_val:.6g}"
        )

    return f"len={arr.size}"


def _flatten_results_for_excel(results: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten nested experiment results into a single-level mapping for Excel."""

    flat: Dict[str, Any] = {}

    def visit(key_prefix: str, value: Any) -> None:
        if value is None:
            flat[key_prefix] = None
            return

        if isinstance(value, dict):
            for sub_key, sub_val in value.items():
                new_prefix = f"{key_prefix}.{sub_key}" if key_prefix else str(sub_key)
                visit(new_prefix, sub_val)
            return

        if isinstance(value, (pd.Series, pd.Index)):
            visit(key_prefix, value.to_numpy())
            return

        if isinstance(value, pd.DataFrame):
            for column in value.columns:
                new_prefix = f"{key_prefix}.{column}" if key_prefix else str(column)
                visit(new_prefix, value[column].to_numpy())
            return

        if isinstance(value, np.ndarray):
            flat[key_prefix] = _format_sequence_for_excel(value)
            return

        if isinstance(value, (list, tuple, set)):
            iterable = list(value)
            for idx, item in enumerate(iterable):
                new_prefix = f"{key_prefix}[{idx}]"
                visit(new_prefix, item)
            if not iterable:
                flat[key_prefix] = None
            return

        flat[key_prefix] = _coerce_scalar(value)

    for key, value in results.items():
        visit(str(key), value)

    return flat


def _to_serializable_result(value: Any) -> Any:
    """Convert experiment results to JSON-serialisable structures."""

    if isinstance(value, dict):
        return {str(k): _to_serializable_result(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_to_serializable_result(v) for v in value]

    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": True,
            "dtype": str(value.dtype),
            "shape": value.shape,
            "data": value.tolist(),
        }

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (pd.Series, pd.Index)):
        return _to_serializable_result(value.to_numpy())

    if isinstance(value, pd.DataFrame):
        return {
            "__dataframe__": True,
            "columns": list(value.columns),
            "data": [
                _to_serializable_result(value[column].to_numpy())
                for column in value.columns
            ],
        }

    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return {
            "__datetime__": True,
            "type": value.__class__.__name__,
            "value": value.isoformat(),
        }

    if isinstance(value, bytes):
        return {
            "__bytes__": True,
            "data": value.hex(),
        }

    try:
        json.dumps(value)
        return value
    except (TypeError, OverflowError):
        return str(value)


def _from_serializable_result(value: Any) -> Any:
    """Reconstruct experiment results from JSON-serialised structures."""

    if isinstance(value, dict):
        if "__ndarray__" in value:
            array = np.array(value["data"], dtype=np.dtype(value["dtype"]))
            array = array.reshape(value["shape"])
            return array

        if "__dataframe__" in value:
            columns = value["columns"]
            column_data = [
                _from_serializable_result(col)
                for col in value.get("data", [])
            ]
            data_dict = {col: col_data for col, col_data in zip(columns, column_data)}
            return pd.DataFrame(data_dict)

        if "__datetime__" in value:
            kind = value.get("type")
            iso = value.get("value")
            if kind == "Timestamp":
                return pd.Timestamp(iso)
            if kind == "Timedelta":
                return pd.Timedelta(iso)
            return iso

        if "__bytes__" in value:
            return bytes.fromhex(value["data"])

        return {k: _from_serializable_result(v) for k, v in value.items()}

    if isinstance(value, list):
        return [_from_serializable_result(v) for v in value]

    return value


def load_config(config_file):
    """
    Load YAML configuration from the specified file.

    Args:
    - config_file (str): Path to the configuration file to be loaded.

    Returns:
    - dict: The configuration loaded from the YAML file.
    """

    # Set the root path
    base_directory = rootutils.find_root(__file__, indicator=".project-root")
    rootutils.set_root(path=base_directory, pythonpath=True)
    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

    # Open the YAML configuration file
    with open(os.path.join(base_directory, config_file), "r") as f:
        config = yaml.safe_load(f)

    # Set the base directory and construct paths for input, preprocessed, and output directories
    config["base_directory"] = str(base_directory)
    input_directory = os.path.join(
        config["base_directory"], config.get("input_directory", "data/raw/BrainTrain")
    )
    preprocessed_directory = os.path.join(
        config["base_directory"],
        config.get("preprocessed_directory", "data/preprocessed/BrainTrain"),
    )
    output_directory = os.path.join(
        config["base_directory"], config.get("output_directory", "output")
    )
    config.update(
        {
            "input_directory": input_directory,
            "preprocessed_directory": preprocessed_directory,
            "output_directory": output_directory,
        }
    )

    return config


def save_json(data: Any, output_path: str) -> None:
    """
    Save arbitrary analysis results to a JSON file safely.

    - Converts numpy arrays, pandas objects, and other non-JSON-native types
      via the internal ``_to_serializable_result`` helper.
    - Writes atomically by using a temporary file and rename.

    Args:
        data: Any nested Python structure containing analysis results.
        output_path: Destination file path for the JSON payload.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    payload = _to_serializable_result(data)
    tmp_path = f"{output_path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def save_experiment_params(args, directory) -> None:
    """
    Save experiment parameters including current git commit hash to a JSON file.

    Args:
    - args (Namespace): Command-line arguments or any object with attributes.
    - directory (str): Directory where the parameters JSON file will be saved.
    """
    # Convert args to dictionary and ensure all values are strings
    t = vars(args)
    params = {k: str(v) for k, v in t.items()}

    # Determine the current git directory and initial hash (fallback 'foo')
    git_dir = os.path.dirname(os.path.realpath(__file__))
    git_head_hash = "foo"
    try:
        # Try getting the current git commit hash
        git_head_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).strip()
    except subprocess.CalledProcessError:
        # Handle failure: move to the git directory and retry getting the commit hash
        cwd = os.getcwd()  # Current working directory to return later
        os.chdir(git_dir)
        git_head_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).strip()
        os.chdir(cwd)  # Return to original directory

    # Update parameters with git commit hash
    params["git-commit"] = str(git_head_hash)

    # Replace empty string values with None for clarity in JSON output
    for k, v in list(params.items()):
        if v == "":
            params[k] = None

    # If there's a config file specified, load and merge its contents
    if hasattr(args, "config_file"):
        config = load_config(args.config_file)
        params.update(config)

    # Write the parameters dictionary to a JSON file in the specified directory
    with open(os.path.join(directory, "params.json"), "w") as f:
        json.dump(params, f, indent=4)


class CsvPatientWriter:
    """
    Class to collect and write patient morphological data to a CSV file.
    """

    def __init__(self, dataset_output_directory: str) -> None:
        self.output_file = os.path.join(
            dataset_output_directory, "patient_morpho_data.csv"
        )
        self.data_buffer: Dict[str, Dict[str, Any]] = defaultdict(dict)
        self.lock = threading.Lock()
        self.logger = logging.getLogger(__name__)

    def update_data_field(
        self,
        file_name: str,
        patient_age: Optional[float] = None,
        patient_gender: Optional[str] = None,
        patient_mass_kg: Optional[float] = None,
        patient_size_m: Optional[float] = None,
        bmi: Optional[float] = None,
    ) -> None:
        """
        Update the data buffer with the patient's morphological data.

        Args:
            file_name (str): Name of the file containing patient data.
            patient_age (float, optional): Age of the patient.
            patient_gender (str, optional): Gender of the patient ('0' for male, '1' for female).
            patient_mass_kg (float, optional): Mass of the patient in kg.
            patient_size_m (float, optional): Height of the patient in meters.
            bmi (float, optional): Body Mass Index of the patient.
        """
        # Extract patient ID using regex
        match = re.match(r"([^_]*)_?(.*)", file_name)
        patient_id = match.group(1) if match else "Unknown"

        with self.lock:
            patient_data = self.data_buffer[patient_id]

            if patient_age is not None:
                patient_data["Age"] = patient_age

            if patient_gender is not None:
                gender = "male" if patient_gender == "0" else "female"
                patient_data["Gender"] = gender

            if patient_mass_kg is not None:
                patient_data["Mass_kg"] = patient_mass_kg

            if patient_size_m is not None:
                patient_data["Size_m"] = patient_size_m

            if bmi is not None:
                patient_data["BMI"] = bmi

    def write_file(self) -> None:
        """
        Write the collected patient morphological data to a CSV file.
        """
        with self.lock:
            data_frame = pd.DataFrame.from_dict(self.data_buffer, orient="index")
            data_frame.reset_index(inplace=True)
            data_frame.rename(columns={"index": "Patient_ID"}, inplace=True)
            try:
                data_frame.to_csv(self.output_file, sep=";", decimal=",", index=False)
                logging.info(f"Data successfully written to {self.output_file}")
            except Exception as e:
                logging.error(f"Failed to write data to {self.output_file}: {e}")


class ExcelFileWriter:
    """
    Class to collect and write patient test results to an Excel file.
    """

    def __init__(self, dataset_output_directory: str) -> None:
        """
        Initialize the ExcelFileWriter with the output directory.

        Args:
            dataset_output_directory (str): Directory where the results will be saved.
        """
        self.output_file = os.path.join(dataset_output_directory, "results.xlsx")
        self.data_list: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        self.logger = logging.getLogger(__name__)

    def append_data_field(
        self,
        results: Dict[str, Any],
        patient_id: str,
        test_type: str,
        duration: float,
    ) -> None:
        """
        Append test data for a patient.

        Args:
            results (List[float]): Combined result dictionary of all the experiments.
            patient_id (str): Patient ID.
            test_type (str): Test type.
            duration (float): Duration of the test in seconds.
        """
        row = {
            "Patient_ID": patient_id,
            "Test": test_type,
            "Duration(s)": float(duration) if duration is not None else None,
        }
        flattened = _flatten_results_for_excel(results)
        for reserved in ("Patient_ID", "Test", "Duration(s)"):
            flattened.pop(reserved, None)
        row.update(flattened)

        with self.lock:
            self.data_list.append(row)

    def write_file(self) -> None:
        """
        Write the collected test data to an Excel file.
        """
        with self.lock:
            if not self.data_list:
                logging.warning("No data to write.")
                return

            data_frame = pd.DataFrame(self.data_list)
            # Establish deterministic column ordering
            priority_cols = ["Patient_ID", "Test", "Duration(s)", "File_Name"]
            priority_cols = [col for col in priority_cols if col in data_frame.columns]
            other_cols = [
                col
                for col in data_frame.columns
                if col not in priority_cols
            ]
            ordered_columns = priority_cols + sorted(other_cols)
            ordered_frame = data_frame[ordered_columns]

            try:
                with pd.ExcelWriter(self.output_file) as writer:
                    # Overview sheet with all records
                    ordered_frame.sort_values(["Patient_ID", "Test"]).to_excel(
                        writer, sheet_name="All_Results", index=False
                    )

                    # Dedicated sheets per patient (Excel sheet names limited to 31 chars)
                    for patient_id, patient_data in ordered_frame.groupby("Patient_ID"):
                        sheet_name = f"Patient_{patient_id}"[:31]
                        patient_data.sort_values("Test").to_excel(
                            writer, sheet_name=sheet_name, index=False
                        )
                logging.info(f"Data successfully written to {self.output_file}")
            except Exception as e:
                logging.error(f"Failed to write data to {self.output_file}: {e}")


class NPZFileWriter:
    """
    Collect experiment outputs and persist them in a compressed archive.

    The archive is stored as JSON to preserve the nested structure of the analysis
    outputs. When ``compressed`` is ``True`` (default) the JSON payload is written to
    ``results.json.gz``. Otherwise it is written as plain JSON to ``results.json``.
    """

    def __init__(self, dataset_output_directory: str, compressed: bool = True) -> None:
        extension = "json.gz" if compressed else "json"
        self.output_file = os.path.join(dataset_output_directory, f"results.{extension}")
        self.compressed = compressed
        self._records: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        self.logger = logging.getLogger(__name__)

    def append_data_field(
        self,
        results: Dict[str, Any],
        patient_id: str,
        test_type: str,
        duration: float,
    ) -> None:
        """Buffer a single experiment outcome for later export."""

        meta: Dict[str, Any] = {
            "patient_id": patient_id,
            "test_type": test_type,
            "duration": float(duration) if duration is not None else None,
        }

        file_name = results.get("File_Name")
        if isinstance(file_name, str):
            meta["file_name"] = file_name

        record = {
            "meta": meta,
            "results": _to_serializable_result(results),
        }

        with self.lock:
            self._records.append(record)

    def write_file(self) -> None:
        """Write buffered experiment outcomes to disk."""

        with self.lock:
            if not self._records:
                logging.warning("No data to write.")
                return

            os.makedirs(os.path.dirname(self.output_file), exist_ok=True)

            tmp_path = f"{self.output_file}.tmp"
            opener = gzip.open if self.compressed else open

            try:
                with opener(tmp_path, "wt", encoding="utf-8") as handle:
                    json.dump(self._records, handle, ensure_ascii=False)

                os.replace(tmp_path, self.output_file)
                self.logger.info(
                    "Data successfully written to %s", self.output_file
                )
                self._records.clear()
            except Exception as exc:
                self.logger.error(
                    "Failed to write data to %s: %s", self.output_file, exc
                )
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise


def detect_csv_format(file_path: str, num_lines: int = 10) -> Tuple[str, str]:
    """
    Detects the format of a CSV file by reading a small portion of it.

    Args:
        file_path (str): Path to the CSV file.
        num_lines (int): Number of lines to read for detection.

    Returns:
        Tuple[str, str]: Detected separator and decimal format.
    """
    try:
        with open(file_path, "r", encoding="ISO-8859-1", errors="ignore") as file:
            lines = [next(file) for _ in range(num_lines)]
    except (StopIteration, FileNotFoundError) as e:
        logging.error(f"Error reading file {file_path}: {e}")
        return ";", ","

    # Count the occurrences of possible separators
    sep_counts = {
        sep: sum(line.count(sep) for line in lines) for sep in [",", ";", "\t"]
    }
    # detected_sep = max(sep_counts, key=sep_counts.get)
    detected_sep = max(sep_counts, key=lambda sep: sep_counts.get(sep, 0))
    detected_decimal = "," if detected_sep == ";" else "."

    return detected_sep, detected_decimal


def read_csv_data(file_path: str) -> pd.DataFrame:
    """
    Reads CSV data from a given file path, detecting the format and cleaning the column names.

    Args:
        file_path (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Pandas DataFrame containing the cleaned data.
    """
    # Detect the format of the CSV file
    detected_sep, detected_decimal = detect_csv_format(file_path)
    logging.debug(
        f"Detected separator '{detected_sep}' and decimal '{detected_decimal}' for file {file_path}"
    )

    try:
        data_frame = pd.read_csv(
            file_path,
            index_col=False,
            sep=detected_sep,
            decimal=detected_decimal,
            low_memory=False,
            encoding="ISO-8859-1",
        )
    except Exception as e:
        logging.error(f"Error reading CSV data from file {file_path}: {e}")
        return pd.DataFrame()

    # Clean and standardize column names
    data_frame.columns = (
        data_frame.columns.str.replace('="', "", regex=False)
        .str.replace('"', "", regex=False)
        .str.strip()
    )
    data_frame.rename(
        columns={
            column: column.replace(" /", "_").replace(" ", "_")
            for column in data_frame.columns
        },
        inplace=True,
    )

    return data_frame


def load_experiment_archive(archive_path: str) -> List[Dict[str, Any]]:
    """Load the compressed experiment archive produced by ``NPZFileWriter``."""

    if not os.path.exists(archive_path):
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    opener = gzip.open if archive_path.endswith(".gz") else open

    with opener(archive_path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, list):
        raise ValueError("Invalid archive format: expected a list of experiment records.")

    records: List[Dict[str, Any]] = []
    for entry in payload:
        meta = entry.get("meta", {})
        results = _from_serializable_result(entry.get("results", {}))
        records.append({"meta": meta, "results": results})

    return records
