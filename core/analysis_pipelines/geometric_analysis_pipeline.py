#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

from core.analysis_pipelines.analysis_pipeline import AnalysisPipeline
from typing import Any, Dict, List, Tuple
import pandas as pd
import logging
import numpy as np
from scipy import integrate, signal, stats
import matplotlib.pyplot as plt
import os

from core.utils.plot_utils import *
from core.utils.io_utils import save_json


class GeometricAnalysisPipeline(AnalysisPipeline):
    """
    Geometric analysis pipeline of Stable.
    """

    def __init__(self, config) -> None:
        """
        Initialize the geometry analysis pipeline.

        Args:
            config (Dict): Configuration dictionary containing analysis parameters.
        """
        self.logger = logging.getLogger(__name__)
        geometric_config = config["geometric_analysis"]
        self.analyses = geometric_config.get("activated_pipelines", [])

    def run_analysis(
        self,
        patient_data: pd.Series,
        force_plate_data: Dict[str, pd.DataFrame],
        generate_plots: bool = False,
        generate_video: bool = False,
        output_directory: str = "",
    ) -> Dict[str, Any]:
        """
        Run the analysis pipeline on the given data frame.

        Args:
            patient_data (pd.Series): Patient characteristics.
            force_plate_data (Dict[str, np.ndarray]): Data frame containing the signals to be analyzed.
            generate_plots (bool): If True, generates plots.
            generate_video (bool): If True, generates videos.
            output_directory (str): Output folder to save the plots.
        Returns:
            Dict[str, Any]: Dictionary containing the results of the analysis.
        """
        # Extract necessary signals from patient_data and force_plate_data
        t = force_plate_data["t"].to_numpy()
        fs = force_plate_data["fs"].to_numpy()[0]
        patient_mass = patient_data["Mass_kg"]
        patient_height = patient_data["Size_m"]
        CoP_X = force_plate_data["CoP_X"].to_numpy()
        CoP_Y = force_plate_data["CoP_Y"].to_numpy()
        CoP_X_centered = force_plate_data["CoP_X_centered"].to_numpy()
        CoP_Y_centered = force_plate_data["CoP_Y_centered"].to_numpy()
        # CoP_vel = force_plate_data["CoP_vel"].to_numpy()
        # CoP_vel_X = force_plate_data["CoP_vel_X"].to_numpy()
        # CoP_vel_Y = force_plate_data["CoP_vel_Y"].to_numpy()
        # F_left = force_plate_data["F_left"].to_numpy()
        # F_right = force_plate_data["F_right"].to_numpy()

        if "geom" in self.analyses or "all" in self.analyses:
            # Compute general metrics from the CoP data
            general_metrics = self._compute_general_metrics(
                t, CoP_X, CoP_Y, CoP_X_centered, CoP_Y_centered
            )
        else:
            general_metrics = {}

        if "ell" in self.analyses or "all" in self.analyses:
            # Compute confidence ellipse parameters
            ellipse_parameters = self._compute_confidence_ellipse(
                x=CoP_X, y=CoP_Y, confidence_level=80.7
            )
        else:
            ellipse_parameters = {}

        if "es" in self.analyses or "all" in self.analyses:
            # Validate patient data before running equilibrium score analysis
            if (patient_height is None or patient_height <= 0 or np.isnan(patient_height) or
                patient_mass is None or patient_mass <= 0 or np.isnan(patient_mass)):
                self.logger.warning(
                    f"Skipping equilibrium score ('es') analysis due to invalid patient data: "
                    f"patient_height={patient_height} m, patient_mass={patient_mass} kg. "
                    f"These values are likely missing or sentinel values (-1). "
                    f"Other analyses ('geom', 'ell') will still run."
                )
                es_parameters = {}
            else:
                # Estimate CoM trajectory
                CoM_X, CoM_Y, CoM_Z = self._estimate_center_of_gravity(
                    CoP_X, CoP_Y, patient_height, patient_mass, fs
                )

                # Compute sway angles
                Theta_AP, Theta_ML = self._compute_sway_angle(
                    CoP_X, CoP_Y, CoM_X, CoM_Y, CoM_Z
                )

                # Compute equilibrium scores
                (
                    ES_AP,
                    ES_ML,
                    Theta_A,
                    Theta_P,
                    Theta_M,
                    Theta_L,
                ) = self._compute_equilibrium_score(CoP_X, CoP_Y, CoM_X, CoM_Y, CoM_Z)

                es_parameters = {
                    "CoM_X(m)": CoM_X,  # np.ndarray
                    "CoM_Y(m)": CoM_Y,  # np.ndarray
                    "CoM_Z(m)": CoM_Z,  # np.ndarray
                    "ES_AP(%)": ES_AP,  # float
                    "ES_ML(%)": ES_ML,  # float
                    "Sway_A(°)": Theta_A,  # float
                    "Sway_P(°)": Theta_P,  # float
                    "Sway_M(°)": Theta_M,  # float
                    "Sway_L(°)": Theta_L,  # float
                    "Sway_AP(°)": Theta_AP,  # np.ndarray
                    "Sway_ML(°)": Theta_ML,  # np.ndarray
                }
        else:
            es_parameters = {}

        # Persist geometric analysis results to JSON (always, if any results)
        combined_geo_results = {**general_metrics, **ellipse_parameters, **es_parameters}
        if combined_geo_results:
            geometric_directory = os.path.join(output_directory, "geometric_analysis")
            os.makedirs(geometric_directory, exist_ok=True)
            save_json(
                combined_geo_results,
                os.path.join(geometric_directory, "geometric_results.json"),
            )

        if generate_plots:
            # Only plot if es analysis was actually performed (not just requested)
            if ("es" in self.analyses or "all" in self.analyses) and es_parameters:
                geometric_directory = os.path.join(
                    output_directory, "geometric_analysis"
                )
                os.makedirs(geometric_directory, exist_ok=True)
                plot_sway_histogram(
                    t, Theta_AP, Theta_ML, f"sway_hist", geometric_directory
                )
                plot_3D_CoP(
                    CoP_X, CoP_Y, CoM_X, CoM_Y, CoM_Z, f"3d_cop", geometric_directory
                )

        if generate_video:
            pass

        # Return results
        return {**general_metrics, **ellipse_parameters, **es_parameters}

    ####################################################################################################
    ##############################     Geometry Analysis Functions     #################################
    ####################################################################################################

    def _compute_general_metrics(
        self,
        t: np.ndarray,
        CoP_X: np.ndarray,
        CoP_Y: np.ndarray,
        CoP_X_centered: np.ndarray,
        CoP_Y_centered: np.ndarray,
    ):
        """
        Compute geometric criteria from the CoP data.

        Args:
            t (np.ndarray): Vector of sampling epochs.
            CoP_X (np.ndarray): X-coordinate of the Center of Pressure (CoP).
            CoP_Y (np.ndarray): Y-coordinate of the Center of Pressure (CoP).
            CoP_X_centered (np.ndarray): Centered X-coordinate of the Center of Pressure (CoP).
            CoP_Y_centered (np.ndarray): Centered Y-coordinate of the Center of Pressure (CoP).

        Returns:
            Dict[str, float]: Dictionary containing the geometric metrics.
        """
        # Compute path distance and other metrics
        dx = np.diff(CoP_X)
        dy = np.diff(CoP_Y)
        distances = np.sqrt(dx**2 + dy**2)
        path_distance = np.sum(distances)

        # Compute total excursions
        totex = np.sum(
            np.sqrt(np.diff(CoP_X_centered) ** 2 + np.diff(CoP_Y_centered) ** 2)
        )
        totex_AP = np.sum(np.abs(np.diff(CoP_Y_centered)))
        totex_ML = np.sum(np.abs(np.diff(CoP_X_centered)))

        # Mean distance
        N = len(CoP_X_centered)
        rd = np.sqrt(CoP_X_centered**2 + CoP_Y_centered**2)
        mdist = np.mean(rd)
        mdist_AP = np.mean(np.abs(CoP_Y_centered))
        mdist_ML = np.mean(np.abs(CoP_X_centered))

        # Mean velocity
        delta_t = t[-1] - t[0]
        mvel = totex / delta_t
        mvel_AP = totex_AP / delta_t
        mvel_ML = totex_ML / delta_t

        # RMS distance
        rms_dist = np.sqrt(np.mean(rd**2))
        rms_dist_AP = np.sqrt(np.mean(CoP_Y_centered**2))
        rms_dist_ML = np.sqrt(np.mean(CoP_X_centered**2))

        # Confidence circle area
        Z095 = 1.645
        cc_area = np.pi * (mdist + Z095 * np.sqrt(rms_dist**2 - mdist**2))

        return {
            "Path_length(m)": path_distance,  # float
            "TOTEX(m)": totex,  # float
            "TOTEX_AP(m)": totex_AP,  # float
            "TOTEX_ML(m)": totex_ML,  # float
            "MDIST(m)": mdist,  # float
            "MDIST_AP(m)": mdist_AP,  # float
            "MDIST_ML(m)": mdist_ML,  # float
            "MVEL(m/s)": mvel,  # float
            "MVEL_AP(m/s)": mvel_AP,  # float
            "MVEL_ML(m/s)": mvel_ML,  # float
            "RMS_DIST(m)": rms_dist,  # float
            "RMS_DIST_AP(m)": rms_dist_AP,  # float
            "RMS_DIST_ML(m)": rms_dist_ML,  # float
            "CC_AREA_95%(m^2)": cc_area,  # float
        }

    def _compute_confidence_ellipse(
        self,
        x: np.ndarray,
        y: np.ndarray,
        confidence_level: float,
    ) -> Tuple[
        np.ndarray, float, float, float, float, float, np.ndarray, np.ndarray, float
    ]:
        """
        Compute parameters for a confidence ellipse based on x and y data.

        Args:
            x (np.ndarray): X data points.
            y (np.ndarray): Y data points.
            confidence_level (float): Confidence level between 0 and 100.

        Returns:
            Dict containing:
                - Mean (np.ndarray)
                - Width (float)
                - Height (float)
                - Angle (float)
                - Surface area (float)
                - Eccentricity (float)
                - Eigenvectors (np.ndarray)
                - Eigenvalues (np.ndarray)
                - Number of standard deviations (float)
        """
        assert 0 < confidence_level <= 100, "Confidence must be between 0% and 100%"
        assert len(x) == len(y), "x and y must be the same size"

        # For an ellipse, we take the square root because we are interested in the distance (radius)
        degrees_of_freedom = 2
        chi_square_value = stats.chi2.ppf(confidence_level / 100.0, degrees_of_freedom)
        n_std = np.sqrt(chi_square_value)
        mean = np.array([np.mean(x), np.mean(y)])
        cov = np.cov(x, y)

        # Eigenvalues and eigenvectors
        eig_vals, eig_vecs = np.linalg.eigh(cov)

        # Calculate the ellipse angle in degrees
        angle = np.degrees(np.arctan2(eig_vecs[1, 1], eig_vecs[1, 0]))

        # Compute the ellipse surface
        width, height = 2 * n_std * np.sqrt(eig_vals)
        surface = np.pi * width * height / 4

        # Compute the eccentricity
        eccentricity = np.sqrt(1 - (min(abs(eig_vals)) / max(abs(eig_vals))))

        self.logger.debug("Computed confidence ellipse parameters.")
        return {
            "CE_mean": mean,  # np.ndarray
            "CE_width": width,  # float
            "CE_height": height,  # float
            "CE_angle": angle,  # float
            "CE_surface": surface,  # float
            "CE_eccentricity": eccentricity,  # float
            "CE_eig_vecs": eig_vecs,  # np.ndarray
            "CE_eig_vals": eig_vals,  # np.ndarray
            "CE_n_std": n_std,  # float
        }

    def _compute_sway_angle(
        self,
        CoP_X: np.ndarray,
        CoP_Y: np.ndarray,
        CoM_X: np.ndarray,
        CoM_Y: np.ndarray,
        CoM_Z: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute sway angles in the Anterior-Posterior (AP) and Medial-Lateral (ML) directions.

        Args:
            CoP_X (np.ndarray): X-coordinate of the Center of Pressure (CoP).
            CoP_Y (np.ndarray): Y-coordinate of the CoP.
            CoM_X (np.ndarray): X-coordinate of the Center of Mass (CoM).
            CoM_Y (np.ndarray): Y-coordinate of the CoM.
            CoM_Z (np.ndarray): Z-coordinate of the CoM.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Sway angles in the AP and ML directions (degrees).
        """
        # Common quantities in [m]
        dX = CoM_X - CoP_X
        dY = CoM_Y - CoP_Y
        dZ = CoM_Z

        # Antero-posterior axis calculations
        l_XZ = np.sqrt(dX**2 + dZ**2)
        # Suppress warnings but preserve NaN for invalid operations (div by zero, arccos out of range)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio_AP = dZ / l_XZ
            Theta_AP = np.rad2deg(np.arccos(ratio_AP)) * np.sign(dX)

        # Medial-lateral axis calculations
        l_YZ = np.sqrt(dY**2 + dZ**2)
        # Suppress warnings but preserve NaN for invalid operations (div by zero, arccos out of range)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio_ML = dZ / l_YZ
            Theta_ML = np.rad2deg(np.arccos(ratio_ML)) * np.sign(dY)

        # Log warning if NaN values are present (indicates data quality issues)
        n_nan_ap = np.sum(np.isnan(Theta_AP))
        n_nan_ml = np.sum(np.isnan(Theta_ML))
        if n_nan_ap > 0 or n_nan_ml > 0:
            self.logger.warning(
                f"Sway angle computation resulted in {n_nan_ap} NaN values in AP direction "
                f"and {n_nan_ml} NaN values in ML direction. This indicates data quality issues "
                f"(division by zero or invalid CoM/CoP values)."
            )

        self.logger.debug("Computed sway angles.")
        return Theta_AP, Theta_ML

    def _estimate_center_of_gravity(
        self,
        CoP_x: np.ndarray,
        CoP_y: np.ndarray,
        patient_size: float,
        patient_mass: float,
        fs: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Estimate the Center of Mass (CoM) trajectory by low-pass filtering the CoP signal (Caron et al. 1997).

        Args:
            CoP_x (np.ndarray): X-coordinate of the CoP in meters.
            CoP_y (np.ndarray): Y-coordinate of the CoP in meters.
            patient_size (float): Height of the patient in meters.
            patient_mass (float): Mass of the patient in kg.
            fs (float): Sampling frequency.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: Filtered X, Y coordinates of the CoM and Z coordinate as a constant array.
        """
        g = 9.81  # Gravitational acceleration [m/s^2]

        # Approximate CoM height (as per Leonardo Mechanography manual):
        CoM_Z_m = 0.5527 * patient_size

        # Compute patient AP and ML moment of Inertia around the ankles: c.f. eq.6 in Lafond et al. 2004
        # https://www.sciencedirect.com/science/article/abs/pii/S0021929003002513
        # Also justified in (Ledept and Breniere, 1994; Rougier et al., 2001)
        I_AP = 0.0533 * patient_mass * patient_size**2
        I_ML = 0.0572 * patient_mass * patient_size**2

        # Calculate lowpass cutoff frequency
        # https://www.mathworks.com/help/sps/ref/secondorderfilter.html
        E_pot = patient_mass * g * CoM_Z_m
        # Suppress warnings but preserve NaN for invalid operations (negative sqrt arguments from bad data)
        with np.errstate(invalid='ignore'):
            omega_AP = np.sqrt(E_pot / (I_AP + patient_mass * CoM_Z_m**2))
            omega_ML = np.sqrt(E_pot / (I_ML + patient_mass * CoM_Z_m**2))
        fc_AP = omega_AP / (2 * np.pi)
        fc_ML = omega_ML / (2 * np.pi)

        # Validate cutoff frequencies before filter design
        if np.isnan(fc_AP) or np.isnan(fc_ML) or fc_AP <= 0 or fc_ML <= 0:
            raise ValueError(
                f"Invalid filter cutoff frequencies computed (fc_AP={fc_AP} Hz, fc_ML={fc_ML} Hz). "
                f"This indicates problematic patient data: patient_mass={patient_mass} kg, "
                f"patient_size={patient_size} m. Please check input data quality."
            )

        self.logger.debug(f"Lowpass cutoff pulsation AP: {fc_AP} Hz")
        self.logger.debug(f"Lowpass cutoff pulsation ML: {fc_ML} Hz")

        # Forward-backward Butterworth filters
        f_nyquist = 0.5 * fs  # Nyquist frequency
        b_AP, a_AP = signal.butter(
            N=2,
            Wn=fc_AP / f_nyquist,
            btype="lowpass",
            fs=fs,
            output="ba",
        )
        b_ML, a_ML = signal.butter(
            N=2,
            Wn=fc_ML / f_nyquist,
            btype="lowpass",
            fs=fs,
            output="ba",
        )

        # Lag compensation using forward-backward filtering
        CoM_X = signal.filtfilt(b_ML, a_ML, CoP_x, padlen=10)
        CoM_Y = signal.filtfilt(b_AP, a_AP, CoP_y, padlen=10)
        CoM_Z = CoM_Z_m * np.ones_like(CoM_Y)  # Horizontal plane assumption

        self.logger.debug("Estimated center of gravity.")
        return CoM_X, CoM_Y, CoM_Z

    def _compute_equilibrium_score(
        self,
        CoP_X: np.ndarray,
        CoP_Y: np.ndarray,
        CoM_X: np.ndarray,
        CoM_Y: np.ndarray,
        CoM_Z: np.ndarray,
    ) -> Tuple[float, float, float, float, float, float]:
        """
        Compute the equilibrium score based on CoP and CoM data.

        Args:
            CoP_X (np.ndarray): X-coordinate of the CoP in [m].
            CoP_Y (np.ndarray): Y-coordinate of the CoP in [m].
            CoM_X (np.ndarray): X-coordinate of the CoM in [m].
            CoM_Y (np.ndarray): Y-coordinate of the CoM in [m].
            CoM_Z (np.ndarray): Z-coordinate of the CoM in [m].

        Returns:
            Tuple[float, float, float, float, float, float]: Equilibrium scores and sway angles in AP and ML directions.
        """
        # Common quantities in [m]
        dX = CoM_X - CoP_X
        dY = CoM_Y - CoP_Y
        dZ = CoM_Z

        # Antero-posterior axis calculations
        l_YZ = np.sqrt(dY**2 + dZ**2)
        Theta_ant = max(np.rad2deg(np.arccos(dZ / l_YZ)) * np.sign(dX))
        Theta_post = min(np.rad2deg(np.arccos(dZ / l_YZ)) * np.sign(dX))
        ES_AP = max(0.0, 100.0 * (12.5 - (Theta_ant - Theta_post)) / 12.5)

        # Medial-lateral axis calculations
        l_XZ = np.sqrt(dX**2 + dZ**2)
        Theta_med = max(np.rad2deg(np.arccos(dZ / l_XZ)) * np.sign(dY))
        Theta_lat = min(np.rad2deg(np.arccos(dZ / l_XZ)) * np.sign(dY))
        ES_ML = max(0.0, 100.0 * (12.5 - (Theta_med - Theta_lat)) / 12.5)

        self.logger.debug("Computed equilibrium score.")
        return ES_AP, ES_ML, Theta_ant, Theta_post, Theta_med, Theta_lat
