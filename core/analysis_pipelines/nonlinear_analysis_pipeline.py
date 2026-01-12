#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

from core.analysis_pipelines.analysis_pipeline import AnalysisPipeline
from typing import Any, Dict, List, Tuple, Iterable, Optional
import antropy as ant
import pandas as pd
import logging
import numpy as np
from scipy import signal
import os
import pywt
import fractalfoundry as ff
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import gaussian_kde
from scipy.interpolate import interp1d
from sklearn.neighbors import KernelDensity
from pyentrp import entropy as ent
import antropy as ant

from core.utils.plot_utils import *
from core.utils.io_utils import save_json


def _orthogonal_angle(theta: float) -> float:
    """Return the angle orthogonal to `theta` folded into [0, pi).

    Many directional methods (DDMA/OFSCA) yield extrema (min/max) at angles
    that are orthogonal to the principal component orientation. To obtain the
    component orientation from an extremum angle `theta_hat`, rotate by 90°.
    """
    return float((theta + np.pi / 2.0) % np.pi)


class NonlinearAnalysisPipeline(AnalysisPipeline):
    """
    Nonlinear analysis pipeline of Stable.
    """

    def __init__(self, config) -> None:
        """
        Initialize the nonlinear analysis pipeline.
        """
        self.logger = logging.getLogger(__name__)
        fractal_config = config["nonlinear_analysis"]
        self.analyses = fractal_config.get("activated_pipelines", [])
        self.logBase = fractal_config.get("log_base", 10)
        self.poly_fit_order = fractal_config.get("poly_fit_order", 2)
        self.n_angles = fractal_config.get("n_angles", 180)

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
        signals = {
            "F_left": force_plate_data["F_left"].to_numpy(),
            "F_right": force_plate_data["F_right"].to_numpy(),
            "CoP_X": force_plate_data["CoP_X"].to_numpy(),
            "CoP_Y": force_plate_data["CoP_Y"].to_numpy(),
            "CoP_vel": force_plate_data["CoP_vel"].to_numpy(),
            "CoP_vel_X": force_plate_data["CoP_vel_X"].to_numpy(),
            "CoP_vel_Y": force_plate_data["CoP_vel_Y"].to_numpy(),
        }
        signal_pairs = [
            ("F_left", "F_right"),
            ("CoP_X", "CoP_Y"),
            ("CoP_vel_X", "CoP_vel_Y"),
        ]

        if "dfa" in self.analyses or "all" in self.analyses:
            # Compute DFA analysis
            fractal_quantities = self._frequency_specific_fractal(signals, fs)
        else:
            fractal_quantities = {}

        if "dfa_ac" in self.analyses or "all" in self.analyses:
            # Compute DFA analysis with automatic crossover detection
            fractal_ac_quantities = self._frequency_specific_fractal_ac(signals, fs)
        else:
            fractal_ac_quantities = {}

        if "mfdfa" in self.analyses or "all" in self.analyses:
            # Compute MFDFA analysis
            multifractal_quantities = self._multifractal_analysis(signals, fs)
        else:
            multifractal_quantities = {}

        if "ofsca" in self.analyses or "all" in self.analyses:
            # Compute oriented fractal scaling (OFSCA)
            ofsca_quantities = self._ofsca(
                signals=signals,
                signal_pairs=signal_pairs,
                n_angles=64,
                fs=fs,
            )
        else:
            ofsca_quantities = {}

        if "fsofsca" in self.analyses or "all" in self.analyses:
            # Compute frequency-specific oriented fractal scaling (OFSCA)
            fsofsca_quantities = self._frequency_specific_ofsca(
                signals=signals,
                signal_pairs=signal_pairs,
                n_angles=self.n_angles,
                fs=fs,
            )
            fsofsca_quantities_processed = self._process_fsofsca_results(
                fsofsca_quantities
            )
        else:
            fsofsca_quantities = {}
            fsofsca_quantities_processed = {}

        if "fsofsca_ac" in self.analyses or "all" in self.analyses:
            # Compute frequency-specific oriented fractal scaling with auto-crossover (OFSCA_AC)
            fsofsca_ac_quantities = self._frequency_specific_ofsca_ac(
                signals=signals,
                signal_pairs=signal_pairs,
                n_angles=self.n_angles,
                fs=fs,
                n_domains=3,
            )
        else:
            fsofsca_ac_quantities = {}

        if "higuchi" in self.analyses or "all" in self.analyses:
            higuchi_quantities = self._higuchi_fractal_dimension(signals)
        else:
            higuchi_quantities = {}

        if "wtmm" in self.analyses or "all" in self.analyses:
            # Compute WTMM analysis
            wavelet_quantities = self._wtmm_analysis(signals)
        else:
            wavelet_quantities = {}

        if "mse" in self.analyses or "all" in self.analyses:
            # Compute MultiScale Entropy analysis
            mse_quantities = self._mse_analysis(
                signals,
                m=2,
                r_factor=0.15,
                scale_max=20,
            )
        else:
            mse_quantities = {}

        if "ent" in self.analyses or "all" in self.analyses:
            # Compute Entropy analysis
            ent_quantities = self._entropy_analysis(
                signals,
            )
        else:
            ent_quantities = {}

        # Persist analysis results to JSON alongside plot directories (always)
        # DFA
        if ("dfa" in self.analyses or "all" in self.analyses) and fractal_quantities:
            dfa_directory = os.path.join(
                output_directory,
                "nonlinear_analysis",
                "detrended_fluctuation_analysis",
            )
            os.makedirs(dfa_directory, exist_ok=True)
            save_json(
                fractal_quantities, os.path.join(dfa_directory, "dfa_results.json")
            )

        # DFA with auto-crossover
        if (
            "dfa_ac" in self.analyses or "all" in self.analyses
        ) and fractal_ac_quantities:
            dfa_ac_directory = os.path.join(
                output_directory,
                "nonlinear_analysis",
                "detrended_fluctuation_analysis_ac",
            )
            os.makedirs(dfa_ac_directory, exist_ok=True)
            save_json(
                fractal_ac_quantities,
                os.path.join(dfa_ac_directory, "dfa_ac_results.json"),
            )

        # MFDFA
        if (
            "mfdfa" in self.analyses or "all" in self.analyses
        ) and multifractal_quantities:
            mfdfa_directory = os.path.join(
                output_directory,
                "nonlinear_analysis",
                "multifractal_detrended_fluctuation_analysis",
            )
            os.makedirs(mfdfa_directory, exist_ok=True)
            save_json(
                multifractal_quantities,
                os.path.join(mfdfa_directory, "mfdfa_results.json"),
            )

        # OFSCA
        if ("ofsca" in self.analyses or "all" in self.analyses) and ofsca_quantities:
            ofsca_directory = os.path.join(
                output_directory, "nonlinear_analysis", "ofsca_analysis"
            )
            os.makedirs(ofsca_directory, exist_ok=True)
            save_json(
                ofsca_quantities, os.path.join(ofsca_directory, "ofsca_results.json")
            )

        # FsOFSCA (raw + processed)
        if (
            "fsofsca" in self.analyses or "all" in self.analyses
        ) and fsofsca_quantities:
            fsofsca_directory = os.path.join(
                output_directory, "nonlinear_analysis", "fsofsca_analysis"
            )
            os.makedirs(fsofsca_directory, exist_ok=True)
            save_json(
                fsofsca_quantities,
                os.path.join(fsofsca_directory, "fsofsca_results_raw.json"),
            )
            if fsofsca_quantities_processed:
                save_json(
                    fsofsca_quantities_processed,
                    os.path.join(fsofsca_directory, "fsofsca_results_summary.json"),
                )

        # FsOFSCA with auto-crossover
        if (
            "fsofsca_ac" in self.analyses or "all" in self.analyses
        ) and fsofsca_ac_quantities:
            fsofsca_ac_directory = os.path.join(
                output_directory, "nonlinear_analysis", "fsofsca_ac_analysis"
            )
            os.makedirs(fsofsca_ac_directory, exist_ok=True)
            save_json(
                fsofsca_ac_quantities,
                os.path.join(fsofsca_ac_directory, "fsofsca_ac_results.json"),
            )

        # WTMM
        if ("wtmm" in self.analyses or "all" in self.analyses) and wavelet_quantities:
            wavelet_directory = os.path.join(
                output_directory, "nonlinear_analysis", "wavelet_analysis"
            )
            os.makedirs(wavelet_directory, exist_ok=True)
            save_json(
                wavelet_quantities,
                os.path.join(wavelet_directory, "wtmm_results.json"),
            )

        # MSE
        if ("mse" in self.analyses or "all" in self.analyses) and mse_quantities:
            mse_directory = os.path.join(
                output_directory, "nonlinear_analysis", "mse_analysis"
            )
            os.makedirs(mse_directory, exist_ok=True)
            save_json(mse_quantities, os.path.join(mse_directory, "mse_results.json"))

        if generate_plots:
            if "dfa" in self.analyses or "all" in self.analyses:
                # DFA plots:
                dfa_directory = os.path.join(
                    output_directory,
                    "nonlinear_analysis",
                    "detrended_fluctuation_analysis",
                )
                os.makedirs(dfa_directory, exist_ok=True)
                plot_dfa_results(
                    dfa_results=fractal_quantities,
                    output_directory=dfa_directory,
                    logBase=float(self.logBase),
                )

            if "dfa_ac" in self.analyses or "all" in self.analyses:
                # DFA plots with automatic crossover detection:
                dfa_ac_directory = os.path.join(
                    output_directory,
                    "nonlinear_analysis",
                    "detrended_fluctuation_analysis_ac",
                )
                os.makedirs(dfa_ac_directory, exist_ok=True)
                plot_dfa_ac_results(
                    dfa_results=fractal_ac_quantities,
                    output_directory=dfa_ac_directory,
                    logBase=float(self.logBase),
                )

            if "mfdfa" in self.analyses or "all" in self.analyses:
                # MFDFA plots:
                mfdfa_directory = os.path.join(
                    output_directory,
                    "nonlinear_analysis",
                    "multifractal_detrended_fluctuation_analysis",
                )
                os.makedirs(mfdfa_directory, exist_ok=True)
                plot_mfdfa_results(
                    mfdfa_results=multifractal_quantities,
                    output_directory=mfdfa_directory,
                    logBase=float(self.logBase),
                )

            if "ofsca" in self.analyses or "all" in self.analyses:
                # OFSCA plots:
                ofsca_directory = os.path.join(
                    output_directory, "nonlinear_analysis", "ofsca_analysis"
                )
                os.makedirs(ofsca_directory, exist_ok=True)
                plot_ofsca_results(
                    ofsca_results=ofsca_quantities,
                    output_directory=ofsca_directory,
                )

            if "fsofsca" in self.analyses or "all" in self.analyses:
                # FS-OFSCA plots:
                fsofsca_directory = os.path.join(
                    output_directory, "nonlinear_analysis", "fsofsca_analysis"
                )
                os.makedirs(fsofsca_directory, exist_ok=True)
                plot_fsofsca_results_concentric_half_rings(
                    fsofsca_results=fsofsca_quantities,
                    output_directory=fsofsca_directory,
                    logBase=self.logBase,
                )

            if "fsofsca_ac" in self.analyses or "all" in self.analyses:
                # FS-OFSCA_AC plots:
                fsofsca_ac_directory = os.path.join(
                    output_directory, "nonlinear_analysis", "fsofsca_ac_analysis"
                )
                os.makedirs(fsofsca_ac_directory, exist_ok=True)
                plot_fsofsca_ac_domains(
                    fsofsca_ac_results=fsofsca_ac_quantities,
                    output_directory=fsofsca_ac_directory,
                    logBase=self.logBase,
                )

            if "wtmm" in self.analyses or "all" in self.analyses:
                # Wavelet plots:
                wavelet_directory = os.path.join(
                    output_directory, "nonlinear_analysis", "wavelet_analysis"
                )
                os.makedirs(wavelet_directory, exist_ok=True)
                plot_wtmm_results(
                    time=t,
                    signals=signals,
                    wtmm_results=wavelet_quantities,
                    output_directory=wavelet_directory,
                )

            if "mse" in self.analyses or "all" in self.analyses:
                mse_directory = os.path.join(
                    output_directory, "nonlinear_analysis", "mse_analysis"
                )
                os.makedirs(mse_directory, exist_ok=True)
                plot_mse_results(
                    mse_quantities,
                    mse_directory,
                )

        if generate_video:
            pass

        return {
            **fractal_quantities,
            **multifractal_quantities,
            **fsofsca_quantities_processed,
            **higuchi_quantities,
            **wavelet_quantities,
            **mse_quantities,
            **ent_quantities,
        }

    ####################################################################################################
    ###################################      Wavelet Analysis      #####################################
    ####################################################################################################

    @staticmethod
    def _construct_maxima_lines(
        modulus_maxima_positions: List[np.ndarray],
        scales: np.ndarray,
        delta_t: int,
        min_length: int,
    ) -> List[List[Tuple[int, int]]]:
        """
        Constructs maxima lines across scales.

        Args:
            modulus_maxima_positions (List[np.ndarray]): List of maxima positions at each scale.
            scales (np.ndarray): Array of scales.
            delta_t (int): Maximum time difference between maxima at consecutive scales.
            min_length (int): Minimum length of maxima lines.

        Returns:
            List[List[Tuple[int, int]]]: List of maxima lines.
        """
        maxima_lines = []

        # Initialize maxima lines at the smallest scale
        scale_indices = range(len(scales))
        maxima_positions_prev = modulus_maxima_positions[0]
        for pos in maxima_positions_prev:
            maxima_lines.append(
                [(0, pos)]
            )  # Each line is a list of (scale_index, position)

        # Iterate over scales
        for i in scale_indices[1:]:
            maxima_positions = modulus_maxima_positions[i]
            linked_lines = []

            # For each existing maxima line, try to extend it
            for line in maxima_lines:
                if line[-1][0] == i - 1:
                    _, t_prev = line[-1]
                    # Find maxima at current scale within delta_t of t_prev
                    candidates = [
                        t for t in maxima_positions if abs(t - t_prev) <= delta_t
                    ]
                    if candidates:
                        # Choose the candidate closest to t_prev
                        t_curr = min(candidates, key=lambda t: abs(t - t_prev))
                        line.append((i, t_curr))
                        linked_lines.append(t_curr)
                    # If no candidates, line ends here

            # Start new maxima lines for maxima not linked
            unlinked_positions = [t for t in maxima_positions if t not in linked_lines]
            for pos in unlinked_positions:
                maxima_lines.append([(i, pos)])

        # Apply thresholds to maxima lines
        # Only keep lines that persist over at least min_length scales
        maxima_lines = [line for line in maxima_lines if len(line) >= min_length]

        return maxima_lines

    @staticmethod
    def _compute_partition_function(
        modulus: np.ndarray,
        maxima_lines: List[List[Tuple[int, int]]],
        q_values: np.ndarray,
    ) -> np.ndarray:
        """
        Computes the partition function Z(q, s) using the maxima lines.

        Args:
            modulus (np.ndarray): Array of wavelet modulus values.
            maxima_lines (List[List[Tuple[int, int]]]): List of maxima lines.
            q_values (np.ndarray): Array of q values.

        Returns:
            np.ndarray: Array of partition function values.
        """
        num_q = len(q_values)
        num_scales = modulus.shape[0]
        Z_q_s = np.zeros((num_q, num_scales))

        # For each q and scale, sum over maxima lines
        for idx_q, q in enumerate(q_values):
            for idx_s in range(num_scales):
                s = idx_s
                sum_q = 0
                for line in maxima_lines:
                    # Check if line has a point at this scale
                    for scale_idx, pos in line:
                        if scale_idx == idx_s:
                            # Get modulus value at this scale and position
                            W = modulus[scale_idx, pos]
                            sum_q += W**q
                            break  # Move to next line since we found the point at this scale
                Z_q_s[idx_q, idx_s] = sum_q

        # Avoid division by zero in later computations
        Z_q_s[Z_q_s == 0] = np.nan

        return Z_q_s

    @staticmethod
    def _find_local_maxima(
        x: np.ndarray,
        height=None,
        distance=None,
        prominence=None,
        width=None,
    ) -> np.ndarray:
        """
        Finds local maxima in a 1D signal.

        Args:
            x (np.ndarray): Input signal.
            height (float): Required height of peaks.
            distance (int): Required distance between peaks.
            prominence (float): Required prominence of peaks.
            width (float): Required width of peaks.

        Returns:
            np.ndarray: Array of maxima.
        """
        # Find peaks using scipy.signal.find_peaks
        peaks, properties = signal.find_peaks(
            x, height=height, distance=distance, prominence=prominence, width=width
        )

        # Initialize maxima array with zeros
        maxima = np.zeros_like(x)

        # Mark peaks with their amplitude
        maxima[peaks] = x[peaks]

        return maxima

    def _wtmm_analysis(
        self,
        signals: Dict[str, np.ndarray],
        scales=np.arange(2, 128),
        wavelet_name="gaus2",
        q_values=None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Execute Wavelet Transform Modulus Maxima (WTMM) analysis of a signal.

        Args:
            signals (Dict[str, np.ndarray]): Dict of input signals.
            scales (np.ndarray): Array of scales.
            wavelet_name (str): Name of the wavelet to use.
            q_values (np.ndarray): Array of q values.

        Returns:
            Dict[str, Tuple[float, ..., float]]): DFA exponents for specified frequency ranges.
        """
        if q_values is None:
            q_values = np.linspace(-5, 5, 41)  # Range of q values

        self.logger.debug("Starting Wavelet Transform Modulus Maxima (WTMM) analysis.")
        wavelet_quantities = {}
        for key, sig in signals.items():
            # Step 1: Compute CWT
            # Purpose: To obtain the wavelet coefficients at various scales.
            coefficients, frequencies = pywt.cwt(sig, scales, wavelet_name)
            modulus = np.abs(coefficients)

            # Step 2: Identify Modulus Maxima at Each Scale
            modulus_maxima_positions = []

            # Iterate over each scale.
            for i in range(len(scales)):
                scale = scales[i]
                y = modulus[i, :]

                # Find local maxima at this scale
                distance = max(1, int(scale / 2))
                height = np.mean(y) + np.std(y)

                # Use find_peaks to detect local maxima in the modulus of the wavelet coefficients.
                peaks, _ = signal.find_peaks(y, height=height, distance=distance)

                # Store the positions of these maxima for each scale.
                modulus_maxima_positions.append(peaks)

            # Step 3: Construct Maxima Lines Across Scales
            # Objective: Link maxima across scales to form continuous lines that represent singularities in the signal.
            delta_t = 2  # Maximum time difference between maxima at consecutive scales
            min_length = 3  # Minimum length of maxima lines (number of scales)
            maxima_lines = self._construct_maxima_lines(
                modulus_maxima_positions,
                scales,
                delta_t,
                min_length,
            )

            # Step 4: Compute Partition Function Using Maxima Lines
            # Purpose: To calculate  Z(q, s)  by summing the contributions of the wavelet modulus maxima raised to the power  q  at each scale.
            Z_q_s = self._compute_partition_function(modulus, maxima_lines, q_values)

            # Step 5: Estimate Scaling Exponents and Multifractal Spectrum
            log_scales = np.log2(scales)
            tau_q = np.zeros(len(q_values))
            # Perform linear regression of  \log_2 Z(q, s)  versus  \log_2 s  to estimate  \tau(q) .
            for idx_q, q in enumerate(q_values):
                # Use only scales where Z_q_s is not zero
                valid = Z_q_s[idx_q, :] > 0
                coeffs = np.polyfit(log_scales[valid], np.log2(Z_q_s[idx_q, valid]), 1)
                tau_q[idx_q] = coeffs[0]

            # Compute singularity spectrum f_alpha using the Legendre transform.
            alpha = np.gradient(tau_q, q_values)
            f_alpha = q_values * alpha - tau_q

            wavelet_quantities[f"wtmm_{key}"] = {
                "scales": scales,
                "q_values": q_values,
                "modulus": modulus,
                "maxima_positions": modulus_maxima_positions,
                "maxima_lines": maxima_lines,
                "tau_q": tau_q,
                "alpha": alpha,
                "f_alpha": f_alpha,
            }

        self.logger.debug("Wavelet Transform Modulus Maxima (WTMM) analysis completed.")

        return wavelet_quantities

    ####################################################################################################
    #############################            Fractal Analysis            ###############################
    ####################################################################################################

    def _window_range(
        self,
        size_min: int,
        size_max: int,
        fs: float,
        f_min: float,
        f_max: float,
    ) -> np.ndarray:
        # Enforce library requirement: min window >= poly_order + 2
        required_min = int(self.poly_fit_order) + 2
        n_min = max(size_min, required_min, int(np.floor(fs / f_max)))
        n_max = min(size_max, int(np.ceil(fs / f_min)))
        if n_min > n_max:
            return np.array([], dtype=np.int32)

        log_min = np.log2(n_min)
        log_max = np.log2(n_max)
        points_per_octave = 10
        num_steps = int(np.ceil((log_max - log_min) * points_per_octave)) + 1
        window_sizes = np.logspace(log_min, log_max, num=num_steps, base=2)
        window_sizes = np.unique(np.round(window_sizes).astype(np.int32))
        return window_sizes

    def _multifractal_analysis(
        self,
        signals: Dict[str, np.ndarray],
        fs: float,
    ) -> Dict[str, Dict[str, Any]]:
        self.logger.debug("Starting multi-fractal analysis with FractalFoundry.")
        fractal_quantities: Dict[str, Dict[str, Any]] = {}
        for key, sig in signals.items():
            N = len(sig)
            # Minimum window must satisfy poly_order + 2 per fractalfoundry validation
            size_min = max(10, int(self.poly_fit_order) + 2)
            size_max = int(np.floor(N / 4))
            # Ensure we have a reasonable set of windows; fallback to dense if short series
            if size_max <= size_min:
                continue

            qs = np.arange(-3, 4, 0.1)

            # Use new mfdfa function with integrate=True
            log_fluct, log_scales = ff.mfdfa(
                sig,
                qs=qs,
                poly_order=self.poly_fit_order,
                min_window=size_min,
                max_window=size_max,
                reverse_segments=True,
                integrate=True,
                log_base=self.logBase,
            )

            # Extract windows, q_moments, and fluctuations from result
            windows = self.logBase ** log_scales
            fluctuations = self.logBase ** log_fluct 
            q_moments = qs

            # Compute Hurst exponent by fitting q=2 fluctuations
            q2_idx = np.argmin(np.abs(q_moments - 2.0))
            log_n = np.log(windows) / np.log(self.logBase)
            log_F_q2 = np.log(fluctuations[q2_idx, :]) / np.log(self.logBase)
            hurst_fit = np.polyfit(log_n, log_F_q2, 1)
            hurst = hurst_fit[0]
            hurst_intercept = hurst_fit[1]

            # Compute mass exponents tau(q) = q*h(q) - 1
            # h(q) is the generalized Hurst exponent
            h_q = np.zeros(len(q_moments))
            for i, q in enumerate(q_moments):
                log_F_q = np.log(fluctuations[i, :]) / np.log(self.logBase)
                h_q[i] = np.polyfit(log_n, log_F_q, 1)[0]
            tau = q_moments * h_q - 1

            # Compute multifractal spectrum using Legendre transform
            # alpha = dτ/dq, f(alpha) = q*alpha - tau(q)
            alpha = np.gradient(tau, q_moments)
            spectrum = q_moments * alpha - tau

            fractal_quantities[f"mfdfa_{key}"] = {
                "window_sizes": windows,
                "fluctuations": fluctuations,
                "hurst": hurst,
                "hurst_intercept": hurst_intercept,
                "tau": tau,
                "alpha": alpha,
                "spectrum": spectrum,
                "q_orders": q_moments,
            }

        self.logger.debug("Multi-fractal analysis completed.")
        return fractal_quantities

    def _frequency_specific_fractal(
        self,
        signals: Dict[str, np.ndarray],
        fs: float,
    ) -> Dict[str, Dict[str, Any]]:
        self.logger.debug(
            "Starting frequency-specific fractal analysis (FractalFoundry)."
        )
        fractal_quantities: Dict[str, Dict[str, Any]] = {}

        N = len(next(iter(signals.values())))
        size_min = max(10, int(self.poly_fit_order) + 2)
        size_max = int(np.floor(N / 4))

        windows_proprioception = self._window_range(size_min, size_max, fs, 2.0, 20.0)
        windows_vestibular = self._window_range(size_min, size_max, fs, 0.1, 1.0)

        for key, sig in signals.items():
            # Compute DFA for proprioception range
            if windows_proprioception.size > 0:
                min_w_prop = int(windows_proprioception.min())
                max_w_prop = int(windows_proprioception.max())
                log_fluct, log_scales = ff.dfa(
                    sig,
                    poly_order=self.poly_fit_order,
                    min_window=min_w_prop,
                    max_window=max_w_prop,
                    reverse_segments=True,
                    integrate=True,
                    log_base=self.logBase,
                )
                n_prop = self.logBase ** log_scales
                F_prop = self.logBase ** log_fluct 

                # Compute Hurst exponent
                log_n_prop = np.log(n_prop) / np.log(self.logBase)
                log_F_prop = np.log(F_prop) / np.log(self.logBase)
                hurst_fit_prop = np.polyfit(log_n_prop, log_F_prop, 1)
                hurst_prop = hurst_fit_prop[0]
                intercept_prop = hurst_fit_prop[1]
            else:
                n_prop = np.array([])
                F_prop = np.array([])
                hurst_prop = float("nan")
                intercept_prop = float("nan")

            # Compute DFA for vestibular range
            if windows_vestibular.size > 0:
                min_w_vest = int(windows_vestibular.min())
                max_w_vest = int(windows_vestibular.max())
                log_fluct, log_scales = ff.dfa(
                    sig,
                    poly_order=self.poly_fit_order,
                    min_window=min_w_vest,
                    max_window=max_w_vest,
                    reverse_segments=True,
                    integrate=True,
                    log_base=self.logBase,
                )
                n_vest = self.logBase ** log_scales
                F_vest = self.logBase ** log_fluct 

                # Compute Hurst exponent
                log_n_vest = np.log(n_vest) / np.log(self.logBase)
                log_F_vest = np.log(F_vest) / np.log(self.logBase)
                hurst_fit_vest = np.polyfit(log_n_vest, log_F_vest, 1)
                hurst_vest = hurst_fit_vest[0]
                intercept_vest = hurst_fit_vest[1]
            else:
                n_vest = np.array([])
                F_vest = np.array([])
                hurst_vest = float("nan")
                intercept_vest = float("nan")

            fractal_quantities[f"dfa_{key}"] = {
                "proprioception": {
                    "window_sizes": n_prop,
                    "fluctuations": F_prop,
                    "frequency_range_hz": (2.0, 20.0),
                    "hurst": hurst_prop,
                    "hurst_intercept": intercept_prop,
                },
                "vestibular": {
                    "window_sizes": n_vest,
                    "fluctuations": F_vest,
                    "frequency_range_hz": (0.1, 1.0),
                    "hurst": hurst_vest,
                    "hurst_intercept": intercept_vest,
                },
                "settings": {
                    "poly_order": self.poly_fit_order,
                    "log_base": self.logBase,
                },
            }

        self.logger.debug("Frequency-specific fractal analysis completed.")
        return fractal_quantities

    def _frequency_specific_fractal_ac(
        self,
        signals: Dict[str, np.ndarray],
        fs: float,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Frequency-specific DFA with automatic crossover estimation (Savitzky–Golay + KDE).

        Implements the approach described in the referenced paper:
        - Correct scale distortion for DFA using the order-dependent ratio r_d.
        - Compute the fluctuation function F(s) on a log-uniform grid of s.
        - Apply Savitzky–Golay differentiation across multiple window widths to obtain
          the first derivative dy/dx, where x = log_base(s) and y = log_base(F).
        - Aggregate the derivative distributions via KDE (triangular kernel),
          detect peaks in the averaged density, and take valley minima between peaks
          as derivative thresholds.
        - Map derivative thresholds back to crossover positions s_c in the log-domain.
        Returns per-signal dicts containing corrected window sizes, fluctuations, estimated
        crossovers and diagnostics.
        """

        self.logger.debug(
            "Starting frequency-specific fractal analysis (auto-crossover)."
        )

        def _dfa_distortion_ratio(order: int) -> float:
            # Tabulated constants from the paper (Table 1), approximated for DFAm.
            # For unsupported orders, fall back to nearest within [1,5].
            table = {1: 0.94, 2: 1.43, 3: 1.86, 4: 2.26, 5: 2.65}
            if order in table:
                return float(table[order])
            if order < 1:
                return table[1]
            if order > 5:
                return table[5]
            # Linear interpolate between nearest orders
            lo = max(k for k in table if k <= order)
            hi = min(k for k in table if k >= order)
            if lo == hi:
                return table[lo]
            t = (order - lo) / (hi - lo)
            return float((1 - t) * table[lo] + t * table[hi])

        fractal_quantities: Dict[str, Dict[str, Any]] = {}

        N = len(next(iter(signals.values())))
        size_min = max(10, int(self.poly_fit_order) + 2)
        size_max = int(np.floor(N / 4))
        windows = self._window_range(size_min, size_max, fs, 0.1, 20.0)

        for key, sig in signals.items():
            # 1) Compute F(s) and correct timescale distortion
            if windows.size > 0:
                min_w = int(windows.min())
                max_w = int(windows.max())
                log_fluct, log_scales = ff.dfa(
                    sig,
                    poly_order=self.poly_fit_order,
                    min_window=min_w,
                    max_window=max_w,
                    reverse_segments=True,
                    integrate=True,
                    log_base=self.logBase,
                )
                n_raw = self.logBase ** log_scales
                F_raw = self.logBase ** log_fluct 

                # Compute Hurst exponent
                log_n = np.log(n_raw) / np.log(self.logBase)
                log_F = np.log(F_raw) / np.log(self.logBase)
                hurst_fit = np.polyfit(log_n, log_F, 1)
                hurst = hurst_fit[0]
                intercept = hurst_fit[1]
            else:
                n_raw = np.array([])
                F_raw = np.array([])
                hurst = float("nan")
                intercept = float("nan")

            rd = _dfa_distortion_ratio(int(self.poly_fit_order))
            n_corr = np.asarray(n_raw, dtype=float) / rd
            F_vals = np.asarray(F_raw, dtype=float)

            # Ensure positive values
            mask = (n_corr > 0) & (F_vals > 0) & np.isfinite(F_vals)
            n_corr = n_corr[mask]
            F_vals = F_vals[mask]
            if n_corr.size < 8:
                self.logger.warning(
                    "DFA-AC '%s' has too few valid samples after correction; skipping peaks.",
                    key,
                )
                fractal_quantities[f"dfa_ac_{key}"] = {
                    "window_sizes": n_corr,
                    "fluctuations": F_vals,
                    "frequency_range_hz": (0.1, 20.0),
                    "hurst": hurst,
                    "hurst_intercept": intercept,
                    "settings": {
                        "poly_order": self.poly_fit_order,
                        "log_base": self.logBase,
                        "distortion_ratio": rd,
                    },
                    "crossovers": np.array([], dtype=float),
                }
                continue

            # 2) Re-sample onto an evenly spaced x-grid in log-domain
            x = np.log(n_corr) / np.log(self.logBase)
            y = np.log(F_vals) / np.log(self.logBase)
            M = max(64, min(512, int(len(x) * 8)))
            x_uniform = np.linspace(x.min(), x.max(), M)
            try:
                y_uniform = interp1d(x, y, kind="linear", fill_value="extrapolate")(
                    x_uniform
                )
            except Exception:
                y_uniform = np.interp(x_uniform, x, y)

            # 3) Savitzky–Golay differentiation across multiple widths
            dx = (x_uniform[1] - x_uniform[0]) if M > 1 else 1.0
            candidate_widths = [
                w for w in (7, 11, 15, 19, 23, 27) if w <= M and w >= 5 and w % 2 == 1
            ]
            d1_list: List[np.ndarray] = []
            for wl in candidate_widths:
                try:
                    d1 = savgol_filter(
                        y_uniform, window_length=wl, polyorder=3, deriv=1, delta=dx
                    )
                except ValueError:
                    continue
                if np.any(np.isfinite(d1)):
                    d1_list.append(d1)

            if not d1_list:
                self.logger.warning(
                    "DFA-AC '%s' could not compute SG derivatives; skipping.", key
                )
                continue

            # 4) KDE aggregation on derivative values (triangular kernel)
            d1_all = np.concatenate([d for d in d1_list])
            dmin, dmax = float(np.min(d1_all)), float(np.max(d1_all))
            grid = np.linspace(dmin, dmax, 400)

            pdfs = []
            for d1 in d1_list:
                vals = d1.reshape(-1, 1)
                sigma = float(np.std(d1, ddof=1))
                if not np.isfinite(sigma) or sigma <= 1e-12:
                    sigma = 0.1
                bandwidth = sigma * (len(d1) ** (-1 / 5))
                try:
                    kde = KernelDensity(kernel="linear", bandwidth=bandwidth)
                    kde.fit(vals)
                    pdf = np.exp(kde.score_samples(grid.reshape(-1, 1)))
                except Exception:
                    # Fallback: simple histogram smoothing
                    hist, edges = np.histogram(
                        d1, bins=50, range=(dmin, dmax), density=True
                    )
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    pdf = np.interp(grid, centers, hist)
                pdfs.append(pdf)

            avg_pdf = np.mean(np.stack(pdfs, axis=0), axis=0)

            # 5) Detect peaks and valley minima between the tallest peaks
            peak_idx, props = find_peaks(avg_pdf)
            thresholds: List[float] = []
            if peak_idx.size >= 2:
                # Select two most prominent peaks by height
                heights = avg_pdf[peak_idx]
                ranking = np.argsort(heights)[::-1]
                p1, p2 = peak_idx[ranking[0]], peak_idx[ranking[1]]
                if p1 > p2:
                    p1, p2 = p2, p1
                valley_slice = avg_pdf[p1 : p2 + 1]
                if valley_slice.size > 0:
                    v_local = int(np.argmin(valley_slice))
                    thresholds.append(float(grid[p1 + v_local]))
                # Optionally, if more peaks exist, check next most prominent pair for second crossover
                if peak_idx.size >= 3:
                    p3 = peak_idx[ranking[2]]
                    triple = sorted([p1, p2, p3])
                    # Choose the larger gap to define a second valley if sufficiently separated
                    gaps = np.diff(triple)
                    if gaps[0] > 5 and gaps[1] > 5:
                        # two valleys: between (triple[0], triple[1]) and (triple[1], triple[2])
                        for a, b in ((triple[0], triple[1]), (triple[1], triple[2])):
                            valley = avg_pdf[a : b + 1]
                            if valley.size:
                                idx_local = int(np.argmin(valley))
                                thresholds.append(float(grid[a + idx_local]))
            else:
                # Fallback: single threshold as median derivative
                thresholds.append(float(np.median(d1_all)))

            # 6) Map derivative thresholds back to x (log-scale) locations using median SG curve
            mid_idx = len(d1_list) // 2
            d1_med = d1_list[mid_idx]
            crossovers: List[float] = []
            for th in thresholds:
                idx = int(np.argmin(np.abs(d1_med - th)))
                x_c = float(x_uniform[idx])
                s_c = float(self.logBase**x_c)
                crossovers.append(s_c)

            # 7) Optional: segment-wise slopes around crossovers
            segments = []
            if crossovers:
                # Build indices in original corrected series closest to s_c
                idxs = [int(np.argmin(np.abs(n_corr - sc))) for sc in crossovers]
                idxs = sorted(set(idxs))
                bounds = [0] + idxs + [len(n_corr) - 1]
                for i in range(len(bounds) - 1):
                    lo, hi = bounds[i], bounds[i + 1]
                    if hi - lo + 1 < 4:
                        continue
                    xs = np.log(n_corr[lo : hi + 1]) / np.log(self.logBase)
                    ys = np.log(F_vals[lo : hi + 1]) / np.log(self.logBase)
                    coef = np.polyfit(xs, ys, 1)
                    segments.append(
                        {
                            "start_index": int(lo),
                            "end_index": int(hi),
                            "slope": float(coef[0]),
                            "intercept": float(coef[1]),
                        }
                    )

            # 8) Store results
            fractal_quantities[f"dfa_ac_{key}"] = {
                "window_sizes": n_corr,
                "fluctuations": F_vals,
                "frequency_range_hz": (0.1, 20.0),
                "hurst": hurst,
                "hurst_intercept": intercept,
                "crossovers": np.asarray(crossovers, dtype=float),
                "derivative_thresholds": np.asarray(thresholds, dtype=float),
                "kde_grid": grid,
                "kde_density": avg_pdf,
                "sg_window_lengths": np.array(candidate_widths, dtype=int),
                "segments": segments,
                "settings": {
                    "poly_order": self.poly_fit_order,
                    "log_base": self.logBase,
                    "distortion_ratio": rd,
                },
            }

        self.logger.debug(
            "Frequency-specific fractal analysis (auto-crossover) completed."
        )
        return fractal_quantities

    # ------------------------------------------------------------------
    # Oriented Fractal Scaling Analysis using FractalFoundry
    # ------------------------------------------------------------------

    def _ofsca(
        self,
        signals: Dict[str, np.ndarray],
        signal_pairs: List[Tuple[str, str]],
        n_angles: int,
        fs: float,
    ) -> Dict[str, Dict[str, Any]]:
        """Oriented Fractal Scaling Component Analysis using DDMA.

        For each pair of signals (X,Y), build oriented combinations
        X cos(theta) + Y sin(theta) over theta in [−dθ, …, π], then compute the
        fluctuation function F(s) using detrended moving‑average analysis (DDMA)
        over a physiologically relevant frequency range. We report per‑angle
        window sizes, fluctuations, and the local slope estimates (Hurst).
        """

        self.logger.debug("Starting oriented fractal analysis (full OFSCA, DDMA).")
        results: Dict[str, Dict[str, Any]] = {}

        d_theta = np.pi / float(n_angles)
        freq_range = (0.1, 20.0)  # Hz, as used elsewhere

        for sig_left, sig_right in signal_pairs:
            left = np.asarray(signals[sig_left], dtype=float)
            right = np.asarray(signals[sig_right], dtype=float)
            if left.shape != right.shape:
                L = min(len(left), len(right))
                left = left[:L]
                right = right[:L]

            # Compute DDMA
            N = len(left)
            min_window = max(
                7, int(np.floor(fs / freq_range[1])), int(self.poly_fit_order) + 2
            )
            max_window = int(np.ceil(fs / freq_range[0]))
            max_window = min(max_window, int(np.floor(N / 2)))
            if min_window >= max_window:
                min_window = max(7, max_window - 2)

            angles, log_fluct, log_scales = ff.ddma(
                left,
                right,
                poly_order=int(self.poly_fit_order),
                min_window=min_window,
                max_window=max_window,
                integrate=True,
                angle_count=int(n_angles + 1),
                log_base=self.logBase,
            )

            scales = self.logBase ** log_scales
            flucs = self.logBase ** log_fluct 

            if flucs.ndim == 1:
                flucs = flucs[np.newaxis, :]

            # Build list-of-arrays expected by plotting utilities
            window_sizes = [np.asarray(scales, dtype=float) for _ in range(len(angles))]
            fluctuations = [np.asarray(f, dtype=float) for f in flucs]

            # Local slopes per angle
            x = np.log(scales) / np.log(self.logBase)
            hurst = []
            hint = []
            for f in fluctuations:
                y = np.log(f) / np.log(self.logBase)
                coef = np.polyfit(x, y, 1)
                hurst.append(float(coef[0]))
                hint.append(float(coef[1]))

            hurst_array = np.asarray(hurst, dtype=float)
            intercept_array = np.asarray(hint, dtype=float)
            hurst_std = (
                float(np.nanstd(hurst_array)) if hurst_array.size else float("nan")
            )

            key = f"ofsca_full_{sig_left}_{sig_right}"
            results[key] = {
                "angles_rad": np.asarray(angles, dtype=float),
                "window_sizes": window_sizes,
                "fluctuations": fluctuations,
                "frequency_range_hz": freq_range,
                "hurst": hurst_array,
                "hurst_intercept": intercept_array,
                "hurst_std": hurst_std,
                "delta_theta": d_theta,
                # Principal orientations: extrema are orthogonal to component directions
                "principal": (
                    lambda H, ang: (
                        {}
                        if H.size == 0
                        else {
                            "theta_hat_min": float(ang[int(np.nanargmin(H))]),
                            "theta_hat_max": float(ang[int(np.nanargmax(H))]),
                            "theta_component_min": _orthogonal_angle(
                                float(ang[int(np.nanargmin(H))])
                            ),
                            "theta_component_max": _orthogonal_angle(
                                float(ang[int(np.nanargmax(H))])
                            ),
                            "hurst_min": float(np.nanmin(H)),
                            "hurst_max": float(np.nanmax(H)),
                        }
                    )
                )(hurst_array, np.asarray(angles, dtype=float)),
                "settings": {
                    "method": "DDMA",
                    "poly_order": self.poly_fit_order,
                    "log_base": self.logBase,
                },
            }

        self.logger.debug("Full OFSCA (DDMA) analysis completed.")
        return results

    def _process_fsofsca_results(self, fsofsca_quantities):
        results: Dict[str, Dict[str, Any]] = {}
        for key, dataset in fsofsca_quantities.items():
            angles = np.asarray(dataset.get("angles_rad", []))
            delta_theta = float(dataset.get("delta_theta", np.nan))

            summary: Dict[str, Any] = {"delta_theta": delta_theta}
            for band in ("global", "proprioception", "vestibular"):
                band_data = dataset.get(band)
                if not band_data:
                    continue

                hurst = np.asarray(band_data.get("hurst", []))
                hurst_intercept = np.asarray(band_data.get("hurst_intercept", []))

                if hurst.size == 0:
                    summary[band] = {}
                    continue

                idx_min = int(np.argmin(hurst))
                idx_max = int(np.argmax(hurst))
                theta_min = (
                    float(angles[idx_min]) if angles.size > idx_min else float("nan")
                )
                theta_max = (
                    float(angles[idx_max]) if angles.size > idx_max else float("nan")
                )

                # Fetch principal component orientations (orthogonal to extrema), if provided
                band_principal = (dataset.get("principal", {}) or {}).get(band, {})
                theta_comp_min = band_principal.get("theta_component_min")
                theta_comp_max = band_principal.get("theta_component_max")
                theta_comp_min_f = (
                    float(theta_comp_min)
                    if theta_comp_min is not None
                    else float("nan")
                )
                theta_comp_max_f = (
                    float(theta_comp_max)
                    if theta_comp_max is not None
                    else float("nan")
                )
                delta_theta_component = (
                    theta_comp_max_f - theta_comp_min_f
                    if np.isfinite(theta_comp_max_f) and np.isfinite(theta_comp_min_f)
                    else float("nan")
                )

                summary[band] = {
                    "hurst_min": float(hurst[idx_min]),
                    "hurst_max": float(hurst[idx_max]),
                    "theta_at_min_rad": theta_min,
                    "theta_at_max_rad": theta_max,
                    "theta_component_min_rad": theta_comp_min_f,
                    "theta_component_max_rad": theta_comp_max_f,
                    "delta_theta_component_rad": float(delta_theta_component),
                    "hurst_intercept_min": (
                        float(np.min(hurst_intercept))
                        if hurst_intercept.size
                        else float("nan")
                    ),
                    "hurst_intercept_max": (
                        float(np.max(hurst_intercept))
                        if hurst_intercept.size
                        else float("nan")
                    ),
                    "frequency_range_hz": band_data.get("frequency_range_hz"),
                }

                std_val = band_data.get("hurst_std")
                if std_val is not None:
                    summary[band]["hurst_std"] = float(std_val)

            results[key] = summary

        return results

    def _frequency_specific_ofsca(
        self,
        signals: Dict[str, np.ndarray],
        signal_pairs: List[Tuple[str, str]],
        n_angles: int,
        fs: float,
    ) -> Dict[str, Dict[str, Any]]:
        self.logger.debug(
            "Starting frequency-specific oriented fractal analysis (DDMA)."
        )
        results: Dict[str, Dict[str, Any]] = {}

        freq_ranges = {
            "global": (0.1, 20.0),
            "proprioception": (2.0, 20.0),
            "vestibular": (0.1, 1.0),
        }

        d_theta = np.pi / float(n_angles)

        for sig_left, sig_right in signal_pairs:
            left = np.asarray(signals[sig_left], dtype=float)
            right = np.asarray(signals[sig_right], dtype=float)
            if left.shape != right.shape:
                L = min(len(left), len(right))
                left = left[:L]
                right = right[:L]

            N = len(left)
            min_window = max(
                7,
                int(np.floor(fs / freq_ranges["global"][1])),
                int(self.poly_fit_order) + 2,
            )
            max_window = int(np.ceil(fs / freq_ranges["global"][0]))
            max_window = min(max_window, int(np.floor(N / 2)))
            if min_window >= max_window:
                min_window = max(7, max_window - 2)

            angles, log_fluct, log_scales = ff.ddma(
                left,
                right,
                poly_order=int(self.poly_fit_order),
                min_window=min_window,
                max_window=max_window,
                integrate=True,
                angle_count=int(n_angles + 1),
                log_base=self.logBase,
            )

            scales = self.logBase ** log_scales
            flucs = self.logBase ** log_fluct 

            if flucs.ndim == 1:
                flucs = flucs[np.newaxis, :]

            # Slice scales into the three bands and compute per-angle slopes
            band_payloads = {}
            for band, (f_min, f_max) in freq_ranges.items():
                s_min = int(np.floor(fs / f_max))
                s_max = int(np.ceil(fs / f_min))
                mask = (scales >= s_min) & (scales <= s_max)
                if not np.any(mask):
                    band_payloads[band] = {
                        "window_sizes": [],
                        "fluctuations": [],
                        "hurst": np.array([], dtype=float),
                        "hurst_intercept": np.array([], dtype=float),
                        "hurst_std": float("nan"),
                        "frequency_range_hz": (f_min, f_max),
                    }
                    continue

                n_band = np.asarray(scales[mask], dtype=float)
                x = np.log(n_band) / np.log(self.logBase)
                per_angle_windows: List[np.ndarray] = []
                per_angle_flucs: List[np.ndarray] = []
                hurst_vals: List[float] = []
                intercept_vals: List[float] = []
                for a in range(flucs.shape[0]):
                    F_row = np.asarray(flucs[a, mask], dtype=float)
                    per_angle_windows.append(n_band)
                    per_angle_flucs.append(F_row)
                    if np.count_nonzero(np.isfinite(F_row)) >= 2:
                        y = np.log(F_row) / np.log(self.logBase)
                        coef = np.polyfit(x, y, 1)
                        hurst_vals.append(float(coef[0]))
                        intercept_vals.append(float(coef[1]))
                    else:
                        hurst_vals.append(float("nan"))
                        intercept_vals.append(float("nan"))

                h_arr = np.asarray(hurst_vals, dtype=float)
                c_arr = np.asarray(intercept_vals, dtype=float)
                band_payloads[band] = {
                    "window_sizes": per_angle_windows,
                    "fluctuations": per_angle_flucs,
                    "hurst": h_arr,
                    "hurst_intercept": c_arr,
                    "hurst_std": (
                        float(np.nanstd(h_arr)) if h_arr.size else float("nan")
                    ),
                    "frequency_range_hz": (f_min, f_max),
                }

            results[f"fsofsca_{sig_left}_{sig_right}"] = {
                "angles_rad": np.asarray(angles, dtype=float),
                "delta_theta": d_theta,
                "settings": {
                    "poly_order": self.poly_fit_order,
                    "log_base": self.logBase,
                },
                **band_payloads,
                "principal": {
                    band: (
                        lambda h, ang: (
                            {}
                            if np.asarray(h).size == 0
                            else {
                                "theta_hat_min": float(ang[int(np.nanargmin(h))]),
                                "theta_hat_max": float(ang[int(np.nanargmax(h))]),
                                "theta_component_min": _orthogonal_angle(
                                    float(ang[int(np.nanargmin(h))])
                                ),
                                "theta_component_max": _orthogonal_angle(
                                    float(ang[int(np.nanargmax(h))])
                                ),
                                "hurst_min": float(np.nanmin(h)),
                                "hurst_max": float(np.nanmax(h)),
                            }
                        )
                    )(
                        band_payloads[band].get("hurst", np.array([])),
                        np.asarray(angles, dtype=float),
                    )
                    for band in ("global", "proprioception", "vestibular")
                    if band in band_payloads
                },
            }

        self.logger.debug(
            "Frequency-specific oriented fractal analysis (DDMA) completed."
        )
        return results

    def _frequency_specific_ofsca_ac(
        self,
        signals: Dict[str, np.ndarray],
        signal_pairs: List[Tuple[str, str]],
        n_angles: int,
        fs: float,
        n_domains: int = 3,
        domain_ranges_ms: Optional[List[Tuple[float, float]]] = None,
        boundary_pad_ms: float = 10.0,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Frequency-specific Oriented Fractal Scaling Analysis with automatic crossover detection,
        constrained by physiology-informed domain latencies.

        domain_ranges_ms: list of (t_min_ms, t_max_ms) for each scaling domain.
        Example (default when n_domains==3):
            [(20.0, 50.0), (50.0, 100.0), (100.0, 300.0)]
            --> Short-latency stretch reflex (spinal/brainstem): ~20–50 ms
            --> Long-latency/transcortical reflex: ~50–100 ms
            --> Voluntary & anticipatory control (incl. APAs; visual feedback): ≥100–300 ms

        Crossovers (boundaries) are between domain 1-2 and 2-3.
        Allowed boundary windows are computed as intersections of adjacent domains; if an
        intersection degenerates (e.g., [15,15]), it is expanded by ±boundary_pad_ms.
        """

        import numpy as np
        from typing import Any, Dict, List, Optional, Tuple
        from scipy.interpolate import interp1d
        from scipy.signal import savgol_filter
        from sklearn.neighbors import KernelDensity
        from scipy.signal import find_peaks

        self.logger.debug("Starting FS-OFSCA with auto crossovers (DDMA, constrained).")
        assert n_domains >= 1, "n_domains must be >= 1"
        n_cross = max(0, int(n_domains) - 1)
        results: Dict[str, Dict[str, Any]] = {}
        d_theta = np.pi / float(n_angles)

        # Window/band definition driven by domain_ranges_ms (latency in ms),
        # We retain a "global" band spanning the union of all domains, and add
        # per-domain bands (domain1, domain2, ...).

        # ---------- boundary windows (ms) from domain ranges ----------
        def _default_domains_ms(nd: int) -> Optional[List[Tuple[float, float]]]:
            """
            Default physiological domains for n_domains=3:

                --> Short-latency stretch reflex (spinal/brainstem): ~20–50 ms
                --> Long-latency/transcortical reflex: ~50–100 ms
                --> Voluntary & anticipatory control (incl. APAs; visual feedback): ≥100–300 ms
            """
            if nd == 3:
                return [(0.01, 50.0), (50.0, 100.0), (100.0, 200000.0)]
            return None  # otherwise no prior; purely data-driven

        def _derive_boundary_windows_ms(
            domains_ms: List[Tuple[float, float]], pad_ms: float, n_cross: int
        ) -> List[Tuple[float, float]]:
            """
            For J domains, return J-1 boundary windows as intersections of adjacent domains.
            If intersection is degenerate (zero width), expand ±pad_ms around the shared edge.
            """
            out: List[Tuple[float, float]] = []
            for j in range(n_cross):
                a0, a1 = domains_ms[j]
                b0, b1 = domains_ms[j + 1]
                lo = max(a0, b0)
                hi = min(a1, b1)
                if (
                    hi <= lo
                ):  # degenerate or disjoint => expand around the touching point
                    # Choose center near the "edge" between them:
                    # prefer the shared edge if touching, else midpoint of the gap
                    if abs(a1 - b0) < 1e-9:
                        c = a1  # touching at this edge
                    else:
                        c = 0.5 * (a1 + b0)  # midpoint
                    lo = max(0.0, c - pad_ms)
                    hi = c + pad_ms
                out.append((float(lo), float(hi)))
            return out

        if domain_ranges_ms is None:
            domain_ranges_ms = _default_domains_ms(n_domains)
        if (domain_ranges_ms is not None) and (len(domain_ranges_ms) >= n_domains):
            boundary_windows_ms = _derive_boundary_windows_ms(
                domain_ranges_ms, boundary_pad_ms, n_cross
            )
        else:
            # No priors → unconstrained (empty list means "no constraint")
            boundary_windows_ms = []

        # ---------- helper: constrained crossover detection for one angle ----------
        def _auto_crossovers_one_angle(
            n_vec: np.ndarray,
            F_vec: np.ndarray,
            log_base: float,
            n_cross_local: int,
            allowed_windows_s: Optional[List[Optional[Tuple[float, float]]]] = None,
        ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], List[Dict[str, Any]]]:
            """
            Estimate crossovers for one angle on [n_vec, F_vec], honoring allowed windows
            for each boundary in samples (s). allowed_windows_s may contain None entries
            to indicate "no constraint" for that specific boundary.
            """
            n = np.asarray(n_vec, dtype=float)
            F = np.asarray(F_vec, dtype=float)
            mask = (n > 0) & (F > 0) & np.isfinite(F)
            n = n[mask]
            F = F[mask]

            if n.size < 8 or n_cross_local == 0:
                return (
                    np.array([], float),
                    np.array([], float),
                    {
                        "kde_grid": np.array([], float),
                        "kde_density": np.array([], float),
                        "sg_window_lengths": np.array([], int),
                    },
                    [],
                )

            # Uniform log-grid
            x = np.log(n) / np.log(log_base)
            y = np.log(F) / np.log(log_base)
            order = np.argsort(x)
            x = x[order]
            y = y[order]

            M = max(64, min(512, int(len(x) * 8)))
            x_uniform = np.linspace(x.min(), x.max(), M)
            try:
                y_uniform = interp1d(x, y, kind="linear", fill_value="extrapolate")(
                    x_uniform
                )
            except Exception:
                y_uniform = np.interp(x_uniform, x, y)

            dx = (x_uniform[1] - x_uniform[0]) if M > 1 else 1.0
            candidate_widths = [
                w for w in (7, 11, 15, 19, 23, 27) if w <= M and w >= 5 and w % 2 == 1
            ]
            d1_list: List[np.ndarray] = []
            for wl in candidate_widths:
                try:
                    d1 = savgol_filter(
                        y_uniform, window_length=wl, polyorder=3, deriv=1, delta=dx
                    )
                except ValueError:
                    continue
                if np.any(np.isfinite(d1)):
                    d1_list.append(d1)

            if not d1_list:
                return (
                    np.array([], float),
                    np.array([], float),
                    {
                        "kde_grid": np.array([], float),
                        "kde_density": np.array([], float),
                        "sg_window_lengths": np.array(candidate_widths, int),
                    },
                    [],
                )

            d1_all = np.concatenate([d for d in d1_list])
            dmin, dmax = float(np.min(d1_all)), float(np.max(d1_all))
            grid = np.linspace(dmin, dmax, 400)

            # KDE over derivatives
            pdfs = []
            for d1 in d1_list:
                vals = d1.reshape(-1, 1)
                sigma = float(np.std(d1, ddof=1))
                sigma = 0.1 if (not np.isfinite(sigma) or sigma <= 1e-12) else sigma
                bandwidth = sigma * (len(d1) ** (-1 / 5))
                try:
                    kde = KernelDensity(kernel="linear", bandwidth=bandwidth).fit(vals)
                    pdf = np.exp(kde.score_samples(grid.reshape(-1, 1)))
                except Exception:
                    hist, edges = np.histogram(
                        d1, bins=50, range=(dmin, dmax), density=True
                    )
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    pdf = np.interp(grid, centers, hist)
                pdfs.append(pdf)
            avg_pdf = np.mean(np.stack(pdfs, axis=0), axis=0)

            # Choose K peaks → K-1 valley thresholds
            thresholds: List[float] = []
            if n_cross_local > 0:
                peak_idx, _ = find_peaks(avg_pdf)
                if peak_idx.size >= max(1, n_domains):
                    heights = avg_pdf[peak_idx]
                    top = np.argsort(heights)[::-1][:n_domains]
                    sel = np.sort(peak_idx[top])
                    for i in range(len(sel) - 1):
                        a, b = sel[i], sel[i + 1]
                        valley = avg_pdf[a : b + 1]
                        if valley.size:
                            j = int(np.argmin(valley))
                            thresholds.append(float(grid[a + j]))

            # Fallbacks
            if len(thresholds) < n_cross_local:
                thresholds = []
                try:
                    from sklearn.cluster import KMeans

                    km = KMeans(n_clusters=n_domains, n_init=10, random_state=0).fit(
                        d1_all.reshape(-1, 1)
                    )
                    centers = np.sort(km.cluster_centers_.flatten())
                    for i in range(len(centers) - 1):
                        thresholds.append(float(0.5 * (centers[i] + centers[i + 1])))
                except Exception:
                    qs = np.linspace(0, 1, n_domains + 1)[1:-1]
                    thresholds = [float(t) for t in np.quantile(d1_all, qs)]
            thresholds = thresholds[:n_cross_local]

            # Map thresholds → crossover scales with constraints
            s_uniform = log_base**x_uniform
            mid_idx = len(d1_list) // 2
            d1_med = d1_list[mid_idx]

            crossovers: List[float] = []
            for j, th in enumerate(thresholds):
                # index of derivative closest to threshold
                if (
                    allowed_windows_s
                    and j < len(allowed_windows_s)
                    and allowed_windows_s[j] is not None
                ):
                    lo_s, hi_s = allowed_windows_s[j]
                    # restrict to allowed window (clipped to available grid range)
                    mask_allowed = (s_uniform >= lo_s) & (s_uniform <= hi_s)
                    if np.any(mask_allowed):
                        idx_rel = np.argmin(np.abs(d1_med[mask_allowed] - th))
                        idx = int(np.flatnonzero(mask_allowed)[idx_rel])
                    else:
                        # If the allowed window is outside the grid, pick nearest grid point to the window
                        target = np.clip(
                            0.5 * (lo_s + hi_s), s_uniform.min(), s_uniform.max()
                        )
                        idx = int(np.argmin(np.abs(s_uniform - target)))
                else:
                    # unconstrained for this boundary
                    idx = int(np.argmin(np.abs(d1_med - th)))

                x_c = float(x_uniform[idx])
                s_c = float(log_base**x_c)
                crossovers.append(s_c)

            # Ensure we output exactly n_cross entries; if fewer (e.g., thresholds shorter),
            # fill missing by geometric mean within allowed windows when available.
            while len(crossovers) < n_cross_local:
                if (
                    allowed_windows_s
                    and len(allowed_windows_s) > len(crossovers)
                    and allowed_windows_s[len(crossovers)]
                ):
                    lo_s, hi_s = allowed_windows_s[len(crossovers)]
                    crossovers.append(float(np.sqrt(lo_s * hi_s)))
                else:
                    # fallback: mid-scale
                    crossovers.append(float(np.sqrt(s_uniform.min() * s_uniform.max())))
            crossovers = crossovers[:n_cross_local]

            # Segment-wise fits over constrained boundaries (on masked series)
            segments: List[Dict[str, Any]] = []
            if crossovers:
                idxs = [int(np.argmin(np.abs(n - sc))) for sc in crossovers]
                idxs = sorted(set(idxs))
                bounds = [0] + idxs + [len(n) - 1]
                for i in range(len(bounds) - 1):
                    lo, hi = bounds[i], bounds[i + 1]
                    if hi - lo + 1 < 4:
                        continue
                    xs = np.log(n[lo : hi + 1]) / np.log(log_base)
                    ys = np.log(F[lo : hi + 1]) / np.log(log_base)
                    coef = np.polyfit(xs, ys, 1)
                    segments.append(
                        {
                            "start_index": int(lo),
                            "end_index": int(hi),
                            "slope": float(coef[0]),
                            "intercept": float(coef[1]),
                        }
                    )

            diag = {
                "kde_grid": grid,
                "kde_density": avg_pdf,
                "sg_window_lengths": np.array(candidate_widths, dtype=int),
            }
            return (
                np.asarray(crossovers, float),
                np.asarray(thresholds, float),
                diag,
                segments,
            )

        # ---------- main loop ----------
        for sig_left, sig_right in signal_pairs:
            left = np.asarray(signals[sig_left], dtype=float)
            right = np.asarray(signals[sig_right], dtype=float)
            if left.shape != right.shape:
                L = min(len(left), len(right))
                left = left[:L]
                right = right[:L]

            # DDMA over the global range derived from domain latencies (ms)
            N = len(left)
            if domain_ranges_ms and len(domain_ranges_ms) > 0:
                # Convert ms → samples; global span = [min(t_min), max(t_max)] across domains
                tmins = [float(a) for (a, _b) in domain_ranges_ms]
                tmaxs = [float(b) for (_a, b) in domain_ranges_ms]
                tmin_ms = max(0.0, float(np.nanmin(tmins)))
                tmax_ms = float(np.nanmax(tmaxs))
                s_min_global = int(np.floor(fs * (tmin_ms / 1000.0)))
                s_max_global = int(np.ceil(fs * (tmax_ms / 1000.0)))
            else:
                # Fallback: broad, data-driven windowing if no domain prior provided
                s_min_global = 7
                s_max_global = int(np.floor(N / 2))

            min_window = max(7, s_min_global, int(self.poly_fit_order) + 2)
            max_window = min(s_max_global, int(np.floor(N / 2)))
            if min_window >= max_window:
                # ensure a valid range
                max_window = max(min_window + 2, max_window)
                if min_window >= max_window:
                    min_window = max(7, max_window - 2)

            angles, log_fluct, log_scales = ff.ddma(
                left,
                right,
                poly_order=int(self.poly_fit_order),
                min_window=min_window,
                max_window=max_window,
                integrate=True,
                angle_count=int(n_angles + 1),
                log_base=self.logBase,
            )

            scales = self.logBase ** log_scales
            flucs = self.logBase ** log_fluct 

            if flucs.ndim == 1:
                flucs = flucs[np.newaxis, :]

            band_payloads: Dict[str, Dict[str, Any]] = {}

            # Define bands from domains (in samples)
            bands_sample_ranges: Dict[str, Tuple[float, float]] = {}
            if domain_ranges_ms and len(domain_ranges_ms) > 0:
                # Global band = union across all domains
                tmins = [float(a) for (a, _b) in domain_ranges_ms]
                tmaxs = [float(b) for (_a, b) in domain_ranges_ms]
                tmin_ms = max(0.0, float(np.nanmin(tmins)))
                tmax_ms = float(np.nanmax(tmaxs))
                bands_sample_ranges["global"] = (
                    fs * (tmin_ms / 1000.0),
                    fs * (tmax_ms / 1000.0),
                )
                # Per-domain bands
                for j, (a_ms, b_ms) in enumerate(domain_ranges_ms):
                    bands_sample_ranges[f"domain{j+1}"] = (
                        fs * (float(a_ms) / 1000.0),
                        fs * (float(b_ms) / 1000.0),
                    )
            else:
                # Only a global band over computed scales
                if len(scales) > 0:
                    bands_sample_ranges["global"] = (
                        float(scales.min()),
                        float(scales.max()),
                    )

            for band, (s_min, s_max) in bands_sample_ranges.items():
                # Mask scales to band range
                mask = (scales >= s_min) & (scales <= s_max)

                if not np.any(mask):
                    band_payloads[band] = {
                        "window_sizes": [],
                        "fluctuations": [],
                        "hurst": np.array([], dtype=float),
                        "hurst_intercept": np.array([], dtype=float),
                        "hurst_std": float("nan"),
                        "latency_range_ms": None,
                        "crossovers": [],
                        "derivative_thresholds": [],
                        "diagnostics_per_angle": [],
                        "segments_per_angle": [],
                        "boundary_windows_ms": boundary_windows_ms,  # for transparency
                        "boundary_windows_samples": [],
                    }
                    continue

                n_band = np.asarray(scales[mask], dtype=float)
                x_band = np.log(n_band) / np.log(self.logBase)

                # Convert allowed boundary windows (ms) to samples for THIS band, and clip to band range
                boundary_windows_samples: List[Optional[Tuple[float, float]]] = []
                if boundary_windows_ms and n_cross > 0:
                    band_lo, band_hi = float(n_band.min()), float(n_band.max())
                    for t_lo_ms, t_hi_ms in boundary_windows_ms[:n_cross]:
                        lo_s = fs * (float(t_lo_ms) / 1000.0)
                        hi_s = fs * (float(t_hi_ms) / 1000.0)
                        # clip to band range; keep original if clipping annihilates window
                        lo_s_clip = max(band_lo, float(lo_s))
                        hi_s_clip = min(band_hi, float(hi_s))
                        if hi_s_clip - lo_s_clip > 1e-9:
                            boundary_windows_samples.append((lo_s_clip, hi_s_clip))
                        else:
                            boundary_windows_samples.append((float(lo_s), float(hi_s)))
                else:
                    boundary_windows_samples = [None] * n_cross

                per_angle_windows: List[np.ndarray] = []
                per_angle_flucs: List[np.ndarray] = []
                hurst_vals: List[float] = []
                intercept_vals: List[float] = []

                cross_list: List[np.ndarray] = []
                thr_list: List[np.ndarray] = []
                diag_list: List[Dict[str, Any]] = []
                segs_list: List[List[Dict[str, Any]]] = []

                for a in range(flucs.shape[0]):
                    F_row = np.asarray(flucs[a, mask], dtype=float)
                    per_angle_windows.append(n_band)
                    per_angle_flucs.append(F_row)

                    if np.count_nonzero(np.isfinite(F_row)) >= 2:
                        y_band = np.log(F_row) / np.log(self.logBase)
                        coef = np.polyfit(x_band, y_band, 1)
                        hurst_vals.append(float(coef[0]))
                        intercept_vals.append(float(coef[1]))
                    else:
                        hurst_vals.append(float("nan"))
                        intercept_vals.append(float("nan"))

                    # Constrained auto crossovers only make sense for the global band
                    if band == "global":
                        cross_s, thr_d, diag, segments = _auto_crossovers_one_angle(
                            n_band,
                            F_row,
                            self.logBase,
                            n_cross,
                            boundary_windows_samples,
                        )
                    else:
                        cross_s, thr_d, diag, segments = (
                            np.asarray([], float),
                            np.asarray([], float),
                            {
                                "kde_grid": np.asarray([], float),
                                "kde_density": np.asarray([], float),
                                "sg_window_lengths": np.asarray([], int),
                            },
                            [],
                        )

                    cross_list.append(cross_s)
                    thr_list.append(thr_d)
                    diag_list.append(diag)
                    segs_list.append(segments)

                h_arr = np.asarray(hurst_vals, dtype=float)
                c_arr = np.asarray(intercept_vals, dtype=float)

                # Record original latency range for transparency if available
                lat_ms = None
                if band == "global" and domain_ranges_ms and len(domain_ranges_ms) > 0:
                    lat_ms = (float(tmin_ms), float(tmax_ms))
                elif band.startswith("domain"):
                    try:
                        idx = int(band.replace("domain", "")) - 1
                        if 0 <= idx < len(domain_ranges_ms or []):
                            lat_ms = (
                                float(domain_ranges_ms[idx][0]),
                                float(domain_ranges_ms[idx][1]),
                            )
                    except Exception:
                        lat_ms = None

                band_payloads[band] = {
                    "window_sizes": per_angle_windows,
                    "fluctuations": per_angle_flucs,
                    "hurst": h_arr,
                    "hurst_intercept": c_arr,
                    "hurst_std": (
                        float(np.nanstd(h_arr)) if h_arr.size else float("nan")
                    ),
                    "latency_range_ms": lat_ms,
                    "crossovers": cross_list,
                    "derivative_thresholds": thr_list,
                    "diagnostics_per_angle": diag_list,
                    "segments_per_angle": segs_list,
                    "boundary_windows_ms": boundary_windows_ms,
                    "boundary_windows_samples": boundary_windows_samples,
                }

            def _principal_from_band(h, ang):
                H = np.asarray(h, dtype=float)
                if H.size == 0:
                    return {}
                return {
                    "theta_hat_min": float(ang[int(np.nanargmin(H))]),
                    "theta_hat_max": float(ang[int(np.nanargmax(H))]),
                    "theta_component_min": _orthogonal_angle(
                        float(ang[int(np.nanargmin(H))])
                    ),
                    "theta_component_max": _orthogonal_angle(
                        float(ang[int(np.nanargmax(H))])
                    ),
                    "hurst_min": float(np.nanmin(H)),
                    "hurst_max": float(np.nanmax(H)),
                }

            key = f"fsofsca_ac_{sig_left}_{sig_right}"
            ang_arr = np.asarray(angles, dtype=float)
            results[key] = {
                "angles_rad": ang_arr,
                "delta_theta": d_theta,
                "settings": {
                    "method": "DDMA",
                    "poly_order": self.poly_fit_order,
                    "log_base": self.logBase,
                    "n_domains": int(n_domains),
                    "domain_ranges_ms": domain_ranges_ms,
                    "boundary_pad_ms": float(boundary_pad_ms),
                },
                **band_payloads,
                "principal": {
                    "global": _principal_from_band(
                        band_payloads.get("global", {}).get("hurst", []), ang_arr
                    )
                },
            }

        self.logger.debug(
            "FS-OFSCA with auto crossovers (DDMA, constrained) completed."
        )
        return results

    ####################################################################################################
    #############################        Higuchi Fractal Dimension       ###############################
    ####################################################################################################

    def _higuchi_fractal_dimension(self, signals, k_max=5):
        """
        Measure the fractal dimension of the set of points (t, f(t)) forming
        the graph of a function f defined on the unit interval.

        Args:
            signals (Dict[str, np.ndarray]): Dictionary containing the signals.
            k_max (int): Maximum interval time.
        Returns:
            Dict[str, Tuple[float]]: Dictionary containing the fractal scaling exponent.
        """
        fractal_quantities: Dict[str, Dict[str, float]] = {}
        for key, sig in signals.items():
            signal = np.asarray(sig)

            petrosian = float(ant.petrosian_fd(signal))
            katz = float(ant.katz_fd(signal))
            higuchi = float(ant.higuchi_fd(signal))
            dfa = float(ant.detrended_fluctuation(signal))

            fractal_quantities[f"dim_{key}"] = {
                "petrosian": petrosian,
                "katz": katz,
                "higuchi": higuchi,
                "dfa": dfa,
            }

        return fractal_quantities

    def _mse_analysis(
        self,
        signals: Dict[str, np.ndarray],
        m: int = 2,
        r_factor: float = 0.15,
        scale_max: int = 20,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Implementation of the MultiScale Entropy (MSE)
        following https://link.springer.com/content/pdf/10.1186/s40101-018-0187-5.pdf
        MSE can be used to quantify complexity in widely varying timescales.
        Whether greater MSE values mean higher complexity, greater physiological
        complexity indicates a greater degree of adaptability to the external environment or vice versa.

        Args:
            signals (Dict[str, np.ndarray]): Dict of input signals.
            m (int): Embedding dimension for sample entropy.
            r_factor (float): Tolerance for similarity: typically 0.1 to 0.25 times the standard deviation of the time series
            scale_max (int): Maximum scale factor for the analysis.

        Returns:
            np.ndarray: MultiScale Entropy values for each scale factor.
        """
        self.logger.debug("Starting MultiScale Entropy (MSE) analysis.")

        mse_quantities: Dict[str, Dict[str, Any]] = {}
        for key, sig in signals.items():
            signal = np.asarray(sig)

            std_signal = np.std(signal)
            r = r_factor * std_signal

            scales = np.arange(1, scale_max + 1)
            mse_values = np.zeros(len(scales))

            for idx, tau in enumerate(scales):
                cg_length = signal.shape[0] // tau
                cg_signal = np.mean(signal[: cg_length * tau].reshape(-1, tau), axis=1)

                sampen = ent.sample_entropy(cg_signal, m, r)
                mse_values[idx] = sampen[-1]

            mse_quantities[f"mse_{key}"] = {
                "scales": scales,
                "values": mse_values,
                "settings": {
                    "m": m,
                    "r_factor": r_factor,
                    "scale_max": scale_max,
                },
            }

        self.logger.debug("MultiScale Entropy (MSE) analysis completed.")

        return mse_quantities

    def _entropy_analysis(self, signals):
        self.logger.debug("Starting MultiScale Entropy (MSE) analysis.")

        mse_quantities: Dict[str, Dict[str, Any]] = {}
        for key, sig in signals.items():
            signal = np.asarray(sig)

            perm = float(ant.perm_entropy(signal, normalize=True))
            spec = float(
                ant.spectral_entropy(signal, sf=100, method="welch", normalize=True)
            )
            sing = float(ant.svd_entropy(signal, normalize=True))
            appr = float(ant.app_entropy(signal))
            sampl = np.asarray(ant.sample_entropy(signal), dtype=float)
            hjorth_mobility, hjorth_complexity = ant.hjorth_params(signal)
            zc = int(ant.num_zerocross(signal))
            lemp = float(ant.lziv_complexity("01111000011001", normalize=True))

            mse_quantities[f"ent_{key}"] = {
                "permutation": perm,
                "spectral": spec,
                "svd": sing,
                "approximate": appr,
                "sample": sampl,
                "hjorth": {
                    "mobility": float(hjorth_mobility),
                    "complexity": float(hjorth_complexity),
                },
                "zero_crossings": zc,
                "lziv_complexity": lemp,
            }

        self.logger.debug("MultiScale Entropy (MSE) analysis completed.")

        return mse_quantities
