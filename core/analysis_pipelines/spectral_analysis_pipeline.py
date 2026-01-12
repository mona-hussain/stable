#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

from core.analysis_pipelines.analysis_pipeline import AnalysisPipeline
from typing import Any, Dict, List, Tuple
import pandas as pd
import logging
import numpy as np
import pandas as pd
from scipy import integrate, signal
import os

from core.utils.plot_utils import *
from core.utils.io_utils import save_json


class SpectralAnalysisPipeline(AnalysisPipeline):
    """
    Spectral analysis pipeline of Stable.
    """

    def __init__(self, config) -> None:
        """
        Initialize the spectral analysis pipeline.
        """
        self.logger = logging.getLogger(__name__)
        spectral_config = config["spectral_analysis"]
        self.analyses = spectral_config.get("activated_pipelines", [])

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

        if "psd" in self.analyses or "all" in self.analyses:
            # Compute Power Spectral Density analysis
            psd_quantities = self._psd_analysis(
                signals,
                fs,
                window="hann",
            )
        else:
            psd_quantities = {}

        if "fourier" in self.analyses or "all" in self.analyses:
            fourier_quantities = self._fourier_analysis(
                signals, fs, window="hann", apply_window=True
            )
        else:
            fourier_quantities = {}

        # Persist spectral results to JSON (always, if any results)
        if ("psd" in self.analyses or "all" in self.analyses) and psd_quantities:
            psd_directory = os.path.join(
                output_directory, "spectral_analysis", "psd_analysis"
            )
            os.makedirs(psd_directory, exist_ok=True)
            save_json(psd_quantities, os.path.join(psd_directory, "psd_results.json"))

        if ("fourier" in self.analyses or "all" in self.analyses) and fourier_quantities:
            fourier_directory = os.path.join(
                output_directory, "spectral_analysis", "fourier_analysis"
            )
            os.makedirs(fourier_directory, exist_ok=True)
            save_json(
                fourier_quantities,
                os.path.join(fourier_directory, "fourier_results.json"),
            )

        if generate_plots:
            if "psd" in self.analyses or "all" in self.analyses:
                psd_directory = os.path.join(
                    output_directory, "spectral_analysis", "psd_analysis"
                )
                os.makedirs(psd_directory, exist_ok=True)
                plot_psd_results(
                    psd_quantities,
                    psd_directory,
                )

            if "fourier" in self.analyses or "all" in self.analyses:
                fourier_directory = os.path.join(
                    output_directory, "spectral_analysis", "fourier_analysis"
                )
                os.makedirs(fourier_directory, exist_ok=True)
                plot_fourier_results(
                    fourier_quantities,
                    fourier_directory,
                )

        if generate_video:
            pass
        
        return {
            **psd_quantities,
            **fourier_quantities,
        }

    ####################################################################################################
    #############################     Harmoninc Analysis Functions     #################################
    ####################################################################################################

    def _psd_analysis(
        self,
        signals: Dict[str, np.ndarray],
        fs: float = 1.0,
        window: str = "hanning",
        nperseg: int = None,
        noverlap: int = None,
        nfft: int = None,
        detrend: str = "constant",
    ) -> Dict[str, Dict]:
        """
        Estimate power spectral density using Welch's method.

        Args:
            signals (Dict[str, np.ndarray]): Dict of input signals.
            fs (float): Sampling frequency.
            window (str): Desired window to use.
            nperseg (int): Length of each segment.
            noverlap (int): Number of points to overlap between segments.
            nfft (int): Length of the FFT used.
            detrend (str): Specifies how to detrend each segment.

        Returns:
            Dict[str, Dict]: Frequency percentiles, mean power frequency, frequency of max power, total power, frequencies, PSD values.
        """
        self.logger.debug("Starting Power Spectral Density (PSD) analysis.")

        psd_quantities = {}
        for key, sig in signals.items():
            if not nperseg:
                nperseg = int(np.ceil(len(sig) / 2))
            f, P = signal.welch(sig, fs, window, nperseg, noverlap, nfft, detrend)
            area = integrate.cumulative_trapezoid(P, f, initial=0)
            p_total = area[-1]
            mpf = integrate.trapezoid(f * P, f) / p_total  # Mean power frequency
            fmax = f[np.argmax(P)]
            area = 100 * area / p_total

            # Frequency percentiles
            inds = [0]
            for i in range(1, 101):
                inds.append(np.argmax(area[inds[-1] :] >= i) + inds[-1])
            fpcntile = f[inds]

            psd_quantities["PSD_" + key] = {
                "F_PCN(Hz)": fpcntile,  # Frequency percentiles
                "MPF(Hz)": mpf,  # Mean power frequency
                "F_MAX(Hz)": fmax,  # Frequency of max power
                "P_TOT(U^2)": p_total,  # Total power
                "F(Hz)": f,  # Frequencies
                "SPTRL_DST(U^2/Hz)": P,  # PSD values
            }

        self.logger.debug("Power Spectral Density (PSD) analysis completed.")

        return psd_quantities

    def _fourier_analysis(
        self,
        signals: Dict[str, np.ndarray],
        fs: float,
        window: str = "hann",
        apply_window: bool = True,
        stft_nperseg: int = 1024,
        stft_noverlap: int | None = None,
        coherence_pairs: List[Tuple[str, str]] | None = None,
    ) -> Dict[str, Dict]:
        """
        Perform a comprehensive Fourier Analysis on each signal.

        This function computes:
          - The frequency array for each signal
          - The amplitude spectrum
          - The phase spectrum

        Args:
            signals (Dict[str, np.ndarray]): Dict of input signals.
            fs (float): Sampling frequency of the signals.
            window (str): Window type for optional windowing (e.g., "hann", "hamming").
            apply_window (bool): If True, apply the selected window before FFT.
            stft_nperseg (int): Length of each segment for STFT.
            stft_noverlap (int | None): Number of points to overlap between segments for STFT.
            coherence_pairs (List[Tuple[str, str]] | None): Pairs of signals for coherence analysis (not implemented in this version).

        Returns:
            Dict with three kinds of keys:
                'fft_<sig>':       (freq, amp_db, phase)
                'stft_<sig>':      (t,   f,     mag_db)
                'coherence_a_b':   (freq, Cxy)
        """
        self.logger.debug("Starting Fourier analysis.")

        if stft_noverlap is None:
            stft_noverlap = stft_nperseg // 2

        # default LR pairs if none provided
        if coherence_pairs is None:
            coherence_pairs = [
                ("CoP_X", "CoP_Y"),
                ("CoP_vel_X", "CoP_vel_Y"),  # example cross-axis pair
            ]

        out: Dict[str, Dict] = {}
        eps = np.finfo(float).eps

        # ------------------------------------------------------------------  FFT
        for name, sig in signals.items():
            sig = np.asarray(sig, dtype=float)
            N = sig.size

            win = signal.get_window(window, N) if apply_window else 1.0
            spectrum = np.fft.rfft(sig * win)  # single-sided FFT
            freq = np.fft.rfftfreq(N, d=1 / fs)

            amp_db = 20 * np.log10(np.abs(spectrum) / N + eps)
            phase = np.angle(spectrum)

            out[f"FFT_{name}"] = {
                "F(Hz)": freq,
                "AMP(Db)": amp_db,
                "PHI(Rad)": phase,
            }

            # --------------------------------------------------------------  Short Time Fourier Transform
            f_stft, t_stft, Z = signal.stft(
                sig,
                fs=fs,
                window=window,
                nperseg=stft_nperseg,
                noverlap=stft_noverlap,
                boundary=None,
                padded=False,
            )
            mag_db = 20 * np.log10(np.abs(Z) + eps)
            out[f"STFT_{name}"] = {
                "T(s)": t_stft,
                "F(Hz)": f_stft,
                "AMP(Db)": mag_db,
            }

        # --------------------------------------------------------------  Coherence
        for a, b in coherence_pairs:
            if a in signals and b in signals:
                f_coh, Cxy = signal.coherence(
                    signals[a],
                    signals[b],
                    fs=fs,
                    nperseg=stft_nperseg,
                    noverlap=stft_noverlap,
                )
                out[f"COHERENCE_{a}_{b}"] = {
                    "F(Hz)": f_coh,
                    "Cxy": Cxy,
                }

        self.logger.debug("Fourier analysis completed")
        return out
