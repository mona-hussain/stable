#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

from typing import Any, Dict, List, Tuple
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod


class AnalysisPipeline(ABC):
    """
    Abstract class for the analysis pipeline.
    """

    @abstractmethod
    def run_analysis(
        self,
        patient_data: pd.Series,
        force_plate_data: Dict[str, np.ndarray],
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
        pass
