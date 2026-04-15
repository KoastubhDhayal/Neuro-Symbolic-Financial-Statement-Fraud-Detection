"""Create time-series windows from company-year financial records."""

import logging
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent.parent))
from config import COMPANY_COL, FEATURE_COLUMNS, LABEL_COL, STRIDE, WINDOW_SIZE, YEAR_COL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesWindower:
    """Creates sliding windows over each company history."""

    def __init__(self, window_size: int = WINDOW_SIZE, stride: int = STRIDE):
        self.window_size = window_size
        self.stride = stride

    def create_windows(
        self,
        data: pd.DataFrame,
        company_id_col: str = COMPANY_COL,
        time_col: str = YEAR_COL,
        label_col: str = LABEL_COL,
        return_metadata: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        logger.info("Creating windows with size=%s stride=%s", self.window_size, self.stride)

        if company_id_col not in data.columns:
            return self._create_windows_single_sequence(data, label_col, return_metadata)

        windows = []
        labels = []
        metadata = []

        for company_id, group in data.groupby(company_id_col):
            group = group.sort_values(time_col)
            features = group[FEATURE_COLUMNS].values
            label_values = group[label_col].values

            if len(features) < self.window_size:
                continue

            for i in range(0, len(features) - self.window_size + 1, self.stride):
                windows.append(features[i : i + self.window_size])
                labels.append(label_values[i + self.window_size - 1])
                metadata.append(
                    {
                        company_id_col: group.iloc[i + self.window_size - 1][company_id_col],
                        time_col: group.iloc[i + self.window_size - 1][time_col],
                    }
                )

        windows = np.asarray(windows)
        labels = np.asarray(labels)
        logger.info("Created %s windows with shape %s", len(windows), windows.shape)

        if return_metadata:
            return windows, labels, pd.DataFrame(metadata)
        return windows, labels

    def _create_windows_single_sequence(
        self,
        data: pd.DataFrame,
        label_col: str,
        return_metadata: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        features = data[FEATURE_COLUMNS].values
        labels = data[label_col].values
        windows = []
        window_labels = []

        for i in range(0, len(features) - self.window_size + 1, self.stride):
            windows.append(features[i : i + self.window_size])
            window_labels.append(labels[i + self.window_size - 1])

        windows = np.asarray(windows)
        window_labels = np.asarray(window_labels)
        if return_metadata:
            metadata = pd.DataFrame({"sequence_index": np.arange(len(window_labels))})
            return windows, window_labels, metadata
        return windows, window_labels

    def validate_windows(self, windows: np.ndarray, labels: np.ndarray):
        logger.info("Validating windows")
        assert windows.ndim == 3, f"Windows should be 3D, got {windows.ndim}D"
        assert windows.shape[1] == self.window_size
        assert len(windows) == len(labels)
        assert not np.isnan(windows).any(), "NaN values detected in windows"


def main():
    np.random.seed(42)
    rows = []
    for company_id in range(5):
        for year in range(5):
            row = {COMPANY_COL: company_id, YEAR_COL: 2020 + year, LABEL_COL: np.random.randint(0, 2)}
            for col in FEATURE_COLUMNS:
                row[col] = np.random.randn()
            rows.append(row)

    df = pd.DataFrame(rows)
    windower = TimeSeriesWindower()
    windows, labels = windower.create_windows(df)
    windower.validate_windows(windows, labels)
    logger.info("Windowing smoke test passed with %s windows", len(windows))


if __name__ == "__main__":
    main()
