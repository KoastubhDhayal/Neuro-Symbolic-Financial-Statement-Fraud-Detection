"""Complete preprocessing pipeline for the fraud detection workflow."""

import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).parent.parent.parent))
from config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, TEST_RATIO, TRAIN_RATIO, VAL_RATIO
from src.preprocessing.data_loader import DataLoader
from src.preprocessing.windowing import TimeSeriesWindower

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """Load data, build windows, split datasets, and scale features."""

    def __init__(
        self,
        window_size: int = 3,
        stride: int = 1,
        train_ratio: float = TRAIN_RATIO,
        val_ratio: float = VAL_RATIO,
        random_seed: int = RANDOM_SEED,
    ):
        self.window_size = window_size
        self.stride = stride
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = TEST_RATIO
        self.random_seed = random_seed
        self.data_loader = DataLoader()
        self.windower = TimeSeriesWindower(window_size, stride)
        self.scaler = StandardScaler()
        self.data: Dict[str, object] = {}

    def run(self, save: bool = True) -> Dict[str, object]:
        df = self.data_loader.load_data()
        windows, labels, metadata = self.windower.create_windows(df, return_metadata=True)
        self.windower.validate_windows(windows, labels)

        splits, raw_splits, metadata_splits = self._split_data_with_metadata(windows, labels, metadata)
        self._fit_scaler(raw_splits["X_train"], raw_splits["y_train"])
        self._transform_splits(splits, raw_splits)

        self.data = {
            **splits,
            "scaler": self.scaler,
            "raw_windows": windows,
            "raw_labels": labels,
            "metadata": metadata,
            "raw_X_train": raw_splits["X_train"],
            "raw_X_val": raw_splits["X_val"],
            "raw_X_test": raw_splits["X_test"],
            "metadata_train": metadata_splits["train"],
            "metadata_val": metadata_splits["val"],
            "metadata_test": metadata_splits["test"],
        }

        if save:
            self._save_processed_data()

        return self.data

    def _split_data_with_metadata(
        self,
        windows: np.ndarray,
        labels: np.ndarray,
        metadata: pd.DataFrame,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, pd.DataFrame]]:
        indices = np.arange(len(windows))
        idx_temp, idx_test, y_temp, y_test = train_test_split(
            indices,
            labels,
            test_size=self.test_ratio,
            random_state=self.random_seed,
            stratify=labels,
        )
        val_ratio_adjusted = self.val_ratio / (self.train_ratio + self.val_ratio)
        idx_train, idx_val, y_train, y_val = train_test_split(
            idx_temp,
            y_temp,
            test_size=val_ratio_adjusted,
            random_state=self.random_seed,
            stratify=y_temp,
        )

        scaled_split_shell = {
            "X_train": windows[idx_train].copy(),
            "y_train": y_train,
            "X_val": windows[idx_val].copy(),
            "y_val": y_val,
            "X_test": windows[idx_test].copy(),
            "y_test": y_test,
        }
        raw_splits = {
            "X_train": windows[idx_train].copy(),
            "y_train": y_train,
            "X_val": windows[idx_val].copy(),
            "y_val": y_val,
            "X_test": windows[idx_test].copy(),
            "y_test": y_test,
        }
        metadata_splits = {
            "train": metadata.iloc[idx_train].reset_index(drop=True),
            "val": metadata.iloc[idx_val].reset_index(drop=True),
            "test": metadata.iloc[idx_test].reset_index(drop=True),
        }
        return scaled_split_shell, raw_splits, metadata_splits

    def _fit_scaler(self, X_train: np.ndarray, y_train: np.ndarray):
        normal_mask = y_train == 0
        X_train_normal = X_train[normal_mask]
        if len(X_train_normal) == 0:
            raise ValueError("No normal samples available to fit the scaler.")

        _, _, num_features = X_train_normal.shape
        self.scaler.fit(X_train_normal.reshape(-1, num_features))
        logger.info("Scaler fitted on %s normal windows", len(X_train_normal))

    def _transform_splits(self, splits: Dict[str, np.ndarray], raw_splits: Dict[str, np.ndarray]):
        for split_name in ["X_train", "X_val", "X_test"]:
            X = raw_splits[split_name]
            num_samples, window_size, num_features = X.shape
            scaled = self.scaler.transform(X.reshape(-1, num_features)).reshape(num_samples, window_size, num_features)
            splits[split_name] = scaled

    def _save_processed_data(self):
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for key in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
            np.save(PROCESSED_DATA_DIR / f"{key}.npy", self.data[key])
        joblib.dump(self.scaler, MODELS_DIR / "scaler.pkl")


def load_preprocessed_data() -> Dict[str, np.ndarray]:
    data = {}
    for key in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
        data[key] = np.load(PROCESSED_DATA_DIR / f"{key}.npy")
    data["scaler"] = joblib.load(MODELS_DIR / "scaler.pkl")
    return data


def main():
    pipeline = PreprocessingPipeline()
    data = pipeline.run(save=True)
    logger.info("Preprocessing complete with train shape %s", data["X_train"].shape)


if __name__ == "__main__":
    main()
