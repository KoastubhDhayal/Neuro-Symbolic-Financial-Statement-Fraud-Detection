"""Dataset loading and feature engineering for the JarFraud dataset."""

import logging
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    COMPANY_COL,
    FEATURE_COLUMNS,
    LABEL_COL,
    MIN_YEARS_PER_CO,
    RAW_DATA_PATH,
    RAW_REQUIRED_COLUMNS,
    TARGET_COLUMN,
    YEAR_COL,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


class DataLoader:
    """Loads the raw dataset and derives the feature set used downstream."""

    def __init__(self, data_path: Optional[Path] = None):
        self.data_path = data_path or RAW_DATA_PATH
        self.df: Optional[pd.DataFrame] = None

    def load_data(self) -> pd.DataFrame:
        logger.info("Loading data from %s", self.data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found at {self.data_path}")

        raw_df = pd.read_csv(self.data_path)
        self._validate_columns(raw_df)

        engineered_df = self._engineer_features(raw_df)
        engineered_df = engineered_df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
        engineered_df = engineered_df.reset_index(drop=True)

        self.df = engineered_df
        self._display_statistics()
        return self.df

    def _validate_columns(self, df: pd.DataFrame) -> None:
        missing_cols = sorted(set(RAW_REQUIRED_COLUMNS) - set(df.columns))
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.sort_values([COMPANY_COL, YEAR_COL]).reset_index(drop=True)
        grouped = df.groupby(COMPANY_COL, sort=False)

        prev_rect = grouped["rect"].shift(1)
        prev_sale = grouped["sale"].shift(1)
        prev_cogs = grouped["cogs"].shift(1)
        prev_act = grouped["act"].shift(1)
        prev_at = grouped["at"].shift(1)
        prev_ppegt = grouped["ppegt"].shift(1)
        prev_ivao = grouped["ivao"].shift(1)
        prev_ivst = grouped["ivst"].shift(1)
        prev_dp = grouped["dp"].shift(1)
        prev_dlc = grouped["dlc"].shift(1)
        prev_dltt = grouped["dltt"].shift(1)

        current_receivables_ratio = _safe_ratio(df["rect"], df["sale"])
        previous_receivables_ratio = _safe_ratio(prev_rect, prev_sale)
        df["dsri"] = _safe_ratio(current_receivables_ratio, previous_receivables_ratio)

        prev_margin = _safe_ratio(prev_sale - prev_cogs, prev_sale)
        current_margin = _safe_ratio(df["sale"] - df["cogs"], df["sale"])
        df["gmi"] = _safe_ratio(prev_margin, current_margin)

        prev_asset_quality = 1 - _safe_ratio(prev_act + prev_ppegt + prev_ivao + prev_ivst, prev_at)
        current_asset_quality = 1 - _safe_ratio(df["act"] + df["ppegt"] + df["ivao"] + df["ivst"], df["at"])
        df["aqi"] = _safe_ratio(current_asset_quality, prev_asset_quality)

        df["sgi"] = _safe_ratio(df["sale"], prev_sale)

        prev_dep_ratio = _safe_ratio(prev_dp, prev_dp + prev_ppegt)
        current_dep_ratio = _safe_ratio(df["dp"], df["dp"] + df["ppegt"])
        df["depi"] = _safe_ratio(prev_dep_ratio, current_dep_ratio)

        prev_leverage = _safe_ratio(prev_dlc + prev_dltt, prev_at)
        current_leverage = _safe_ratio(df["dlc"] + df["dltt"], df["at"])
        df["lvgi"] = _safe_ratio(current_leverage, prev_leverage)

        company_years = grouped[YEAR_COL].transform("count")
        df = df[company_years >= MIN_YEARS_PER_CO].copy()
        return df

    def _display_statistics(self) -> None:
        if self.df is None or self.df.empty:
            logger.warning("No data available after feature engineering")
            return

        fraud_counts = self.df[TARGET_COLUMN].value_counts()
        logger.info("Loaded %s engineered records", len(self.df))
        logger.info(
            "Class distribution: normal=%s fraud=%s",
            fraud_counts.get(0, 0),
            fraud_counts.get(1, 0),
        )

    def get_features_and_labels(self) -> Tuple[pd.DataFrame, pd.Series]:
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        return self.df[FEATURE_COLUMNS], self.df[LABEL_COL]

    def get_fraud_and_normal_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        fraud_df = self.df[self.df[TARGET_COLUMN] == 1]
        normal_df = self.df[self.df[TARGET_COLUMN] == 0]
        return fraud_df, normal_df


def main():
    loader = DataLoader()
    df = loader.load_data()
    X, y = loader.get_features_and_labels()
    logger.info("Features shape: %s", X.shape)
    logger.info("Labels shape: %s", y.shape)
    fraud_df, normal_df = loader.get_fraud_and_normal_data()
    logger.info("Fraud rows=%s normal rows=%s total=%s", len(fraud_df), len(normal_df), len(df))


if __name__ == "__main__":
    main()
