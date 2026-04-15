from pathlib import Path

import pandas as pd

from src.preprocessing.data_loader import DataLoader


def test_data_loader_engineers_expected_features(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "gvkey": 1,
                "fyear": 2020,
                "misstate": 0,
                "act": 100,
                "at": 200,
                "cogs": 50,
                "dlc": 20,
                "dltt": 40,
                "dp": 10,
                "ivao": 5,
                "ivst": 5,
                "ppegt": 60,
                "rect": 40,
                "sale": 120,
                "ch_rsst": 0.02,
                "dch_rec": 0.01,
                "dch_inv": 0.01,
                "soft_assets": 0.3,
                "ch_cs": 0.01,
                "ch_cm": 0.02,
                "ch_roa": 0.01,
            },
            {
                "gvkey": 1,
                "fyear": 2021,
                "misstate": 1,
                "act": 105,
                "at": 220,
                "cogs": 58,
                "dlc": 22,
                "dltt": 44,
                "dp": 11,
                "ivao": 6,
                "ivst": 4,
                "ppegt": 63,
                "rect": 48,
                "sale": 130,
                "ch_rsst": 0.14,
                "dch_rec": 0.08,
                "dch_inv": 0.06,
                "soft_assets": 0.68,
                "ch_cs": 0.04,
                "ch_cm": -0.03,
                "ch_roa": -0.02,
            },
            {
                "gvkey": 1,
                "fyear": 2022,
                "misstate": 1,
                "act": 110,
                "at": 240,
                "cogs": 62,
                "dlc": 25,
                "dltt": 45,
                "dp": 10,
                "ivao": 7,
                "ivst": 4,
                "ppegt": 65,
                "rect": 58,
                "sale": 134,
                "ch_rsst": 0.16,
                "dch_rec": 0.09,
                "dch_inv": 0.07,
                "soft_assets": 0.70,
                "ch_cs": 0.03,
                "ch_cm": -0.02,
                "ch_roa": -0.01,
            },
        ]
    )
    csv_path = tmp_path / "mini.csv"
    df.to_csv(csv_path, index=False)

    loader = DataLoader(data_path=csv_path)
    engineered = loader.load_data()

    assert len(engineered) == 2
    assert {"dsri", "gmi", "aqi", "sgi", "depi", "lvgi"}.issubset(engineered.columns)
    assert engineered["misstate"].tolist() == [1, 1]
