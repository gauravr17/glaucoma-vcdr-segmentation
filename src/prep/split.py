"""Patient-level split for PAPILA (both eyes of a patient always in the same split).

Stratified by the patient's worst diagnosis (glaucoma > suspect > healthy). RIM-ONE is external.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import load_config

SEVERITY = {"healthy": 0, "suspect": 1, "glaucoma": 2}


def assign_splits(df: pd.DataFrame, test_frac: float, val_frac: float, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["split"] = "external"
    pap = df[df.source == "papila"]
    pat = pap.groupby("patient_id")["diagnosis"].agg(lambda s: max(s, key=SEVERITY.get))
    rng = np.random.default_rng(seed)
    split_of = {}
    for _, pids in pat.groupby(pat):  # stratum = worst diagnosis
        pids = list(pids.index)
        rng.shuffle(pids)
        n = len(pids)
        n_test, n_val = round(n * test_frac), round(n * val_frac)
        for i, p in enumerate(pids):
            split_of[p] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    df.loc[pap.index, "split"] = pap["patient_id"].map(split_of)
    return df


def main():
    cfg = load_config()
    out = cfg["paths"]["processed"]
    df = pd.read_csv(out / "manifest_raw.csv")
    df = assign_splits(df, cfg["split"]["test_frac"], cfg["split"]["val_frac"], cfg["seed"])
    pap = df[df.source == "papila"]
    assert (pap.groupby("patient_id")["split"].nunique() == 1).all(), "patient leakage"
    df.to_csv(out / "manifest.csv", index=False)
    print(pd.crosstab([df.source, df.split], df.diagnosis))


if __name__ == "__main__":
    main()
