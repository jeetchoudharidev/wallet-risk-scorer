"""Elliptic++ (or synthetic fallback) data loading, label mapping, and strict temporal splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    CLASS_ILLICIT,
    CLASS_LICIT,
    CLASS_UNKNOWN,
    DATA_RAW_DIR,
    DATA_SYNTHETIC_DIR,
    RAW_ELLIPTIC_FEATURE_COLUMNS,
    TEST_MAX_TIMESTEP,
    TRAIN_MAX_TIMESTEP,
    VAL_MAX_TIMESTEP,
)
from src.synthetic_data import generate_synthetic_elliptic_dataset


@dataclass
class LoadedEllipticData:
    """Container holding deduplicated wallet dataframe, normalized edges, and split masks."""

    wallets_df: pd.DataFrame
    edges_df: pd.DataFrame
    source_mode: str  # "elliptic_raw" or "synthetic_fallback"
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray


def _find_raw_dataset_files(raw_dir: Path) -> Tuple[Path | None, Path | None, Path | None]:
    """Locate Elliptic++ CSV files inside ``data/raw/`` if present."""
    if not raw_dir.exists():
        return None, None, None

    csv_files = list(raw_dir.glob("*.csv"))
    if not csv_files:
        return None, None, None

    combined = raw_dir / "wallets_features_classes_combined.csv"
    features = raw_dir / "wallets_features.csv"
    classes = raw_dir / "wallets_classes.csv"
    edges = raw_dir / "AddrAddr_edgelist.csv"

    # Also look for common alternative edge filenames
    if not edges.exists():
        for alt in ("wallets_edges.csv", "edgelist.csv"):
            candidate = raw_dir / alt
            if candidate.exists():
                edges = candidate
                break

    feat_path = combined if combined.exists() else (features if features.exists() else None)
    cls_path = classes if classes.exists() else None
    edge_path = edges if edges.exists() else None
    return feat_path, cls_path, edge_path


def map_elliptic_label(raw_label: object) -> int:
    """Map Elliptic++ label values (1=illicit, 2=licit, 3/unknown=unlabeled) to {1, 0, -1}."""
    if pd.isna(raw_label):
        return CLASS_UNKNOWN
    val = str(raw_label).strip().lower()
    if val in {"1", "1.0", "illicit", "fraud"}:
        return CLASS_ILLICIT
    if val in {"2", "2.0", "licit", "0", "0.0", "benign"}:
        return CLASS_LICIT
    return CLASS_UNKNOWN


def _normalize_wallet_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize address and time_step column names across Elliptic++ variants."""
    out = df.copy()
    rename_map: dict[str, str] = {}

    if "address" not in out.columns:
        for alias in ("wallet_address", "node_id", "addr"):
            if alias in out.columns:
                rename_map[alias] = "address"
                break

    if "time_step" not in out.columns:
        for alias in ("Time step", "timestep", "TimeStep", "timeStep"):
            if alias in out.columns:
                rename_map[alias] = "time_step"
                break

    # Normalize known Elliptic++ CSV header quirk ('num_txs_as receiver' has a space)
    if "num_txs_as_receiver" not in out.columns and "num_txs_as receiver" in out.columns:
        rename_map["num_txs_as receiver"] = "num_txs_as_receiver"

    if rename_map:
        out = out.rename(columns=rename_map)

    if "address" not in out.columns or "time_step" not in out.columns:
        raise ValueError(
            "Dataset must contain 'address' and 'Time step'/'time_step' columns."
        )

    out["address"] = out["address"].astype(str)
    out["time_step"] = pd.to_numeric(out["time_step"], errors="raise").astype(int)

    # Ensure every expected raw feature column exists (default NaN if missing from custom drop)
    for col in RAW_ELLIPTIC_FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    return out


def _normalize_edges(edges_df: pd.DataFrame, valid_addresses: set[str]) -> pd.DataFrame:
    """Normalize directed wallet edge column names and filter to known addresses."""
    if edges_df.empty:
        return pd.DataFrame(columns=["source", "target"])

    out = edges_df.copy()
    cols_lower = {c.lower(): c for c in out.columns}
    src_col = next(
        (cols_lower[k] for k in ("input_address", "source", "src", "from") if k in cols_lower),
        None,
    )
    dst_col = next(
        (cols_lower[k] for k in ("output_address", "target", "dst", "to") if k in cols_lower),
        None,
    )
    if src_col is None or dst_col is None:
        raise ValueError("Edge CSV must contain source/target or input_address/output_address columns.")

    out = out[[src_col, dst_col]].rename(columns={src_col: "source", dst_col: "target"})
    out["source"] = out["source"].astype(str)
    out["target"] = out["target"].astype(str)
    out = out[
        out["source"].isin(valid_addresses)
        & out["target"].isin(valid_addresses)
        & (out["source"] != out["target"])
    ].drop_duplicates()
    return out.reset_index(drop=True)


def load_elliptic_data(
    raw_dir: Path | None = None,
    synthetic_dir: Path | None = None,
    train_max_timestep: int = TRAIN_MAX_TIMESTEP,
    val_max_timestep: int = VAL_MAX_TIMESTEP,
    test_max_timestep: int = TEST_MAX_TIMESTEP,
) -> LoadedEllipticData:
    """Load Elliptic++ dataset from ``data/raw/`` or fallback to synthetic CSVs.

    Performs label mapping (`1->1`, `2->0`, `3/unknown->-1`), deduplicates multi-timestep
    wallet occurrences by earliest chronological appearance (preventing cross-split entity
    leakage), and generates strict chronological split masks.
    """
    raw_path = Path(raw_dir) if raw_dir is not None else DATA_RAW_DIR
    synth_path = Path(synthetic_dir) if synthetic_dir is not None else DATA_SYNTHETIC_DIR

    feat_path, cls_path, edge_path = _find_raw_dataset_files(raw_path)
    if feat_path is not None:
        source_mode = "elliptic_raw"
        features_df = pd.read_csv(feat_path)
        if "class" not in features_df.columns and cls_path is not None:
            classes_df = pd.read_csv(cls_path)
            features_df = features_df.merge(classes_df[["address", "class"]], on="address", how="left")
        edges_raw = pd.read_csv(edge_path) if edge_path is not None else pd.DataFrame(columns=["source", "target"])
    else:
        source_mode = "synthetic_fallback"
        synth_feat = synth_path / "wallets_features.csv"
        synth_cls = synth_path / "wallets_classes.csv"
        synth_edge = synth_path / "AddrAddr_edgelist.csv"
        if not (synth_feat.exists() and synth_cls.exists() and synth_edge.exists()):
            generate_synthetic_elliptic_dataset(output_dir=synth_path)
        features_df = pd.read_csv(synth_feat)
        classes_df = pd.read_csv(synth_cls)
        features_df = features_df.merge(classes_df[["address", "class"]], on="address", how="left")
        edges_raw = pd.read_csv(synth_edge)

    df = _normalize_wallet_columns(features_df)
    if "class" not in df.columns:
        df["class"] = "3"
    df["label"] = df["class"].map(map_elliptic_label).astype(int)

    # Prevent cross-split entity leakage: keep one canonical earliest record per unique address
    df = df.sort_values(["time_step", "address"], kind="mergesort")
    df = df.drop_duplicates(subset=["address"], keep="first").reset_index(drop=True)

    valid_addresses = set(df["address"])
    edges_df = _normalize_edges(edges_raw, valid_addresses)

    time_steps = df["time_step"].to_numpy()
    labels = df["label"].to_numpy()

    is_labeled = labels != CLASS_UNKNOWN
    train_mask = is_labeled & (time_steps <= train_max_timestep)
    val_mask = is_labeled & (time_steps > train_max_timestep) & (time_steps <= val_max_timestep)
    test_mask = is_labeled & (time_steps > val_max_timestep) & (time_steps <= test_max_timestep)

    # Sanity check: enforce zero temporal overlap
    if train_mask.any() and val_mask.any():
        assert time_steps[train_mask].max() < time_steps[val_mask].min()
    if val_mask.any() and test_mask.any():
        assert time_steps[val_mask].max() < time_steps[test_mask].min()

    return LoadedEllipticData(
        wallets_df=df,
        edges_df=edges_df,
        source_mode=source_mode,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
