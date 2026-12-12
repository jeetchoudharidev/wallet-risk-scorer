"""Central configuration for Member 3: AI/ML-Based Wallet Risk Scoring Engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

# Directory Layout
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
DATA_RAW_DIR: Final[Path] = DATA_DIR / "raw"
DATA_SYNTHETIC_DIR: Final[Path] = DATA_DIR / "synthetic"
ARTIFACTS_DIR: Final[Path] = PROJECT_ROOT / "artifacts"

# Chronological Split Boundaries across Elliptic++ 49 Time Steps (1..49)
TRAIN_MIN_TIMESTEP: Final[int] = 1
TRAIN_MAX_TIMESTEP: Final[int] = 30
VAL_MIN_TIMESTEP: Final[int] = 31
VAL_MAX_TIMESTEP: Final[int] = 39
TEST_MIN_TIMESTEP: Final[int] = 40
TEST_MAX_TIMESTEP: Final[int] = 49

# Canonical Label Mapping (Elliptic++: 1=illicit, 2=licit, 3/unknown=unlabeled)
CLASS_ILLICIT: Final[int] = 1
CLASS_LICIT: Final[int] = 0
CLASS_UNKNOWN: Final[int] = -1

# Composite Risk Scoring Parameters
ALPHA: Final[float] = 0.75  # Weight on calibrated ML illicit probability
GAMMA: Final[float] = 0.65  # BFS proximity decay factor per hop from illicit seed
MAX_BFS_HOPS: Final[int] = 4

# Risk Band Cutoffs on [0.0, 100.0] scale
BAND_LOW_MAX: Final[float] = 25.0
BAND_MEDIUM_MAX: Final[float] = 50.0
BAND_HIGH_MAX: Final[float] = 75.0

RISK_BAND_CUTOFFS: Final[dict[str, tuple[float, float]]] = {
    "LOW": (0.0, BAND_LOW_MAX),
    "MEDIUM": (BAND_LOW_MAX, BAND_MEDIUM_MAX),
    "HIGH": (BAND_MEDIUM_MAX, BAND_HIGH_MAX),
    "CRITICAL": (BAND_HIGH_MAX, 100.0),
}

M4_ACTION_BY_BAND: Final[dict[str, str]] = {
    "LOW": "ROUTINE_CLEARANCE",
    "MEDIUM": "ENHANCED_MONITORING",
    "HIGH": "PRIORITY_ATTRIBUTION",
    "CRITICAL": "IMMEDIATE_VASP_ESCALATION",
}

# Reproducibility & Versioning
RANDOM_SEED: Final[int] = 42
MODEL_VERSION: Final[str] = "1.0.0"

# Saved Artifact Paths
BEST_MODEL_PATH: Final[Path] = ARTIFACTS_DIR / "best_model.joblib"
GCN_MODEL_PATH: Final[Path] = ARTIFACTS_DIR / "gcn_model.pt"
CALIBRATOR_PATH: Final[Path] = ARTIFACTS_DIR / "calibrator.joblib"
SCALER_PATH: Final[Path] = ARTIFACTS_DIR / "scaler.joblib"
IMPUTER_PATH: Final[Path] = ARTIFACTS_DIR / "imputer_medians.json"
FEATURE_SCHEMA_PATH: Final[Path] = ARTIFACTS_DIR / "feature_schema.json"
BENCHMARK_METRICS_PATH: Final[Path] = ARTIFACTS_DIR / "benchmark_metrics.json"
GLOBAL_SHAP_PATH: Final[Path] = ARTIFACTS_DIR / "global_shap.json"

# Canonical Elliptic++ Raw Feature Columns
RAW_ELLIPTIC_FEATURE_COLUMNS: Final[list[str]] = [
    "num_txs_as_sender",
    "num_txs_as_receiver",
    "first_block_appeared_in",
    "last_block_appeared_in",
    "lifetime_in_blocks",
    "num_timesteps_appeared_in",
    "btc_transacted_total",
    "btc_transacted_min",
    "btc_transacted_max",
    "btc_transacted_mean",
    "btc_transacted_median",
    "btc_sent_total",
    "btc_sent_min",
    "btc_sent_max",
    "btc_sent_mean",
    "btc_sent_median",
    "btc_received_total",
    "btc_received_min",
    "btc_received_max",
    "btc_received_mean",
    "btc_received_median",
    "fees_total",
    "fees_min",
    "fees_max",
    "fees_mean",
    "fees_median",
    "fees_as_share_total",
    "fees_as_share_min",
    "fees_as_share_max",
    "fees_as_share_mean",
    "fees_as_share_median",
    "blocks_btwn_txs_total",
    "blocks_btwn_txs_min",
    "blocks_btwn_txs_max",
    "blocks_btwn_txs_mean",
    "blocks_btwn_txs_median",
    "num_addr_transacted_multiple",
    "transacted_w_address_total",
    "transacted_w_address_min",
    "transacted_w_address_max",
    "transacted_w_address_mean",
    "transacted_w_address_median",
]


@dataclass(frozen=True)
class ScoringConfig:
    """Immutable snapshot of active scoring and split hyperparameters."""

    alpha: float = ALPHA
    gamma: float = GAMMA
    max_bfs_hops: int = MAX_BFS_HOPS
    train_max_timestep: int = TRAIN_MAX_TIMESTEP
    val_max_timestep: int = VAL_MAX_TIMESTEP
    test_max_timestep: int = TEST_MAX_TIMESTEP
    model_version: str = MODEL_VERSION


def get_risk_band(risk_score: float) -> str:
    """Map a 0-100 composite risk score to its categorical forensic band."""
    if risk_score >= BAND_HIGH_MAX:
        return "CRITICAL"
    if risk_score >= BAND_MEDIUM_MAX:
        return "HIGH"
    if risk_score >= BAND_LOW_MAX:
        return "MEDIUM"
    return "LOW"


def get_m4_action(risk_band: str) -> str:
    """Return the downstream Member 4 VASP attribution triage action."""
    return M4_ACTION_BY_BAND.get(risk_band, "ENHANCED_MONITORING")
