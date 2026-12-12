"""Feature engineering pipeline for Member 3 Wallet Risk Scoring Engine.

Implements 5 forensic feature families, explicit sentinel indicator flags,
``log(x + 1)`` skew reduction, and strictly train-only median imputation and
``RobustScaler`` fitting to prevent temporal data leakage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import RobustScaler

from src.config import (
    ARTIFACTS_DIR,
    FEATURE_SCHEMA_PATH,
    IMPUTER_PATH,
    SCALER_PATH,
)

# Columns where negative values (< 0), NaN, or inf represent sentinel/missing measurements
SENTINEL_TRACKED_COLUMNS: tuple[str, ...] = (
    "blocks_btwn_txs_mean",
    "blocks_btwn_txs_min",
    "blocks_btwn_txs_max",
    "fees_as_share_max",
    "btc_transacted_min",
    "transacted_w_address_total",
)

# Five Forensic Feature Families
FEATURE_FAMILIES: dict[str, list[str]] = {
    "volume_flow": [
        "btc_transacted_total",
        "btc_sent_total",
        "btc_received_total",
        "btc_transacted_mean",
        "btc_transacted_median",
        "btc_transacted_max",
        "btc_sent_mean",
        "btc_received_mean",
        "btc_sent_received_ratio",
        "net_flow_ratio",
    ],
    "activity_counterparties": [
        "num_txs_as_sender",
        "num_txs_as_receiver",
        "total_txs",
        "send_receive_tx_ratio",
        "transacted_w_address_total",
        "transacted_w_address_mean",
        "repeated_counterparty_ratio",
        "tx_per_counterparty",
    ],
    "temporal_burstiness": [
        "lifetime_in_blocks",
        "num_timesteps_appeared_in",
        "blocks_btwn_txs_mean",
        "blocks_btwn_txs_median",
        "blocks_btwn_txs_min",
        "blocks_btwn_txs_max",
        "tx_velocity",
        "blocks_spread",
    ],
    "fee_structuring": [
        "fees_total",
        "fees_mean",
        "fees_median",
        "fees_as_share_mean",
        "fees_as_share_max",
        "fee_urgency_ratio",
        "tx_size_dispersion",
    ],
    "graph_topology": [
        "in_degree",
        "out_degree",
        "total_degree",
        "degree_asymmetry",
        "causal_neighbor_avg_txs",
    ],
}

SENTINEL_FLAG_COLUMNS: list[str] = [f"sentinel_{col}" for col in SENTINEL_TRACKED_COLUMNS]

# Signed or bounded ratio features excluded from log1p transform
SIGNED_OR_BOUNDED_FEATURES: set[str] = {
    "net_flow_ratio",
    "degree_asymmetry",
    "repeated_counterparty_ratio",
    *SENTINEL_FLAG_COLUMNS,
}

# Human-friendly descriptions for SHAP explanations and dashboards
FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "btc_transacted_total": "Total BTC Transacted Volume",
    "btc_sent_total": "Total BTC Sent",
    "btc_received_total": "Total BTC Received",
    "btc_transacted_mean": "Mean BTC per Transaction",
    "btc_transacted_median": "Median BTC per Transaction",
    "btc_transacted_max": "Maximum Single-Tx BTC Volume",
    "btc_sent_mean": "Mean BTC Sent per Outgoing Tx",
    "btc_received_mean": "Mean BTC Received per Incoming Tx",
    "btc_sent_received_ratio": "Pass-Through Outflow Ratio (Sent / Received)",
    "net_flow_ratio": "Net Flow Imbalance Ratio",
    "num_txs_as_sender": "Outgoing Transaction Count",
    "num_txs_as_receiver": "Incoming Transaction Count",
    "total_txs": "Total Wallet Transaction Count",
    "send_receive_tx_ratio": "Send-to-Receive Frequency Ratio",
    "transacted_w_address_total": "Unique Counterparty Addresses",
    "transacted_w_address_mean": "Mean Transactions per Counterparty (Raw)",
    "repeated_counterparty_ratio": "Repeated Counterparty Concentration",
    "tx_per_counterparty": "Transactions per Counterparty",
    "lifetime_in_blocks": "Wallet Active Lifetime (Blocks)",
    "num_timesteps_appeared_in": "Active Time Steps Count",
    "blocks_btwn_txs_mean": "Mean Inter-Transaction Interval (Blocks)",
    "blocks_btwn_txs_median": "Median Inter-Transaction Interval (Blocks)",
    "blocks_btwn_txs_min": "Minimum Inter-Transaction Interval (Blocks)",
    "blocks_btwn_txs_max": "Maximum Inter-Transaction Interval (Blocks)",
    "tx_velocity": "Transaction Burst Velocity (Tx / Block)",
    "blocks_spread": "Inter-Transaction Cadence Spread (Blocks)",
    "fees_total": "Cumulative Transaction Fees (BTC)",
    "fees_mean": "Mean Fee per Transaction (BTC)",
    "fees_median": "Median Fee per Transaction (BTC)",
    "fees_as_share_mean": "Mean Fee-to-Volume Share",
    "fees_as_share_max": "Peak Fee-to-Volume Share",
    "fee_urgency_ratio": "Fee Urgency Spike Ratio (Max / Mean)",
    "tx_size_dispersion": "Transaction Size Dispersion Ratio",
    "in_degree": "Causal Graph In-Degree (Incoming Peers)",
    "out_degree": "Causal Graph Out-Degree (Outgoing Peers)",
    "total_degree": "Causal Graph Total Degree",
    "degree_asymmetry": "Graph Fan-Out vs. Fan-In Asymmetry",
    "causal_neighbor_avg_txs": "1-Hop Peer Mean Transaction Activity",
    "sentinel_blocks_btwn_txs_mean": "Single-Tx / Missing Mean Block Interval Flag",
    "sentinel_blocks_btwn_txs_min": "Single-Tx / Missing Min Block Interval Flag",
    "sentinel_blocks_btwn_txs_max": "Single-Tx / Missing Max Block Interval Flag",
    "sentinel_fees_as_share_max": "Missing Peak Fee Share Flag",
    "sentinel_btc_transacted_min": "Missing Min BTC Volume Flag",
    "sentinel_transacted_w_address_total": "Missing Counterparty Count Flag",
}


def get_ordered_feature_columns() -> list[str]:
    """Return the deterministic ordered list of engineered model features."""
    ordered: list[str] = []
    for cols in FEATURE_FAMILIES.values():
        ordered.extend(cols)
    ordered.extend(SENTINEL_FLAG_COLUMNS)
    return ordered


def _sanitize_nonnegative_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Extract sentinel indicator (<0, NaN, inf) and replace sentinels with NaN."""
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    is_sentinel = numeric.isna() | (~np.isfinite(numeric)) | (numeric < 0.0)
    cleaned = numeric.mask(is_sentinel, np.nan)
    return cleaned, is_sentinel.astype(float)


def _compute_causal_graph_features(
    wallets_df: pd.DataFrame,
    edges_df: pd.DataFrame | None,
    total_txs_series: pd.Series,
    causal_by_timestep: bool = True,
) -> pd.DataFrame:
    """Compute structural graph features without future temporal or label leakage.

    When ``causal_by_timestep=True``, only edges ``(u, v)`` whose endpoints satisfy
    ``time_step(u) <= time_step(w)`` and ``time_step(v) <= time_step(w)`` contribute
    to wallet ``w``'s degree and peer statistics.
    """
    n = len(wallets_df)
    addresses = wallets_df["address"].astype(str).tolist()
    addr_to_idx = {addr: idx for idx, addr in enumerate(addresses)}
    time_steps = (
        pd.to_numeric(wallets_df["time_step"], errors="coerce").fillna(0).to_numpy(dtype=int)
        if "time_step" in wallets_df.columns
        else np.zeros(n, dtype=int)
    )
    tx_vals = pd.to_numeric(total_txs_series, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    in_deg = np.zeros(n, dtype=float)
    out_deg = np.zeros(n, dtype=float)
    nbr_tx_sum = np.zeros(n, dtype=float)
    nbr_count = np.zeros(n, dtype=float)

    if edges_df is not None and not edges_df.empty:
        src_col = "source" if "source" in edges_df.columns else "input_address"
        dst_col = "target" if "target" in edges_df.columns else "output_address"

        u_series = edges_df[src_col].astype(str).map(addr_to_idx)
        v_series = edges_df[dst_col].astype(str).map(addr_to_idx)
        valid_mask = u_series.notna() & v_series.notna()
        if valid_mask.any():
            u_idx = u_series[valid_mask].to_numpy(dtype=np.int64)
            v_idx = v_series[valid_mask].to_numpy(dtype=np.int64)
            non_self = u_idx != v_idx
            u_idx = u_idx[non_self]
            v_idx = v_idx[non_self]

            if causal_by_timestep:
                out_ok = time_steps[v_idx] <= time_steps[u_idx]
                in_ok = time_steps[u_idx] <= time_steps[v_idx]
                u_out, v_out = u_idx[out_ok], v_idx[out_ok]
                u_in, v_in = u_idx[in_ok], v_idx[in_ok]
            else:
                u_out, v_out = u_idx, v_idx
                u_in, v_in = u_idx, v_idx

            if len(u_out) > 0:
                np.add.at(out_deg, u_out, 1.0)
                np.add.at(nbr_tx_sum, u_out, tx_vals[v_out])
                np.add.at(nbr_count, u_out, 1.0)
            if len(v_in) > 0:
                np.add.at(in_deg, v_in, 1.0)
                np.add.at(nbr_tx_sum, v_in, tx_vals[u_in])
                np.add.at(nbr_count, v_in, 1.0)

    # Allow M1 precomputed graph context columns as fallback/floor when provided
    if "m1_in_degree" in wallets_df.columns:
        m1_in = pd.to_numeric(wallets_df["m1_in_degree"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        in_deg = np.maximum(in_deg, np.clip(m1_in, 0.0, None))
    if "m1_out_degree" in wallets_df.columns:
        m1_out = pd.to_numeric(wallets_df["m1_out_degree"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        out_deg = np.maximum(out_deg, np.clip(m1_out, 0.0, None))

    total_deg = in_deg + out_deg
    deg_asym = (out_deg - in_deg) / (total_deg + 1e-6)
    nbr_avg_txs = np.where(nbr_count > 0.0, nbr_tx_sum / np.maximum(nbr_count, 1.0), 0.0)

    return pd.DataFrame(
        {
            "in_degree": in_deg,
            "out_degree": out_deg,
            "total_degree": total_deg,
            "degree_asymmetry": deg_asym,
            "causal_neighbor_avg_txs": nbr_avg_txs,
        },
        index=wallets_df.index,
    )


def engineer_raw_features(
    wallets_df: pd.DataFrame,
    edges_df: pd.DataFrame | None = None,
    causal_by_timestep: bool = True,
) -> pd.DataFrame:
    """Compute the unscaled 5-family engineered feature DataFrame plus sentinel flags.

    Preserves sentinel indicators before replacing negative/NaN values with NaN so that
    median imputation is applied cleanly without leaking validation or test distributions.
    """
    df = wallets_df.copy()
    raw_cols_needed = {
        "btc_transacted_total",
        "btc_transacted_min",
        "btc_transacted_max",
        "btc_transacted_mean",
        "btc_transacted_median",
        "btc_sent_total",
        "btc_sent_mean",
        "btc_received_total",
        "btc_received_mean",
        "num_txs_as_sender",
        "num_txs_as_receiver",
        "transacted_w_address_total",
        "transacted_w_address_mean",
        "num_addr_transacted_multiple",
        "lifetime_in_blocks",
        "num_timesteps_appeared_in",
        "blocks_btwn_txs_mean",
        "blocks_btwn_txs_median",
        "blocks_btwn_txs_min",
        "blocks_btwn_txs_max",
        "fees_total",
        "fees_mean",
        "fees_median",
        "fees_as_share_mean",
        "fees_as_share_max",
    }
    for col in raw_cols_needed:
        if col not in df.columns:
            df[col] = np.nan

    sentinel_flags: dict[str, pd.Series] = {}
    cleaned: dict[str, pd.Series] = {}
    for col in raw_cols_needed:
        clean_s, flag_s = _sanitize_nonnegative_series(df[col])
        cleaned[col] = clean_s
        if col in SENTINEL_TRACKED_COLUMNS:
            sentinel_flags[f"sentinel_{col}"] = flag_s

    c = pd.DataFrame(cleaned, index=df.index)

    # Family 1: Volume & Value Flow (bounded denominators prevent zero-division spikes)
    btc_total = c["btc_transacted_total"]
    btc_sent = c["btc_sent_total"]
    btc_recv = c["btc_received_total"]
    btc_mean = c["btc_transacted_mean"]
    btc_median = c["btc_transacted_median"]
    btc_max = c["btc_transacted_max"]
    btc_min = c["btc_transacted_min"]
    btc_sent_mean = c["btc_sent_mean"]
    btc_recv_mean = c["btc_received_mean"]
    sent_recv_ratio = np.clip(btc_sent / (btc_recv + 1e-2), 0.0, 1e4)
    net_flow_ratio = np.clip((btc_recv - btc_sent) / (btc_total + 1e-6), -1.0, 1.0)

    # Family 2: Activity & Counterparties
    n_send = c["num_txs_as_sender"]
    n_recv = c["num_txs_as_receiver"]
    total_txs = n_send.fillna(0.0) + n_recv.fillna(0.0)
    total_txs = total_txs.where(~(n_send.isna() & n_recv.isna()), np.nan)
    send_recv_tx_ratio = n_send / (n_recv + 1.0)
    n_cp = c["transacted_w_address_total"]
    n_cp_mean = c["transacted_w_address_mean"]
    n_multi = c["num_addr_transacted_multiple"]
    repeated_cp_ratio = np.clip(n_multi / (n_cp + 1.0), 0.0, 1.0)
    tx_per_cp = np.clip(total_txs / (n_cp + 1.0), 0.0, 1e4)

    # Family 3: Temporal & Burstiness
    lifetime = c["lifetime_in_blocks"]
    n_steps = c["num_timesteps_appeared_in"]
    gap_mean = c["blocks_btwn_txs_mean"]
    gap_median = c["blocks_btwn_txs_median"]
    gap_min = c["blocks_btwn_txs_min"]
    gap_max = c["blocks_btwn_txs_max"]
    tx_velocity = total_txs / (lifetime + 1.0)
    blocks_spread = np.maximum(0.0, gap_max - gap_min)

    # Family 4: Fee Behavior & Structuring
    fees_total = c["fees_total"]
    fees_mean = c["fees_mean"]
    fees_median = c["fees_median"]
    fee_share_mean = c["fees_as_share_mean"]
    fee_share_max = c["fees_as_share_max"]
    fee_urgency_ratio = np.clip(fee_share_max / (fee_share_mean + 1e-4), 0.0, 1e4)
    tx_size_disp = np.clip(np.maximum(0.0, btc_max - btc_min) / (btc_mean + 1e-3), 0.0, 1e4)

    # Family 5: Causal Graph Topology
    graph_df = _compute_causal_graph_features(
        wallets_df=df,
        edges_df=edges_df,
        total_txs_series=total_txs,
        causal_by_timestep=causal_by_timestep,
    )

    out = pd.DataFrame(
        {
            # Family 1
            "btc_transacted_total": btc_total,
            "btc_sent_total": btc_sent,
            "btc_received_total": btc_recv,
            "btc_transacted_mean": btc_mean,
            "btc_transacted_median": btc_median,
            "btc_transacted_max": btc_max,
            "btc_sent_mean": btc_sent_mean,
            "btc_received_mean": btc_recv_mean,
            "btc_sent_received_ratio": sent_recv_ratio,
            "net_flow_ratio": net_flow_ratio,
            # Family 2
            "num_txs_as_sender": n_send,
            "num_txs_as_receiver": n_recv,
            "total_txs": total_txs,
            "send_receive_tx_ratio": send_recv_tx_ratio,
            "transacted_w_address_total": n_cp,
            "transacted_w_address_mean": n_cp_mean,
            "repeated_counterparty_ratio": repeated_cp_ratio,
            "tx_per_counterparty": tx_per_cp,
            # Family 3
            "lifetime_in_blocks": lifetime,
            "num_timesteps_appeared_in": n_steps,
            "blocks_btwn_txs_mean": gap_mean,
            "blocks_btwn_txs_median": gap_median,
            "blocks_btwn_txs_min": gap_min,
            "blocks_btwn_txs_max": gap_max,
            "tx_velocity": tx_velocity,
            "blocks_spread": blocks_spread,
            # Family 4
            "fees_total": fees_total,
            "fees_mean": fees_mean,
            "fees_median": fees_median,
            "fees_as_share_mean": fee_share_mean,
            "fees_as_share_max": fee_share_max,
            "fee_urgency_ratio": fee_urgency_ratio,
            "tx_size_dispersion": tx_size_disp,
            # Family 5
            "in_degree": graph_df["in_degree"],
            "out_degree": graph_df["out_degree"],
            "total_degree": graph_df["total_degree"],
            "degree_asymmetry": graph_df["degree_asymmetry"],
            "causal_neighbor_avg_txs": graph_df["causal_neighbor_avg_txs"],
            # Sentinel flags
            **sentinel_flags,
        },
        index=df.index,
    )

    ordered_cols = get_ordered_feature_columns()
    return out[ordered_cols]


@dataclass
class WalletFeaturePipeline:
    """Train-only fitted preprocessing pipeline (imputation + log1p + RobustScaler)."""

    feature_columns: list[str] = field(default_factory=get_ordered_feature_columns)
    log1p_columns: list[str] = field(default_factory=list)
    medians: dict[str, float] = field(default_factory=dict)
    scaler: RobustScaler = field(default_factory=RobustScaler)
    is_fitted: bool = False

    def __post_init__(self) -> None:
        if not self.log1p_columns:
            self.log1p_columns = [
                col for col in self.feature_columns if col not in SIGNED_OR_BOUNDED_FEATURES
            ]

    def _apply_imputation_and_log1p(self, raw_features: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values with train-fitted medians and apply log1p transform."""
        df = raw_features[self.feature_columns].copy()
        for col in self.feature_columns:
            fill_val = self.medians.get(col, 0.0)
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(fill_val)

        for col in self.log1p_columns:
            df[col] = np.log1p(np.clip(df[col].to_numpy(dtype=float), 0.0, None))
        return df

    def fit(
        self,
        wallets_df: pd.DataFrame,
        edges_df: pd.DataFrame | None,
        train_mask: np.ndarray,
    ) -> "WalletFeaturePipeline":
        """Fit medians and RobustScaler strictly on rows selected by ``train_mask``."""
        raw_all = engineer_raw_features(wallets_df, edges_df=edges_df, causal_by_timestep=True)
        raw_train = raw_all.loc[train_mask, self.feature_columns]

        medians: dict[str, float] = {}
        for col in self.feature_columns:
            col_vals = pd.to_numeric(raw_train[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            med = float(col_vals.median()) if not col_vals.dropna().empty else 0.0
            medians[col] = med if np.isfinite(med) else 0.0
        self.medians = medians

        logged_train = self._apply_imputation_and_log1p(raw_train)
        self.scaler = RobustScaler()
        self.scaler.fit(logged_train.to_numpy(dtype=float))
        self.is_fitted = True
        return self

    def transform_raw_and_scaled(
        self,
        wallets_df: pd.DataFrame,
        edges_df: pd.DataFrame | None = None,
        causal_by_timestep: bool = True,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Return both unscaled engineered DataFrame (for explanations) and scaled matrix."""
        if not self.is_fitted:
            raise RuntimeError("WalletFeaturePipeline must be fitted before transform().")

        raw_df = engineer_raw_features(
            wallets_df,
            edges_df=edges_df,
            causal_by_timestep=causal_by_timestep,
        )
        logged_df = self._apply_imputation_and_log1p(raw_df)
        scaled = self.scaler.transform(logged_df.to_numpy(dtype=float))
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        return raw_df, scaled

    def transform(
        self,
        wallets_df: pd.DataFrame,
        edges_df: pd.DataFrame | None = None,
        causal_by_timestep: bool = True,
    ) -> np.ndarray:
        """Transform wallets into scaled model-ready numpy feature matrix."""
        _, scaled = self.transform_raw_and_scaled(
            wallets_df,
            edges_df=edges_df,
            causal_by_timestep=causal_by_timestep,
        )
        return scaled

    def fit_transform(
        self,
        wallets_df: pd.DataFrame,
        edges_df: pd.DataFrame | None,
        train_mask: np.ndarray,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Fit on ``train_mask`` and transform all rows safely."""
        self.fit(wallets_df, edges_df=edges_df, train_mask=train_mask)
        return self.transform_raw_and_scaled(wallets_df, edges_df=edges_df, causal_by_timestep=True)

    def get_schema_dict(self) -> dict[str, Any]:
        """Return serializable schema dictionary documenting families and transforms."""
        return {
            "feature_columns": self.feature_columns,
            "feature_count": len(self.feature_columns),
            "feature_families": FEATURE_FAMILIES,
            "sentinel_tracked_columns": list(SENTINEL_TRACKED_COLUMNS),
            "sentinel_flag_columns": SENTINEL_FLAG_COLUMNS,
            "log1p_columns": self.log1p_columns,
            "signed_or_bounded_columns": sorted(SIGNED_OR_BOUNDED_FEATURES),
            "display_names": FEATURE_DISPLAY_NAMES,
        }

    def save(self, artifacts_dir: Path | None = None) -> None:
        """Persist fitted scaler, train medians, and feature schema to ``artifacts/``."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted WalletFeaturePipeline.")
        target_dir = Path(artifacts_dir) if artifacts_dir is not None else ARTIFACTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)

        scaler_path = target_dir / SCALER_PATH.name
        imputer_path = target_dir / IMPUTER_PATH.name
        schema_path = target_dir / FEATURE_SCHEMA_PATH.name

        joblib.dump(self.scaler, scaler_path)
        imputer_path.write_text(json.dumps(self.medians, indent=2), encoding="utf-8")
        schema_path.write_text(json.dumps(self.get_schema_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, artifacts_dir: Path | None = None) -> "WalletFeaturePipeline":
        """Load previously persisted scaler, medians, and feature schema."""
        target_dir = Path(artifacts_dir) if artifacts_dir is not None else ARTIFACTS_DIR
        scaler_path = target_dir / SCALER_PATH.name
        imputer_path = target_dir / IMPUTER_PATH.name
        schema_path = target_dir / FEATURE_SCHEMA_PATH.name

        scaler = joblib.load(scaler_path)
        medians = json.loads(imputer_path.read_text(encoding="utf-8"))
        schema = json.loads(schema_path.read_text(encoding="utf-8"))

        return cls(
            feature_columns=schema["feature_columns"],
            log1p_columns=schema["log1p_columns"],
            medians={k: float(v) for k, v in medians.items()},
            scaler=scaler,
            is_fitted=True,
        )


def _resolve_tx_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Find the first matching column name case-insensitively."""
    lower_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def aggregate_victim_transactions_to_wallet_payload(
    tx_df: pd.DataFrame,
    victim_wallet: str | None = None,
    seed_illicit_wallets: list[str] | None = None,
    exclude_victim_wallet: bool = True,
    trace_id: str = "victim-report-001",
    top_k_drivers: int = 5,
) -> dict[str, Any]:
    """Convert a raw victim transaction report table into a WalletScoreRequest-compatible dict.

    Accepts transaction rows containing sender/receiver addresses, BTC amounts, optional
    fees, and optional block numbers or timestamps, aggregates per-wallet Elliptic++-style
    metrics across the 5 feature families, and builds directed transaction edges for
    BFS proximity scoring.
    """
    if tx_df.empty:
        raise ValueError("Transaction report cannot be empty.")

    from_col = _resolve_tx_column(tx_df, ("from_address", "sender", "source", "input_address", "from"))
    to_col = _resolve_tx_column(tx_df, ("to_address", "receiver", "target", "output_address", "to"))
    amt_col = _resolve_tx_column(tx_df, ("amount_btc", "amount", "value_btc", "value", "btc"))
    fee_col = _resolve_tx_column(tx_df, ("fee_btc", "fee", "fees", "tx_fee"))
    block_col = _resolve_tx_column(tx_df, ("block_number", "block", "block_height"))
    ts_col = _resolve_tx_column(tx_df, ("timestamp", "time", "created_at"))

    if from_col is None or to_col is None or amt_col is None:
        raise ValueError(
            "Transaction report must include sender ('from_address'/'source'), "
            "receiver ('to_address'/'target'), and amount ('amount_btc'/'amount') columns."
        )

    work = pd.DataFrame(
        {
            "from_address": tx_df[from_col].astype(str).str.strip(),
            "to_address": tx_df[to_col].astype(str).str.strip(),
            "amount_btc": pd.to_numeric(tx_df[amt_col], errors="coerce").fillna(0.0).clip(lower=0.0),
            "fee_btc": (
                pd.to_numeric(tx_df[fee_col], errors="coerce").fillna(0.0).clip(lower=0.0)
                if fee_col is not None
                else 0.0
            ),
        },
        index=tx_df.index,
    )

    if block_col is not None and pd.to_numeric(tx_df[block_col], errors="coerce").notna().any():
        work["block_number"] = (
            pd.to_numeric(tx_df[block_col], errors="coerce")
            .ffill()
            .bfill()
            .fillna(0)
            .astype(int)
        )
    elif ts_col is not None:
        ts_num = pd.to_numeric(tx_df[ts_col], errors="coerce")
        if ts_num.isna().all():
            parsed = pd.to_datetime(tx_df[ts_col], errors="coerce", utc=True)
            ts_num = parsed.astype("int64") // 10**9
        base_ts = float(ts_num.min()) if ts_num.notna().any() else 0.0
        work["block_number"] = ((ts_num.fillna(base_ts) - base_ts) / 600.0).round().astype(int) + 800000
    else:
        work["block_number"] = 800000 + np.arange(len(work), dtype=int) * 2

    work = work[(work["from_address"] != "") & (work["to_address"] != "")].reset_index(drop=True)
    if work.empty:
        raise ValueError("No valid non-empty sender/receiver transactions found in report.")

    # Infer victim and direct theft recipient seeds if not explicitly supplied
    victim_clean = victim_wallet.strip() if victim_wallet and victim_wallet.strip() else str(work["from_address"].iloc[0])
    if seed_illicit_wallets:
        seeds = sorted({str(s).strip() for s in seed_illicit_wallets if str(s).strip()})
    else:
        direct_recipients = (
            work.loc[work["from_address"] == victim_clean, "to_address"].dropna().unique().tolist()
        )
        seeds = sorted({str(a) for a in direct_recipients if str(a) != victim_clean}) or [victim_clean]

    all_wallets = sorted(set(work["from_address"]).union(set(work["to_address"])))
    edges = sorted(
        {
            (str(s), str(t))
            for s, t in zip(work["from_address"], work["to_address"])
            if s != t
        }
    )

    wallet_payloads: list[dict[str, Any]] = []
    for addr in all_wallets:
        if exclude_victim_wallet and addr == victim_clean and addr not in seeds:
            continue

        sent_rows = work[work["from_address"] == addr]
        recv_rows = work[work["to_address"] == addr]
        all_rows = pd.concat([sent_rows, recv_rows], ignore_index=False)

        n_send = int(len(sent_rows))
        n_recv = int(len(recv_rows))
        total_txs = n_send + n_recv
        if total_txs == 0:
            continue

        sent_vals = sent_rows["amount_btc"].to_numpy(dtype=float)
        recv_vals = recv_rows["amount_btc"].to_numpy(dtype=float)
        all_vals = all_rows["amount_btc"].to_numpy(dtype=float)
        fee_vals = all_rows["fee_btc"].to_numpy(dtype=float)

        btc_sent_total = float(sent_vals.sum()) if n_send > 0 else 0.0
        btc_recv_total = float(recv_vals.sum()) if n_recv > 0 else 0.0
        btc_total = float(all_vals.sum())

        blocks = np.sort(all_rows["block_number"].to_numpy(dtype=float))
        lifetime = float(max(0.0, blocks[-1] - blocks[0])) if len(blocks) > 1 else 0.0
        n_steps = float(max(1, int(np.ceil((lifetime + 1.0) / 2016.0))))

        if len(blocks) > 1:
            diffs = np.maximum(0.0, np.diff(blocks))
            gap_mean = float(np.mean(diffs))
            gap_median = float(np.median(diffs))
            gap_min = float(np.min(diffs))
            gap_max = float(np.max(diffs))
        else:
            gap_mean = 0.0
            gap_median = 0.0
            gap_min = 0.0
            gap_max = 0.0

        fee_shares = np.where(all_vals > 0.0, fee_vals / np.maximum(all_vals, 1e-8), 0.0)
        counterparties = list(sent_rows["to_address"]) + list(recv_rows["from_address"])
        cp_counts = pd.Series(counterparties).value_counts()
        unique_cps = float(len(cp_counts))
        multi_cps = float((cp_counts > 1).sum())

        in_deg = sum(1 for _, t in edges if t == addr)
        out_deg = sum(1 for s, _ in edges if s == addr)

        wallet_payloads.append(
            {
                "wallet_address": addr,
                "time_step": 45,
                "m1_graph_context": {
                    "in_degree": int(in_deg),
                    "out_degree": int(out_deg),
                },
                "features": {
                    "num_txs_as_sender": float(n_send),
                    "num_txs_as_receiver": float(n_recv),
                    "lifetime_in_blocks": lifetime,
                    "num_timesteps_appeared_in": n_steps,
                    "btc_transacted_total": round(btc_total, 8),
                    "btc_transacted_min": round(float(np.min(all_vals)), 8),
                    "btc_transacted_max": round(float(np.max(all_vals)), 8),
                    "btc_transacted_mean": round(float(np.mean(all_vals)), 8),
                    "btc_transacted_median": round(float(np.median(all_vals)), 8),
                    "btc_sent_total": round(btc_sent_total, 8),
                    "btc_sent_mean": round(float(np.mean(sent_vals)) if n_send > 0 else 0.0, 8),
                    "btc_received_total": round(btc_recv_total, 8),
                    "btc_received_mean": round(float(np.mean(recv_vals)) if n_recv > 0 else 0.0, 8),
                    "fees_total": round(float(fee_vals.sum()), 8),
                    "fees_mean": round(float(np.mean(fee_vals)), 8),
                    "fees_median": round(float(np.median(fee_vals)), 8),
                    "fees_as_share_mean": round(float(np.mean(fee_shares)), 8),
                    "fees_as_share_max": round(float(np.max(fee_shares)), 8),
                    "blocks_btwn_txs_mean": round(gap_mean, 4),
                    "blocks_btwn_txs_median": round(gap_median, 4),
                    "blocks_btwn_txs_min": round(gap_min, 4),
                    "blocks_btwn_txs_max": round(gap_max, 4),
                    "num_addr_transacted_multiple": multi_cps,
                    "transacted_w_address_total": max(1.0, unique_cps),
                    "transacted_w_address_mean": round(float(total_txs / max(1.0, unique_cps)), 4),
                },
            }
        )

    if not wallet_payloads:
        raise ValueError("No candidate wallets remained after filtering victim address.")

    return {
        "trace_id": trace_id,
        "top_k_drivers": top_k_drivers,
        "seed_illicit_wallets": seeds,
        "edges": [{"source": s, "target": t} for s, t in edges],
        "wallets": wallet_payloads,
    }
