"""Strict Pydantic v2 schemas for Member 3 (M1/M2 -> M3 -> M4) Risk Scoring API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictSchema(BaseModel):
    """Base schema rejecting unknown extra fields and stripping surrounding whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class M1GraphContext(StrictSchema):
    """Optional graph topology metadata passed upstream by Member 1."""

    in_degree: int | None = Field(default=None, ge=0)
    out_degree: int | None = Field(default=None, ge=0)
    hop_distance_to_seed: int | None = Field(default=None, ge=0)
    pagerank: float | None = Field(default=None, ge=0.0)


class M2ClusterContext(StrictSchema):
    """Optional suspicious intermediary clustering metadata passed by Member 2."""

    cluster_id: str | None = Field(default=None, max_length=128)
    intermediary_role: str | None = Field(default=None, max_length=64)
    cluster_suspicion_score: float | None = Field(default=None, ge=0.0, le=1.0)


class WalletRawFeatures(StrictSchema):
    """Canonical Elliptic++-compatible wallet raw measurements across 5 feature families."""

    num_txs_as_sender: float | None = None
    num_txs_as_receiver: float | None = None
    first_block_appeared_in: float | None = None
    last_block_appeared_in: float | None = None
    lifetime_in_blocks: float | None = None
    num_timesteps_appeared_in: float | None = None
    btc_transacted_total: float | None = None
    btc_transacted_min: float | None = None
    btc_transacted_max: float | None = None
    btc_transacted_mean: float | None = None
    btc_transacted_median: float | None = None
    btc_sent_total: float | None = None
    btc_sent_min: float | None = None
    btc_sent_max: float | None = None
    btc_sent_mean: float | None = None
    btc_sent_median: float | None = None
    btc_received_total: float | None = None
    btc_received_min: float | None = None
    btc_received_max: float | None = None
    btc_received_mean: float | None = None
    btc_received_median: float | None = None
    fees_total: float | None = None
    fees_min: float | None = None
    fees_max: float | None = None
    fees_mean: float | None = None
    fees_median: float | None = None
    fees_as_share_total: float | None = None
    fees_as_share_min: float | None = None
    fees_as_share_max: float | None = None
    fees_as_share_mean: float | None = None
    fees_as_share_median: float | None = None
    blocks_btwn_txs_total: float | None = None
    blocks_btwn_txs_min: float | None = None
    blocks_btwn_txs_max: float | None = None
    blocks_btwn_txs_mean: float | None = None
    blocks_btwn_txs_median: float | None = None
    num_addr_transacted_multiple: float | None = None
    transacted_w_address_total: float | None = None
    transacted_w_address_min: float | None = None
    transacted_w_address_max: float | None = None
    transacted_w_address_mean: float | None = None
    transacted_w_address_median: float | None = None


class WalletInput(StrictSchema):
    """Single candidate wallet submitted by Member 1 / Member 2 for risk scoring."""

    wallet_address: str = Field(..., min_length=1, max_length=128)
    time_step: int | None = Field(default=None, ge=1)
    features: WalletRawFeatures = Field(default_factory=WalletRawFeatures)
    m1_graph_context: M1GraphContext | None = None
    m2_cluster_context: M2ClusterContext | None = None


class GraphEdge(StrictSchema):
    """Directed wallet-to-wallet transaction edge supplied by Member 1."""

    source: str = Field(..., min_length=1, max_length=128)
    target: str = Field(..., min_length=1, max_length=128)


class VictimTransactionInput(StrictSchema):
    """Single transaction entry from a victim transaction report."""

    tx_hash: str | None = Field(default=None, max_length=128)
    from_address: str = Field(..., min_length=1, max_length=128)
    to_address: str = Field(..., min_length=1, max_length=128)
    amount_btc: float = Field(..., ge=0.0)
    fee_btc: float = Field(default=0.0, ge=0.0)
    block_number: int | None = Field(default=None, ge=0)
    timestamp: str | float | int | None = None


class VictimReportRequest(StrictSchema):
    """Raw victim transaction report payload scored directly by Member 3."""

    trace_id: str = Field(..., min_length=1, max_length=128)
    victim_wallet: str | None = Field(default=None, max_length=128)
    seed_illicit_wallets: list[str] = Field(default_factory=list)
    exclude_victim_wallet: bool = True
    transactions: list[VictimTransactionInput] = Field(..., min_length=1, max_length=10000)
    top_k_drivers: int = Field(default=5, ge=1, le=20)


class WalletScoreRequest(StrictSchema):
    """Batch risk scoring request sent from M1/M2 to Member 3."""

    trace_id: str = Field(..., min_length=1, max_length=128)
    wallets: list[WalletInput] = Field(..., min_length=1, max_length=1000)
    edges: list[GraphEdge] = Field(default_factory=list)
    seed_illicit_wallets: list[str] = Field(default_factory=list)
    top_k_drivers: int = Field(default=5, ge=1, le=20)

    @field_validator("wallets")
    @classmethod
    def ensure_unique_addresses(cls, wallets: list[WalletInput]) -> list[WalletInput]:
        """Reject duplicate wallet_address entries inside the same scoring batch."""
        seen: set[str] = set()
        for w in wallets:
            if w.wallet_address in seen:
                raise ValueError(f"Duplicate wallet_address in request batch: {w.wallet_address}")
            seen.add(w.wallet_address)
        return wallets


class RiskDriver(StrictSchema):
    """Single investigator-friendly TreeSHAP attribution for a scored wallet."""

    feature_name: str
    display_name: str
    family: str
    raw_value: float | None
    shap_value: float
    direction: Literal["increases_risk", "mitigates_risk"]
    summary: str


class WalletRiskResult(StrictSchema):
    """Member 3 scored wallet output consumed by Member 4 (Exchange/VASP Attribution)."""

    wallet_address: str
    raw_probability: float = Field(..., ge=0.0, le=1.0)
    calibrated_probability: float = Field(..., ge=0.0, le=1.0)
    bfs_hop_distance: int | None = Field(default=None, ge=0)
    nearest_seed_wallet: str | None = None
    proximity_score: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    m4_recommended_action: Literal[
        "ROUTINE_CLEARANCE",
        "ENHANCED_MONITORING",
        "PRIORITY_ATTRIBUTION",
        "IMMEDIATE_VASP_ESCALATION",
    ]
    m2_cluster_id: str | None = None
    m2_intermediary_role: str | None = None
    top_risk_drivers: list[RiskDriver]
    narrative_summary: str


class BatchSummary(StrictSchema):
    """Aggregate batch risk summary for forensic triage."""

    total_wallets: int = Field(..., ge=0)
    critical_count: int = Field(..., ge=0)
    high_count: int = Field(..., ge=0)
    medium_count: int = Field(..., ge=0)
    low_count: int = Field(..., ge=0)
    mean_risk_score: float = Field(..., ge=0.0, le=100.0)
    max_risk_score: float = Field(..., ge=0.0, le=100.0)


class ScoringParamsSnapshot(StrictSchema):
    """Active scoring hyperparameters exposed to downstream consumers."""

    alpha: float
    gamma: float
    max_bfs_hops: int
    risk_band_cutoffs: dict[str, list[float]]


class WalletScoreResponse(StrictSchema):
    """Full Member 3 -> Member 4 batch scoring response payload."""

    trace_id: str
    model_version: str
    winning_model: str
    calibration_method: str
    scoring_params: ScoringParamsSnapshot
    summary: BatchSummary
    results: list[WalletRiskResult]


class HealthResponse(StrictSchema):
    """Service liveness and artifact readiness status."""

    status: Literal["ok", "degraded"]
    service: str
    model_version: str
    artifacts_loaded: bool
    winning_model: str | None = None
    calibration_method: str | None = None


class ModelMetricsResponse(StrictSchema):
    """Model tournament benchmarks, calibration diagnostics, and global SHAP importances."""

    model_version: str
    trained_at_utc: str
    dataset_source: str
    winning_model: str
    selection_criterion: str
    ranking_by_val_pr_auc: list[str]
    split_summary: dict[str, Any]
    models: dict[str, Any]
    calibration: dict[str, Any]
    test_composite_scoring_summary: dict[str, Any]
    scoring_config: ScoringParamsSnapshot
    global_shap_importance: list[dict[str, Any]]
