"""FastAPI service for Member 3: AI/ML-Based Wallet Risk Scoring Engine."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import (
    BatchSummary,
    HealthResponse,
    ModelMetricsResponse,
    RiskDriver,
    ScoringParamsSnapshot,
    VictimReportRequest,
    WalletRiskResult,
    WalletScoreRequest,
    WalletScoreResponse,
)
from src.calibrate_and_score import score_wallet_batch
from src.config import (
    ALPHA,
    ARTIFACTS_DIR,
    BENCHMARK_METRICS_PATH,
    BEST_MODEL_PATH,
    CALIBRATOR_PATH,
    GAMMA,
    GCN_MODEL_PATH,
    GLOBAL_SHAP_PATH,
    MAX_BFS_HOPS,
    MODEL_VERSION,
    RISK_BAND_CUTOFFS,
)
from src.explain import WalletExplainer
from src.feature_engineering import (
    WalletFeaturePipeline,
    aggregate_victim_transactions_to_wallet_payload,
)
from src.train_benchmark import GCNClassifierWrapper, TORCH_AVAILABLE


@dataclass
class ScoringBundle:
    """Loaded model, calibrator, feature pipeline, explainer, and benchmark metadata."""

    pipeline: WalletFeaturePipeline
    model: Any
    gcn_model: GCNClassifierWrapper | None
    calibrator: Any
    explainer: WalletExplainer
    benchmark_metrics: dict[str, Any]
    global_shap: dict[str, Any]


def load_scoring_bundle(artifacts_dir: Path | None = None) -> ScoringBundle:
    """Load persisted model, calibrator, scaler, and metrics from ``artifacts/``."""
    target_dir = Path(artifacts_dir) if artifacts_dir is not None else ARTIFACTS_DIR
    metrics_file = target_dir / BENCHMARK_METRICS_PATH.name
    best_model_file = target_dir / BEST_MODEL_PATH.name
    calibrator_file = target_dir / CALIBRATOR_PATH.name
    global_shap_file = target_dir / GLOBAL_SHAP_PATH.name

    required = [metrics_file, best_model_file, calibrator_file, global_shap_file]
    missing = [str(p.name) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing scoring artifacts in {target_dir}: {', '.join(missing)}. "
            "Run `python -m src.train_benchmark` first."
        )

    benchmark_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    global_shap = json.loads(global_shap_file.read_text(encoding="utf-8"))
    pipeline = WalletFeaturePipeline.load(target_dir)
    model = joblib.load(best_model_file)
    calibrator = joblib.load(calibrator_file)

    winning_name = benchmark_metrics.get("winning_model", "XGBoost")
    gcn_model: GCNClassifierWrapper | None = None
    gcn_file = target_dir / GCN_MODEL_PATH.name
    if winning_name == "GCN" and gcn_file.exists() and TORCH_AVAILABLE:
        gcn_model = GCNClassifierWrapper.load(gcn_file)

    explainer = WalletExplainer(
        model=gcn_model if gcn_model is not None else model,
        feature_columns=pipeline.feature_columns,
        model_name=winning_name,
        surrogate_tree_model=model,
    )

    return ScoringBundle(
        pipeline=pipeline,
        model=model,
        gcn_model=gcn_model,
        calibrator=calibrator,
        explainer=explainer,
        benchmark_metrics=benchmark_metrics,
        global_shap=global_shap,
    )


def score_wallet_request(
    request: WalletScoreRequest,
    bundle: ScoringBundle,
) -> WalletScoreResponse:
    """Execute end-to-end feature engineering, prediction, calibration, BFS scoring, and SHAP."""
    rows: list[dict[str, Any]] = []
    m1_hops: list[int | None] = []
    m2_cluster_ids: list[str | None] = []
    m2_roles: list[str | None] = []

    for wallet in request.wallets:
        feat_dict = wallet.features.model_dump()
        row: dict[str, Any] = {
            "address": wallet.wallet_address,
            "time_step": wallet.time_step if wallet.time_step is not None else 1,
            **feat_dict,
        }
        if wallet.m1_graph_context is not None:
            if wallet.m1_graph_context.in_degree is not None:
                row["m1_in_degree"] = float(wallet.m1_graph_context.in_degree)
            if wallet.m1_graph_context.out_degree is not None:
                row["m1_out_degree"] = float(wallet.m1_graph_context.out_degree)
            m1_hops.append(wallet.m1_graph_context.hop_distance_to_seed)
        else:
            m1_hops.append(None)

        if wallet.m2_cluster_context is not None:
            m2_cluster_ids.append(wallet.m2_cluster_context.cluster_id)
            m2_roles.append(wallet.m2_cluster_context.intermediary_role)
        else:
            m2_cluster_ids.append(None)
            m2_roles.append(None)

        rows.append(row)

    wallets_df = pd.DataFrame(rows)
    edges_df = (
        pd.DataFrame([{"source": e.source, "target": e.target} for e in request.edges])
        if request.edges
        else pd.DataFrame(columns=["source", "target"])
    )

    raw_df, X_scaled = bundle.pipeline.transform_raw_and_scaled(
        wallets_df=wallets_df,
        edges_df=edges_df,
        causal_by_timestep=False,
    )

    addresses = wallets_df["address"].astype(str).tolist()
    if bundle.gcn_model is not None:
        raw_probs = bundle.gcn_model.predict_proba_graph(
            X_scaled,
            addresses=addresses,
            edges_df=edges_df,
        )[:, 1]
    else:
        raw_probs = bundle.model.predict_proba(X_scaled)[:, 1]

    scored = score_wallet_batch(
        addresses=addresses,
        raw_probs=raw_probs,
        calibrator=bundle.calibrator,
        edges=edges_df,
        seed_illicit_wallets=request.seed_illicit_wallets,
        m1_hop_overrides=m1_hops,
        alpha=ALPHA,
        gamma=GAMMA,
        max_hops=MAX_BFS_HOPS,
    )

    all_drivers, narratives = bundle.explainer.explain_batch(
        X_scaled=X_scaled,
        raw_features_df=raw_df,
        top_k=request.top_k_drivers,
        bfs_hops=[s.bfs_hop_distance for s in scored],
        m2_roles=m2_roles,
    )

    results: list[WalletRiskResult] = []
    for idx, score_item in enumerate(scored):
        drivers = [
            RiskDriver(
                feature_name=d.feature_name,
                display_name=d.display_name,
                family=d.family,
                raw_value=d.raw_value,
                shap_value=d.shap_value,
                direction=d.direction,  # type: ignore[arg-type]
                summary=d.summary,
            )
            for d in all_drivers[idx]
        ]
        results.append(
            WalletRiskResult(
                wallet_address=score_item.wallet_address,
                raw_probability=score_item.raw_probability,
                calibrated_probability=score_item.calibrated_probability,
                bfs_hop_distance=score_item.bfs_hop_distance,
                nearest_seed_wallet=score_item.nearest_seed_wallet,
                proximity_score=score_item.proximity_score,
                risk_score=score_item.risk_score,
                risk_band=score_item.risk_band,  # type: ignore[arg-type]
                m4_recommended_action=score_item.m4_recommended_action,  # type: ignore[arg-type]
                m2_cluster_id=m2_cluster_ids[idx],
                m2_intermediary_role=m2_roles[idx],
                top_risk_drivers=drivers,
                narrative_summary=narratives[idx],
            )
        )

    # Sort descending by risk score so M4 prioritizes highest-risk wallets first
    results.sort(
        key=lambda r: (r.risk_score, r.calibrated_probability, r.wallet_address),
        reverse=True,
    )

    score_vals = [r.risk_score for r in results]
    summary = BatchSummary(
        total_wallets=len(results),
        critical_count=sum(1 for r in results if r.risk_band == "CRITICAL"),
        high_count=sum(1 for r in results if r.risk_band == "HIGH"),
        medium_count=sum(1 for r in results if r.risk_band == "MEDIUM"),
        low_count=sum(1 for r in results if r.risk_band == "LOW"),
        mean_risk_score=round(float(np.mean(score_vals)), 2) if score_vals else 0.0,
        max_risk_score=round(float(np.max(score_vals)), 2) if score_vals else 0.0,
    )

    bm = bundle.benchmark_metrics
    return WalletScoreResponse(
        trace_id=request.trace_id,
        model_version=bm.get("model_version", MODEL_VERSION),
        winning_model=bm.get("winning_model", "unknown"),
        calibration_method=bm.get("calibration", {}).get("selected_method", "isotonic"),
        scoring_params=ScoringParamsSnapshot(
            alpha=ALPHA,
            gamma=GAMMA,
            max_bfs_hops=MAX_BFS_HOPS,
            risk_band_cutoffs={k: list(v) for k, v in RISK_BAND_CUTOFFS.items()},
        ),
        summary=summary,
        results=results,
    )


def create_app(artifacts_dir: Path | None = None) -> FastAPI:
    """Create and configure the Member 3 FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            application.state.bundle = load_scoring_bundle(artifacts_dir)
            application.state.load_error = None
        except FileNotFoundError as exc:
            application.state.bundle = None
            application.state.load_error = str(exc)
        yield

    application = FastAPI(
        title="Member 3: AI/ML Wallet Risk Scoring Engine",
        description=(
            "Calibrated cryptocurrency wallet risk scoring API bridging "
            "Member 1/2 graph clustering to Member 4 Exchange/VASP attribution."
        ),
        version=MODEL_VERSION,
        lifespan=lifespan,
    )

    def _require_bundle() -> ScoringBundle:
        bundle: ScoringBundle | None = getattr(application.state, "bundle", None)
        if bundle is None:
            detail = getattr(application.state, "load_error", None) or "Model artifacts not loaded."
            raise HTTPException(status_code=503, detail=detail)
        return bundle

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        bundle: ScoringBundle | None = getattr(application.state, "bundle", None)
        if bundle is None:
            return HealthResponse(
                status="degraded",
                service="member3-wallet-risk-scorer",
                model_version=MODEL_VERSION,
                artifacts_loaded=False,
            )
        bm = bundle.benchmark_metrics
        return HealthResponse(
            status="ok",
            service="member3-wallet-risk-scorer",
            model_version=bm.get("model_version", MODEL_VERSION),
            artifacts_loaded=True,
            winning_model=bm.get("winning_model"),
            calibration_method=bm.get("calibration", {}).get("selected_method"),
        )

    @application.get("/api/v1/model_metrics", response_model=ModelMetricsResponse)
    def get_model_metrics() -> ModelMetricsResponse:
        bundle = _require_bundle()
        bm = bundle.benchmark_metrics
        cfg = bm.get("scoring_config", {})
        return ModelMetricsResponse(
            model_version=bm["model_version"],
            trained_at_utc=bm["trained_at_utc"],
            dataset_source=bm["dataset_source"],
            winning_model=bm["winning_model"],
            selection_criterion=bm["selection_criterion"],
            ranking_by_val_pr_auc=bm["ranking_by_val_pr_auc"],
            split_summary=bm["split_summary"],
            models=bm["models"],
            calibration=bm["calibration"],
            test_composite_scoring_summary=bm["test_composite_scoring_summary"],
            scoring_config=ScoringParamsSnapshot(
                alpha=cfg.get("alpha", ALPHA),
                gamma=cfg.get("gamma", GAMMA),
                max_bfs_hops=cfg.get("max_bfs_hops", MAX_BFS_HOPS),
                risk_band_cutoffs=cfg.get(
                    "risk_band_cutoffs",
                    {k: list(v) for k, v in RISK_BAND_CUTOFFS.items()},
                ),
            ),
            global_shap_importance=bundle.global_shap.get("feature_importance", []),
        )

    @application.post("/api/v1/score_wallets", response_model=WalletScoreResponse)
    def score_wallets(request: WalletScoreRequest) -> WalletScoreResponse:
        bundle = _require_bundle()
        return score_wallet_request(request=request, bundle=bundle)

    @application.post("/api/v1/score_victim_report", response_model=WalletScoreResponse)
    def score_victim_report(request: VictimReportRequest) -> WalletScoreResponse:
        bundle = _require_bundle()
        tx_df = pd.DataFrame([tx.model_dump() for tx in request.transactions])
        try:
            payload_dict = aggregate_victim_transactions_to_wallet_payload(
                tx_df=tx_df,
                victim_wallet=request.victim_wallet,
                seed_illicit_wallets=request.seed_illicit_wallets,
                exclude_victim_wallet=request.exclude_victim_wallet,
                trace_id=request.trace_id,
                top_k_drivers=request.top_k_drivers,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        wallet_req = WalletScoreRequest.model_validate(payload_dict)
        return score_wallet_request(request=wallet_req, bundle=bundle)

    return application


app = create_app()
