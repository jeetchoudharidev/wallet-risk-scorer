"""Unit and invariant tests for temporal leakage, preprocessing, calibration, scoring, and SHAP."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.calibrate_and_score import (
    compute_bfs_proximity,
    compute_composite_risk_score,
    fit_best_calibrator_on_validation,
    score_wallet_batch,
)
from src.config import ALPHA, CLASS_UNKNOWN, GAMMA, TRAIN_MAX_TIMESTEP, get_m4_action, get_risk_band
from src.data_loader import load_elliptic_data, map_elliptic_label
from src.explain import WalletExplainer
from src.feature_engineering import (
    SENTINEL_FLAG_COLUMNS,
    WalletFeaturePipeline,
    aggregate_victim_transactions_to_wallet_payload,
    engineer_raw_features,
)
from src.synthetic_data import generate_synthetic_elliptic_dataset


def test_label_mapping_and_strict_temporal_split(tmp_path: Path) -> None:
    """Verify Elliptic++ label mapping, unlabeled filtering, and strict time-step ordering."""
    assert map_elliptic_label("1") == 1
    assert map_elliptic_label("2") == 0
    assert map_elliptic_label("3") == CLASS_UNKNOWN
    assert map_elliptic_label("unknown") == CLASS_UNKNOWN
    assert map_elliptic_label(np.nan) == CLASS_UNKNOWN

    synth_dir = tmp_path / "synth"
    generate_synthetic_elliptic_dataset(output_dir=synth_dir, n_wallets=1500, seed=7)
    loaded = load_elliptic_data(raw_dir=tmp_path / "empty_raw", synthetic_dir=synth_dir)

    df = loaded.wallets_df
    ts = df["time_step"].to_numpy()
    labels = df["label"].to_numpy()

    assert loaded.source_mode == "synthetic_fallback"
    assert loaded.train_mask.any() and loaded.val_mask.any() and loaded.test_mask.any()

    # No unlabeled rows may enter any supervised mask
    assert np.all(labels[loaded.train_mask] != CLASS_UNKNOWN)
    assert np.all(labels[loaded.val_mask] != CLASS_UNKNOWN)
    assert np.all(labels[loaded.test_mask] != CLASS_UNKNOWN)

    # Strict chronological boundaries
    assert ts[loaded.train_mask].max() < ts[loaded.val_mask].min()
    assert ts[loaded.val_mask].max() < ts[loaded.test_mask].min()

    # Disjoint wallet address sets across splits (no entity leakage)
    train_addrs = set(df.loc[loaded.train_mask, "address"])
    val_addrs = set(df.loc[loaded.val_mask, "address"])
    test_addrs = set(df.loc[loaded.test_mask, "address"])
    assert train_addrs.isdisjoint(val_addrs)
    assert train_addrs.isdisjoint(test_addrs)
    assert val_addrs.isdisjoint(test_addrs)


def test_zero_temporal_leakage_in_preprocessing_and_graph_features(tmp_path: Path) -> None:
    """Perturbing validation/test features and future edges must leave train transforms bit-identical."""
    synth_dir = tmp_path / "synth"
    generate_synthetic_elliptic_dataset(output_dir=synth_dir, n_wallets=1200, seed=11)
    loaded = load_elliptic_data(raw_dir=tmp_path / "empty_raw", synthetic_dir=synth_dir)

    pipe_orig = WalletFeaturePipeline()
    raw_orig, X_orig = pipe_orig.fit_transform(loaded.wallets_df, loaded.edges_df, loaded.train_mask)

    # Mutate ONLY future wallets (time_step > TRAIN_MAX_TIMESTEP) and add future-connected edges
    df_mut = loaded.wallets_df.copy()
    future_rows = df_mut["time_step"] > TRAIN_MAX_TIMESTEP
    df_mut.loc[future_rows, "btc_transacted_total"] = 999999.0
    df_mut.loc[future_rows, "fees_total"] = 5000.0
    df_mut.loc[future_rows, "num_txs_as_sender"] = 4000.0

    train_addr = str(df_mut.loc[loaded.train_mask, "address"].iloc[0])
    test_addr = str(df_mut.loc[loaded.test_mask, "address"].iloc[0])
    extra_future_edges = pd.DataFrame(
        [
            {"source": train_addr, "target": test_addr},
            {"source": test_addr, "target": train_addr},
        ]
    )
    edges_mut = pd.concat([loaded.edges_df, extra_future_edges], ignore_index=True)

    pipe_mut = WalletFeaturePipeline()
    raw_mut, X_mut = pipe_mut.fit_transform(df_mut, edges_mut, loaded.train_mask)

    assert pipe_orig.medians == pipe_mut.medians
    assert np.allclose(pipe_orig.scaler.center_, pipe_mut.scaler.center_)
    assert np.allclose(pipe_orig.scaler.scale_, pipe_mut.scaler.scale_)
    assert np.allclose(
        raw_orig.loc[loaded.train_mask].to_numpy(dtype=float),
        raw_mut.loc[loaded.train_mask].to_numpy(dtype=float),
        equal_nan=True,
    )
    assert np.allclose(X_orig[loaded.train_mask], X_mut[loaded.train_mask])


def test_sentinel_flags_log1p_and_no_nans() -> None:
    """Verify sentinel flags activate on -1/NaN/inf and scaled output contains no NaN or inf."""
    df = pd.DataFrame(
        [
            {
                "address": "w_sentinel",
                "time_step": 5,
                "num_txs_as_sender": 1.0,
                "num_txs_as_receiver": 0.0,
                "lifetime_in_blocks": 0.0,
                "num_timesteps_appeared_in": 1.0,
                "btc_transacted_total": 1.5,
                "btc_transacted_min": -1.0,
                "btc_transacted_max": 1.5,
                "btc_transacted_mean": 1.5,
                "btc_sent_total": 1.5,
                "btc_received_total": 0.0,
                "fees_total": 0.002,
                "fees_mean": 0.002,
                "fees_as_share_mean": 0.0013,
                "fees_as_share_max": np.nan,
                "blocks_btwn_txs_mean": -1.0,
                "blocks_btwn_txs_min": -1.0,
                "blocks_btwn_txs_max": -1.0,
                "num_addr_transacted_multiple": 0.0,
                "transacted_w_address_total": np.inf,
            },
            {
                "address": "w_normal",
                "time_step": 6,
                "num_txs_as_sender": 4.0,
                "num_txs_as_receiver": 4.0,
                "lifetime_in_blocks": 120.0,
                "num_timesteps_appeared_in": 2.0,
                "btc_transacted_total": 12.0,
                "btc_transacted_min": 0.5,
                "btc_transacted_max": 4.0,
                "btc_transacted_mean": 1.5,
                "btc_sent_total": 6.0,
                "btc_received_total": 6.0,
                "fees_total": 0.02,
                "fees_mean": 0.0025,
                "fees_as_share_mean": 0.0016,
                "fees_as_share_max": 0.003,
                "blocks_btwn_txs_mean": 15.0,
                "blocks_btwn_txs_min": 4.0,
                "blocks_btwn_txs_max": 30.0,
                "num_addr_transacted_multiple": 2.0,
                "transacted_w_address_total": 6.0,
            },
        ]
    )
    raw = engineer_raw_features(df, edges_df=None, causal_by_timestep=True)
    for col in SENTINEL_FLAG_COLUMNS:
        assert raw.loc[0, col] == 1.0
        assert raw.loc[1, col] == 0.0

    pipe = WalletFeaturePipeline()
    _, X_scaled = pipe.fit_transform(df, edges_df=None, train_mask=np.array([True, True]))
    assert np.all(np.isfinite(X_scaled))


def test_validation_calibration_bounds_and_monotonicity() -> None:
    """Verify validation-fitted Platt/Isotonic calibrators return bounded monotonic probabilities."""
    rng = np.random.default_rng(123)
    p_val = rng.uniform(0.01, 0.99, size=400)
    y_val = (rng.random(400) < p_val).astype(int)

    calibrator, method, metrics = fit_best_calibrator_on_validation(p_val, y_val)
    assert method in {"isotonic", "platt"}
    assert "uncalibrated" in metrics and "platt" in metrics and "isotonic" in metrics

    probe = np.array([0.0, 1e-6, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0 - 1e-6, 1.0])
    cal_out = calibrator.predict_proba_1d(probe)
    assert np.all(np.isfinite(cal_out))
    assert np.all((cal_out >= 0.0) & (cal_out <= 1.0))
    assert np.all(np.diff(cal_out) >= -1e-9)


def test_bfs_proximity_and_composite_score_math() -> None:
    """Verify exact BFS hop distances, gamma=0.65 decay, alpha=0.75 blend, and band cutoffs."""
    edges = [
        ("seed_illicit", "hop_1"),
        ("hop_1", "hop_2"),
        ("hop_2", "hop_3"),
    ]
    targets = ["seed_illicit", "hop_1", "hop_2", "hop_3", "isolated"]
    bfs = compute_bfs_proximity(
        target_addresses=targets,
        edges=edges,
        seed_illicit_wallets=["seed_illicit"],
        gamma=GAMMA,
        max_hops=4,
    )

    assert bfs["seed_illicit"] == (0, "seed_illicit", pytest.approx(1.0))
    assert bfs["hop_1"] == (1, "seed_illicit", pytest.approx(0.65))
    assert bfs["hop_2"] == (2, "seed_illicit", pytest.approx(0.65**2))
    assert bfs["hop_3"] == (3, "seed_illicit", pytest.approx(0.65**3))
    assert bfs["isolated"] == (None, None, 0.0)

    # Exact formula check: 100 * (0.75 * 0.80 + 0.25 * 0.65) = 76.25 -> CRITICAL
    score, band, action = compute_composite_risk_score(0.80, 0.65, alpha=ALPHA)
    assert score == pytest.approx(76.25)
    assert band == "CRITICAL"
    assert action == "IMMEDIATE_VASP_ESCALATION"

    # Boundary band checks
    assert get_risk_band(0.0) == "LOW"
    assert get_risk_band(24.99) == "LOW"
    assert get_risk_band(25.0) == "MEDIUM"
    assert get_risk_band(49.99) == "MEDIUM"
    assert get_risk_band(50.0) == "HIGH"
    assert get_risk_band(74.99) == "HIGH"
    assert get_risk_band(75.0) == "CRITICAL"
    assert get_risk_band(100.0) == "CRITICAL"
    assert get_m4_action("LOW") == "ROUTINE_CLEARANCE"

    batch = score_wallet_batch(
        addresses=["hop_1", "isolated"],
        raw_probs=np.array([0.8, 0.1]),
        calibrator=None,
        edges=edges,
        seed_illicit_wallets=["seed_illicit"],
    )
    assert batch[0].risk_score == pytest.approx(76.25)
    assert batch[1].risk_score == pytest.approx(7.5)
    assert batch[1].bfs_hop_distance is None


def test_treeshap_explainer_outputs_investigator_drivers(tmp_path: Path) -> None:
    """Verify TreeSHAP produces ordered local drivers and plain-English summaries."""
    synth_dir = tmp_path / "synth"
    generate_synthetic_elliptic_dataset(output_dir=synth_dir, n_wallets=600, seed=19)
    loaded = load_elliptic_data(raw_dir=tmp_path / "empty_raw", synthetic_dir=synth_dir)

    pipe = WalletFeaturePipeline()
    raw_df, X_all = pipe.fit_transform(loaded.wallets_df, loaded.edges_df, loaded.train_mask)
    y_all = loaded.wallets_df["label"].to_numpy()

    model = XGBClassifier(n_estimators=25, max_depth=3, random_state=42, eval_metric="aucpr")
    model.fit(X_all[loaded.train_mask], y_all[loaded.train_mask])

    explainer = WalletExplainer(
        model=model,
        feature_columns=pipe.feature_columns,
        model_name="XGBoost",
        background_X=X_all[loaded.train_mask],
    )
    drivers_list, narratives = explainer.explain_batch(
        X_scaled=X_all[loaded.val_mask][:3],
        raw_features_df=raw_df.loc[loaded.val_mask].iloc[:3],
        top_k=5,
        bfs_hops=[1, None, 2],
        m2_roles=["peel_chain", None, "mixer"],
    )
    assert len(drivers_list) == 3
    assert len(narratives) == 3
    for drivers, narrative in zip(drivers_list, narratives):
        assert len(drivers) == 5
        assert all(np.isfinite(d.shap_value) for d in drivers)
        assert all(d.direction in {"increases_risk", "mitigates_risk"} for d in drivers)
        assert len(narrative) > 15


def test_aggregate_victim_transactions_builds_valid_wallet_payload() -> None:
    """Verify victim CSV/table aggregation computes edges, seeds, and wallet features."""
    tx_df = pd.DataFrame(
        [
            {
                "tx_hash": "h1",
                "from_address": "victim_1",
                "to_address": "attacker_seed",
                "amount_btc": 0.5,
                "fee_btc": 0.002,
                "block_number": 840000,
            },
            {
                "tx_hash": "h2",
                "from_address": "attacker_seed",
                "to_address": "mule_1",
                "amount_btc": 0.49,
                "fee_btc": 0.003,
                "block_number": 840001,
            },
        ]
    )
    payload = aggregate_victim_transactions_to_wallet_payload(
        tx_df=tx_df,
        victim_wallet="victim_1",
        exclude_victim_wallet=True,
    )
    assert payload["seed_illicit_wallets"] == ["attacker_seed"]
    wallet_addrs = {w["wallet_address"] for w in payload["wallets"]}
    assert wallet_addrs == {"attacker_seed", "mule_1"}
    assert len(payload["edges"]) == 2
