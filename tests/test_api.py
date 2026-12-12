"""End-to-end FastAPI TestClient contract tests for Member 3 Risk Scoring API."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from api.main import create_app


def _sample_request_payload() -> dict:
    return {
        "trace_id": "trace-contract-test-001",
        "top_k_drivers": 5,
        "seed_illicit_wallets": ["1SeedIllicitWallet00000000000001"],
        "edges": [
            {"source": "1SeedIllicitWallet00000000000001", "target": "1MuleHopOneWallet000000000000002"},
            {"source": "1MuleHopOneWallet000000000000002", "target": "1IntermediaryHopTwo0000000000003"},
        ],
        "wallets": [
            {
                "wallet_address": "1BenignRetailIsolated00000000004",
                "time_step": 48,
                "m1_graph_context": {"in_degree": 0, "out_degree": 1},
                "features": {
                    "num_txs_as_sender": 1.0,
                    "num_txs_as_receiver": 0.0,
                    "lifetime_in_blocks": 0.0,
                    "num_timesteps_appeared_in": 1.0,
                    "btc_transacted_total": 0.0399,
                    "btc_transacted_min": 0.0399,
                    "btc_transacted_max": 0.0399,
                    "btc_transacted_mean": 0.0399,
                    "btc_transacted_median": 0.0399,
                    "btc_sent_total": 0.0399,
                    "btc_sent_mean": 0.0399,
                    "btc_received_total": 0.0,
                    "btc_received_mean": 0.0,
                    "fees_total": 0.0326,
                    "fees_mean": 0.0326,
                    "fees_median": 0.0326,
                    "fees_as_share_mean": 0.0000089,
                    "fees_as_share_max": 0.0000089,
                    "blocks_btwn_txs_mean": 0.0,
                    "blocks_btwn_txs_median": 0.0,
                    "blocks_btwn_txs_min": 0.0,
                    "blocks_btwn_txs_max": 0.0,
                    "num_addr_transacted_multiple": 0.0,
                    "transacted_w_address_total": 58.0,
                    "transacted_w_address_mean": 1.0,
                },
            },
            {
                "wallet_address": "1MuleHopOneWallet000000000000002",
                "time_step": 44,
                "m1_graph_context": {"in_degree": 1, "out_degree": 1},
                "m2_cluster_context": {
                    "cluster_id": "CL-99",
                    "intermediary_role": "peel_chain",
                    "cluster_suspicion_score": 0.91,
                },
                "features": {
                    "num_txs_as_sender": 1.0,
                    "num_txs_as_receiver": 1.0,
                    "lifetime_in_blocks": 1.0,
                    "num_timesteps_appeared_in": 1.0,
                    "btc_transacted_total": 0.014,
                    "btc_transacted_min": 0.007,
                    "btc_transacted_max": 0.007,
                    "btc_transacted_mean": 0.007,
                    "btc_transacted_median": 0.007,
                    "btc_sent_total": 0.007,
                    "btc_sent_mean": 0.0035,
                    "btc_received_total": 0.007,
                    "btc_received_mean": 0.0035,
                    "fees_total": 0.0229,
                    "fees_mean": 0.01145,
                    "fees_median": 0.01145,
                    "fees_as_share_mean": 0.0001627,
                    "fees_as_share_max": 0.0001911,
                    "blocks_btwn_txs_mean": 1.0,
                    "blocks_btwn_txs_median": 1.0,
                    "blocks_btwn_txs_min": 1.0,
                    "blocks_btwn_txs_max": 1.0,
                    "num_addr_transacted_multiple": 0.0,
                    "transacted_w_address_total": 2.0,
                    "transacted_w_address_mean": 1.0,
                },
            },
            {
                "wallet_address": "1IntermediaryHopTwo0000000000003",
                "time_step": 44,
                "m1_graph_context": {"in_degree": 1, "out_degree": 1},
                "m2_cluster_context": {"cluster_id": "CL-99", "intermediary_role": "mule"},
                "features": {
                    "num_txs_as_sender": 1.0,
                    "num_txs_as_receiver": 1.0,
                    "lifetime_in_blocks": 1.0,
                    "num_timesteps_appeared_in": 1.0,
                    "btc_transacted_total": 0.003436,
                    "btc_transacted_min": 0.001718,
                    "btc_transacted_max": 0.001718,
                    "btc_transacted_mean": 0.001718,
                    "btc_transacted_median": 0.001718,
                    "btc_sent_total": 0.001718,
                    "btc_sent_mean": 0.000859,
                    "btc_received_total": 0.001718,
                    "btc_received_mean": 0.000859,
                    "fees_total": 0.02354,
                    "fees_mean": 0.01177,
                    "fees_median": 0.01177,
                    "fees_as_share_mean": 0.000024,
                    "fees_as_share_max": 0.000047,
                    "blocks_btwn_txs_mean": 1.0,
                    "blocks_btwn_txs_median": 1.0,
                    "blocks_btwn_txs_min": 1.0,
                    "blocks_btwn_txs_max": 1.0,
                    "num_addr_transacted_multiple": 0.0,
                    "transacted_w_address_total": 2.0,
                    "transacted_w_address_mean": 1.0,
                },
            },
        ],
    }


def test_health_and_model_metrics_endpoints() -> None:
    """Verify GET /health and GET /api/v1/model_metrics against persisted artifacts."""
    with TestClient(create_app()) as client:
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["status"] == "ok"
        assert h_data["artifacts_loaded"] is True
        assert h_data["winning_model"] in {"LR", "RF", "XGBoost", "LightGBM", "GCN"}

        m_resp = client.get("/api/v1/model_metrics")
        assert m_resp.status_code == 200
        m_data = m_resp.json()
        assert m_data["winning_model"] == m_data["ranking_by_val_pr_auc"][0]
        assert m_data["scoring_config"]["alpha"] == 0.75
        assert m_data["scoring_config"]["gamma"] == 0.65
        assert len(m_data["global_shap_importance"]) > 0


def test_score_wallets_end_to_end_contract() -> None:
    """Verify POST /api/v1/score_wallets returns sorted M4-ready risk scores and SHAP drivers."""
    with TestClient(create_app()) as client:
        resp = client.post("/api/v1/score_wallets", json=_sample_request_payload())
        assert resp.status_code == 200
        data = resp.json()

        assert data["trace_id"] == "trace-contract-test-001"
        assert data["scoring_params"]["alpha"] == 0.75
        assert data["scoring_params"]["gamma"] == 0.65
        assert data["summary"]["total_wallets"] == 3

        results = data["results"]
        assert len(results) == 3
        scores = [r["risk_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

        by_addr = {r["wallet_address"]: r for r in results}
        mule = by_addr["1MuleHopOneWallet000000000000002"]
        hop2 = by_addr["1IntermediaryHopTwo0000000000003"]
        retail = by_addr["1BenignRetailIsolated00000000004"]

        assert mule["bfs_hop_distance"] == 1
        assert abs(mule["proximity_score"] - 0.65) < 1e-6
        assert mule["m2_cluster_id"] == "CL-99"
        assert mule["m2_intermediary_role"] == "peel_chain"
        assert hop2["bfs_hop_distance"] == 2
        assert abs(hop2["proximity_score"] - (0.65**2)) < 1e-6
        assert retail["bfs_hop_distance"] is None
        assert retail["proximity_score"] == 0.0
        assert mule["risk_score"] > retail["risk_score"]

        for r in results:
            assert 0.0 <= r["raw_probability"] <= 1.0
            assert 0.0 <= r["calibrated_probability"] <= 1.0
            assert 0.0 <= r["risk_score"] <= 100.0
            assert r["risk_band"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
            assert r["m4_recommended_action"] in {
                "ROUTINE_CLEARANCE",
                "ENHANCED_MONITORING",
                "PRIORITY_ATTRIBUTION",
                "IMMEDIATE_VASP_ESCALATION",
            }
            assert len(r["top_risk_drivers"]) == 5
            assert len(r["narrative_summary"]) > 10


def test_score_wallets_rejects_invalid_and_extra_fields() -> None:
    """Verify strict Pydantic v2 validation rejects empty lists, duplicates, and extra keys."""
    with TestClient(create_app()) as client:
        # Empty wallets
        bad_empty = _sample_request_payload()
        bad_empty["wallets"] = []
        assert client.post("/api/v1/score_wallets", json=bad_empty).status_code == 422

        # Unknown extra field rejected under extra="forbid"
        bad_extra = _sample_request_payload()
        bad_extra["unexpected_field"] = "forbidden"
        assert client.post("/api/v1/score_wallets", json=bad_extra).status_code == 422

        # Duplicate wallet address rejected
        bad_dup = _sample_request_payload()
        bad_dup["wallets"].append(bad_dup["wallets"][0])
        assert client.post("/api/v1/score_wallets", json=bad_dup).status_code == 422


def test_missing_artifacts_returns_degraded_and_503(tmp_path: Path) -> None:
    """Verify graceful degraded health status and 503 response when artifacts are absent."""
    empty_artifacts = tmp_path / "missing_artifacts"
    empty_artifacts.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(artifacts_dir=empty_artifacts)) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["artifacts_loaded"] is False

        m = client.get("/api/v1/model_metrics")
        assert m.status_code == 503

        s = client.post("/api/v1/score_wallets", json=_sample_request_payload())
        assert s.status_code == 503


def test_score_victim_report_endpoint_ranks_suspects() -> None:
    """Verify POST /api/v1/score_victim_report aggregates raw victim txs and ranks suspects."""
    victim_payload = {
        "trace_id": "trace-victim-report-test",
        "victim_wallet": "1VictimWalletAddr000000000000001",
        "exclude_victim_wallet": True,
        "top_k_drivers": 5,
        "transactions": [
            {
                "tx_hash": "tx1",
                "from_address": "1VictimWalletAddr000000000000001",
                "to_address": "1AttackerCollector0000000000002",
                "amount_btc": 0.014,
                "fee_btc": 0.01145,
                "block_number": 841200,
            },
            {
                "tx_hash": "tx2",
                "from_address": "1AttackerCollector0000000000002",
                "to_address": "1SuspectMuleHopOne0000000000003",
                "amount_btc": 0.007,
                "fee_btc": 0.01145,
                "block_number": 841201,
            },
            {
                "tx_hash": "tx3",
                "from_address": "1SuspectMuleHopOne0000000000003",
                "to_address": "1ExitDepositAddr000000000000004",
                "amount_btc": 0.0034,
                "fee_btc": 0.01177,
                "block_number": 841202,
            },
        ],
    }
    with TestClient(create_app()) as client:
        resp = client.post("/api/v1/score_victim_report", json=victim_payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["trace_id"] == "trace-victim-report-test"
        addrs = [r["wallet_address"] for r in data["results"]]
        assert "1VictimWalletAddr000000000000001" not in addrs
        assert set(addrs) == {
            "1AttackerCollector0000000000002",
            "1SuspectMuleHopOne0000000000003",
            "1ExitDepositAddr000000000000004",
        }
        scores = [r["risk_score"] for r in data["results"]]
        assert scores == sorted(scores, reverse=True)
        assert len(data["results"][0]["top_risk_drivers"]) == 5
