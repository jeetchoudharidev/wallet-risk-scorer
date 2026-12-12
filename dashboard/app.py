"""Interactive Streamlit forensic dashboard for Member 3: Wallet Risk Scoring Engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Ensure project root is importable when invoked via `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import ScoringBundle, load_scoring_bundle, score_wallet_request  # noqa: E402
from api.schemas import WalletScoreRequest, WalletScoreResponse  # noqa: E402
from src.config import ALPHA, GAMMA, MAX_BFS_HOPS  # noqa: E402
from src.feature_engineering import aggregate_victim_transactions_to_wallet_payload  # noqa: E402

SAMPLE_VICTIM_TRANSACTIONS: list[dict[str, Any]] = [
    {
        "tx_hash": "0x9f1a01theft",
        "from_address": "1VictimReportedWallet000000000001",
        "to_address": "1AttackerCollectorSeed0000000002",
        "amount_btc": 0.014,
        "fee_btc": 0.01145,
        "block_number": 841200,
    },
    {
        "tx_hash": "0x9f1a02peel1",
        "from_address": "1AttackerCollectorSeed0000000002",
        "to_address": "1SuspectMuleHopOne00000000000003",
        "amount_btc": 0.007,
        "fee_btc": 0.01145,
        "block_number": 841201,
    },
    {
        "tx_hash": "0x9f1a03peel2",
        "from_address": "1SuspectMuleHopOne00000000000003",
        "to_address": "1SuspectAggregatorHopTwo00000004",
        "amount_btc": 0.0034,
        "fee_btc": 0.01177,
        "block_number": 841202,
    },
    {
        "tx_hash": "0x9f1a04exit1",
        "from_address": "1SuspectAggregatorHopTwo00000004",
        "to_address": "1ExitExchangeDeposit000000000005",
        "amount_btc": 0.0017,
        "fee_btc": 0.01177,
        "block_number": 841203,
    },
    {
        "tx_hash": "0x9f1a05benign",
        "from_address": "1UnrelatedRetailPeerA00000000006",
        "to_address": "1UnrelatedMerchantB00000000007",
        "amount_btc": 0.05,
        "fee_btc": 0.00000045,
        "block_number": 841215,
    },
]

BAND_COLORS: dict[str, str] = {
    "CRITICAL": "#dc2626",
    "HIGH": "#ea580c",
    "MEDIUM": "#d97706",
    "LOW": "#16a34a",
}

PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    "Elliptic++ Laundering Chain (M1/M2 Trace)": {
        "trace_id": "trace-elliptic-2026-001",
        "top_k_drivers": 5,
        "seed_illicit_wallets": ["1RansomSeedSource99xAbC1111111111"],
        "edges": [
            {"source": "1RansomSeedSource99xAbC1111111111", "target": "1EXhtENwBJSvvJ5fKYMj9AtAxVuUY6bHsD"},
            {"source": "1EXhtENwBJSvvJ5fKYMj9AtAxVuUY6bHsD", "target": "1J3zZ7vD1VLpvnRGuZL5g274D8cZWGG61A"},
            {"source": "1J3zZ7vD1VLpvnRGuZL5g274D8cZWGG61A", "target": "121G2kqYPjb84V2GqAL1ScY8Nu9rMEaL3y"},
            {"source": "1EPGpG87Y8XDiBX3LMSHwzPPC3qTNYC3Zd", "target": "121G2kqYPjb84V2GqAL1ScY8Nu9rMEaL3y"},
        ],
        "wallets": [
            {
                "wallet_address": "1EXhtENwBJSvvJ5fKYMj9AtAxVuUY6bHsD",
                "time_step": 44,
                "m1_graph_context": {"in_degree": 1, "out_degree": 1, "hop_distance_to_seed": 1},
                "m2_cluster_context": {
                    "cluster_id": "CL-M2-041",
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
                "wallet_address": "1J3zZ7vD1VLpvnRGuZL5g274D8cZWGG61A",
                "time_step": 44,
                "m1_graph_context": {"in_degree": 1, "out_degree": 1, "hop_distance_to_seed": 2},
                "m2_cluster_context": {
                    "cluster_id": "CL-M2-041",
                    "intermediary_role": "mule",
                    "cluster_suspicion_score": 0.84,
                },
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
            {
                "wallet_address": "121G2kqYPjb84V2GqAL1ScY8Nu9rMEaL3y",
                "time_step": 40,
                "m1_graph_context": {"in_degree": 2, "out_degree": 1, "hop_distance_to_seed": 3},
                "m2_cluster_context": {
                    "cluster_id": "CL-M2-EXCH",
                    "intermediary_role": "exchange",
                    "cluster_suspicion_score": 0.14,
                },
                "features": {
                    "num_txs_as_sender": 1.0,
                    "num_txs_as_receiver": 0.0,
                    "lifetime_in_blocks": 0.0,
                    "num_timesteps_appeared_in": 1.0,
                    "btc_transacted_total": 0.05,
                    "btc_transacted_min": 0.05,
                    "btc_transacted_max": 0.05,
                    "btc_transacted_mean": 0.05,
                    "btc_transacted_median": 0.05,
                    "btc_sent_total": 0.05,
                    "btc_sent_mean": 0.05,
                    "btc_received_total": 0.0,
                    "btc_received_mean": 0.0,
                    "fees_total": 0.0463,
                    "fees_mean": 0.0463,
                    "fees_median": 0.0463,
                    "fees_as_share_mean": 0.0000627,
                    "fees_as_share_max": 0.0000627,
                    "blocks_btwn_txs_mean": 0.0,
                    "blocks_btwn_txs_median": 0.0,
                    "blocks_btwn_txs_min": 0.0,
                    "blocks_btwn_txs_max": 0.0,
                    "num_addr_transacted_multiple": 0.0,
                    "transacted_w_address_total": 28.0,
                    "transacted_w_address_mean": 1.0,
                },
            },
            {
                "wallet_address": "1EPGpG87Y8XDiBX3LMSHwzPPC3qTNYC3Zd",
                "time_step": 48,
                "m1_graph_context": {"in_degree": 0, "out_degree": 1},
                "m2_cluster_context": {"cluster_id": None, "intermediary_role": "retail"},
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
        ],
    },
    "Mixer Aggregation Ring (Single-Tx Sentinel Edge Case)": {
        "trace_id": "trace-mixer-2026-009",
        "top_k_drivers": 5,
        "seed_illicit_wallets": ["1DarkMarketMixerCoreSeed00000000"],
        "edges": [
            {"source": "1DarkMarketMixerCoreSeed00000000", "target": "bc1qmixertumblernode5555555555555"},
            {"source": "bc1qmixertumblernode5555555555555", "target": "1SingleTxDropWallet000000000001"},
        ],
        "wallets": [
            {
                "wallet_address": "bc1qmixertumblernode5555555555555",
                "time_step": 45,
                "m1_graph_context": {"in_degree": 18, "out_degree": 21},
                "m2_cluster_context": {
                    "cluster_id": "CL-M2-MIX",
                    "intermediary_role": "mixer",
                    "cluster_suspicion_score": 0.93,
                },
                "features": {
                    "num_txs_as_sender": 32,
                    "num_txs_as_receiver": 28,
                    "lifetime_in_blocks": 55,
                    "num_timesteps_appeared_in": 2,
                    "btc_transacted_total": 34.6,
                    "btc_transacted_min": 0.18,
                    "btc_transacted_max": 3.4,
                    "btc_transacted_mean": 0.58,
                    "btc_sent_total": 17.1,
                    "btc_received_total": 17.5,
                    "fees_total": 0.29,
                    "fees_mean": 0.0048,
                    "fees_as_share_mean": 0.0084,
                    "fees_as_share_max": 0.014,
                    "blocks_btwn_txs_mean": 1.8,
                    "blocks_btwn_txs_min": 1.0,
                    "blocks_btwn_txs_max": 5.0,
                    "num_addr_transacted_multiple": 0,
                    "transacted_w_address_total": 56,
                },
            },
            {
                "wallet_address": "1SingleTxDropWallet000000000001",
                "time_step": 45,
                "m1_graph_context": {"in_degree": 1, "out_degree": 0},
                "features": {
                    "num_txs_as_sender": 0,
                    "num_txs_as_receiver": 1,
                    "lifetime_in_blocks": 0,
                    "num_timesteps_appeared_in": 1,
                    "btc_transacted_total": 0.45,
                    "btc_transacted_min": 0.45,
                    "btc_transacted_max": 0.45,
                    "btc_transacted_mean": 0.45,
                    "btc_sent_total": 0.0,
                    "btc_received_total": 0.45,
                    "fees_total": 0.0005,
                    "fees_mean": 0.0005,
                    "fees_as_share_mean": 0.0011,
                    "fees_as_share_max": 0.0011,
                    "blocks_btwn_txs_mean": -1.0,
                    "blocks_btwn_txs_min": -1.0,
                    "blocks_btwn_txs_max": -1.0,
                    "num_addr_transacted_multiple": 0,
                    "transacted_w_address_total": 1,
                },
            },
        ],
    },
}


@st.cache_resource
def _cached_bundle() -> ScoringBundle:
    """Cache loaded model, calibrator, scaler, and explainer across Streamlit reruns."""
    return load_scoring_bundle()


def _render_tournament_and_calibration(bm: dict[str, Any], global_shap: list[dict[str, Any]]) -> None:
    st.subheader("Model Tournament Benchmark (Selected by Validation PR-AUC)")

    rows = []
    for model_name in bm["ranking_by_val_pr_auc"]:
        entry = bm["models"][model_name]
        vm = entry["val_metrics"]
        tm = entry["test_metrics"]
        rows.append(
            {
                "Model": model_name,
                "Winner": "WINNER" if model_name == bm["winning_model"] else "",
                "Family": entry["model_family"],
                "Val PR-AUC": vm["pr_auc"],
                "Val ROC-AUC": vm["roc_auc"],
                "Test PR-AUC": tm["pr_auc"],
                "Test ROC-AUC": tm["roc_auc"],
                "Test F1": tm["f1"],
                "Test Brier": tm["brier_score"],
                "Train Time (s)": entry["train_seconds"],
            }
        )
    bench_df = pd.DataFrame(rows)
    st.dataframe(bench_df, width="stretch", hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        melted = bench_df.melt(
            id_vars=["Model"],
            value_vars=["Val PR-AUC", "Test PR-AUC", "Val ROC-AUC", "Test ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Model Discrimination: Validation vs. Held-Out Test",
            range_y=[0, 1.05],
        )
        fig_bar.update_layout(height=390, legend_title_text="")
        st.plotly_chart(fig_bar, width="stretch")

    with col_right:
        cal = bm["calibration"]
        uncal_curve = cal["test_uncalibrated"]["reliability_curve"]
        cal_curve = cal["test_calibrated"]["reliability_curve"]

        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect Calibration",
                line=dict(dash="dash", color="#64748b"),
            )
        )
        if uncal_curve:
            fig_rel.add_trace(
                go.Scatter(
                    x=[b["mean_predicted_prob"] for b in uncal_curve],
                    y=[b["fraction_of_positives"] for b in uncal_curve],
                    mode="lines+markers",
                    name=f"Uncalibrated (Brier={cal['test_uncalibrated']['brier_score']:.4f})",
                    line=dict(color="#f97316"),
                )
            )
        if cal_curve:
            fig_rel.add_trace(
                go.Scatter(
                    x=[b["mean_predicted_prob"] for b in cal_curve],
                    y=[b["fraction_of_positives"] for b in cal_curve],
                    mode="lines+markers",
                    name=f"{cal['selected_method'].title()} (Brier={cal['test_calibrated']['brier_score']:.4f})",
                    line=dict(color="#2563eb", width=3),
                )
            )
        fig_rel.update_layout(
            title=f"Held-Out Test Reliability Diagram ({cal['selected_method'].title()} Calibration)",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Observed Illicit Fraction",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            height=390,
        )
        st.plotly_chart(fig_rel, width="stretch")

    st.subheader("Global Feature Importance (Mean |SHAP|)")
    if global_shap:
        shap_df = pd.DataFrame(global_shap[:15]).iloc[::-1]
        fig_shap = px.bar(
            shap_df,
            x="mean_abs_shap",
            y="display_name",
            color="family",
            orientation="h",
            title="Top 15 Global Forensic Drivers Across Validation Wallets",
            labels={"mean_abs_shap": "Mean |SHAP Contribution|", "display_name": "Feature", "family": "Feature Family"},
        )
        fig_shap.update_layout(height=450)
        st.plotly_chart(fig_shap, width="stretch")


def _run_scoring_from_payload(
    payload_dict: dict[str, Any],
    bundle: ScoringBundle,
    use_api: bool,
    api_url: str,
) -> WalletScoreResponse:
    req = WalletScoreRequest.model_validate(payload_dict)
    if use_api:
        resp = requests.post(
            f"{api_url.rstrip('/')}/api/v1/score_wallets",
            json=req.model_dump(),
            timeout=15,
        )
        resp.raise_for_status()
        return WalletScoreResponse.model_validate(resp.json())
    return score_wallet_request(req, bundle)


def _render_subgraph(
    selected_addr: str,
    edges: list[dict[str, str]],
    seeds: list[str],
    results_map: dict[str, Any],
) -> go.Figure:
    g = nx.DiGraph()
    for e in edges:
        g.add_edge(e["source"], e["target"])
    if selected_addr not in g:
        g.add_node(selected_addr)

    pos = nx.spring_layout(g, seed=42, k=1.2)
    edge_x, edge_y = [], []
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.8, color="#94a3b8"),
            hoverinfo="none",
            showlegend=False,
        )
    )

    seed_set = set(seeds)
    node_x, node_y, node_color, node_text, node_size, node_symbol = [], [], [], [], [], []
    for node in g.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        res = results_map.get(node)
        if node in seed_set:
            node_color.append("#991b1b")
            node_symbol.append("diamond")
            node_size.append(24)
            node_text.append(f"{node[:18]}...<br>Role: Illicit Seed")
        elif res is not None:
            node_color.append(BAND_COLORS.get(res.risk_band, "#3b82f6"))
            node_symbol.append("star" if node == selected_addr else "circle")
            node_size.append(26 if node == selected_addr else 18)
            node_text.append(
                f"{node[:18]}...<br>Score: {res.risk_score:.1f} ({res.risk_band})<br>"
                f"Cal Prob: {res.calibrated_probability:.3f} | Hop: {res.bfs_hop_distance}"
            )
        else:
            node_color.append("#64748b")
            node_symbol.append("circle")
            node_size.append(14)
            node_text.append(f"{node[:18]}...<br>Context Node")

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=[n[:12] + ".." for n in g.nodes()],
            textposition="top center",
            hovertext=node_text,
            hoverinfo="text",
            marker=dict(
                size=node_size,
                color=node_color,
                symbol=node_symbol,
                line=dict(width=2, color="#ffffff"),
            ),
            showlegend=False,
        )
    )
    fig.update_layout(
        title=f"Local Tracing Subgraph Centered on {selected_addr[:22]}...",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=380,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def main() -> None:
    """Render the Streamlit Member 3 Forensic Risk Scoring Dashboard."""
    st.set_page_config(
        page_title="Member 3: AI/ML Wallet Risk Scorer",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("Member 3: AI/ML Wallet Risk Scoring Engine")
    st.caption(
        "Automated Cyber-Fraud Tracing Pipeline: Member 1 (Graph) → Member 2 (Clusters) → "
        "Member 3 (ML + Calibration + BFS Decay + TreeSHAP) → Member 4 (Exchange/VASP Attribution)"
    )

    try:
        bundle = _cached_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python -m src.train_benchmark` first to generate trained artifacts.")
        return

    bm = bundle.benchmark_metrics
    win_name = bm["winning_model"]
    win_val = bm["models"][win_name]["val_metrics"]
    win_test = bm["models"][win_name]["test_metrics"]
    cal_method = bm["calibration"]["selected_method"]

    # Sidebar Controls
    with st.sidebar:
        st.header("Scoring Engine Config")
        st.metric("Winning Model", win_name)
        st.metric("Calibrator (Val-Only)", cal_method.title())
        st.write(f"**Dataset Source:** `{bm['dataset_source']}`")
        st.write(f"**ML Weight (α):** `{ALPHA}`")
        st.write(f"**BFS Decay (γ):** `{GAMMA}` (max `{MAX_BFS_HOPS}` hops)")
        st.divider()
        use_api = st.checkbox("Route live scoring via FastAPI", value=False)
        api_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000", disabled=not use_api)

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Validation PR-AUC", f"{win_val['pr_auc']:.4f}")
    k2.metric("Held-Out Test PR-AUC", f"{win_test['pr_auc']:.4f}")
    k3.metric("Test ROC-AUC", f"{win_test['roc_auc']:.4f}")
    k4.metric(
        "Test Brier (Calibrated)",
        f"{bm['calibration']['test_calibrated']['brier_score']:.4f}",
        delta=f"{bm['calibration']['test_calibrated']['brier_score'] - bm['calibration']['test_uncalibrated']['brier_score']:+.4f}",
        delta_color="inverse",
    )
    k5.metric("Total Training Wallets", f"{bm['split_summary']['total_wallets']:,}")

    tab_bench, tab_triage, tab_deep = st.tabs(
        [
            "1. Tournament & Calibration",
            "2. Live Batch Scoring & M4 Queue",
            "3. Wallet Deep-Dive & TreeSHAP",
        ]
    )

    with tab_bench:
        _render_tournament_and_calibration(
            bm=bm,
            global_shap=bundle.global_shap.get("feature_importance", []),
        )

    with tab_triage:
        st.subheader("Victim Transaction Report & M1/M2 Batch Scoring")
        input_mode = st.radio(
            "Input Mode",
            options=[
                "Upload Victim Transaction Report (CSV)",
                "M1/M2 Preset Scenarios",
                "Custom M1/M2 JSON",
            ],
            horizontal=True,
        )

        active_payload: dict[str, Any] | None = None

        if input_mode == "Upload Victim Transaction Report (CSV)":
            sample_tx_df = pd.DataFrame(SAMPLE_VICTIM_TRANSACTIONS)
            dl_col, up_col = st.columns([1, 2])
            with dl_col:
                st.caption("Need a template? Download and edit the sample victim theft report CSV:")
                st.download_button(
                    label="Download Sample Victim Report CSV",
                    data=sample_tx_df.to_csv(index=False),
                    file_name="sample_victim_transaction_report.csv",
                    mime="text/csv",
                )
            with up_col:
                uploaded_csv = st.file_uploader(
                    "Upload Victim Transaction Report (.csv with from_address, to_address, amount_btc, block_number, fee_btc)",
                    type=["csv"],
                )

            tx_df = pd.read_csv(uploaded_csv) if uploaded_csv is not None else sample_tx_df
            with st.expander(f"Preview Victim Transaction Report ({len(tx_df)} transactions)", expanded=False):
                st.dataframe(tx_df, width="stretch", hide_index=True)

            all_tx_addrs = sorted(
                {
                    str(v).strip()
                    for col_cand in ("from_address", "to_address", "sender", "receiver", "source", "target")
                    if col_cand in tx_df.columns
                    for v in tx_df[col_cand].dropna().tolist()
                    if str(v).strip()
                }
            )
            c_vic, c_seed, c_excl = st.columns([2, 2, 1])
            with c_vic:
                victim_addr = st.selectbox(
                    "Victim Source Wallet (Theft Origin)",
                    options=all_tx_addrs if all_tx_addrs else [""],
                    index=all_tx_addrs.index("1VictimReportedWallet000000000001")
                    if "1VictimReportedWallet000000000001" in all_tx_addrs
                    else 0,
                )
            with c_seed:
                # Default seed to direct recipient(s) of the victim's outgoing transactions
                from_c = next((c for c in ("from_address", "sender", "source") if c in tx_df.columns), None)
                to_c = next((c for c in ("to_address", "receiver", "target") if c in tx_df.columns), None)
                default_seeds = (
                    sorted(
                        {
                            str(x).strip()
                            for x in tx_df.loc[tx_df[from_c].astype(str).str.strip() == victim_addr, to_c]
                            if str(x).strip() and str(x).strip() != victim_addr
                        }
                    )
                    if from_c and to_c
                    else []
                )
                selected_seeds = st.multiselect(
                    "Confirmed / Initial Suspect Seed Wallet(s)",
                    options=all_tx_addrs,
                    default=default_seeds or ([victim_addr] if victim_addr else []),
                )
            with c_excl:
                exclude_victim = st.checkbox("Hide Victim Wallet from Suspect Queue", value=True)

            try:
                active_payload = aggregate_victim_transactions_to_wallet_payload(
                    tx_df=tx_df,
                    victim_wallet=victim_addr,
                    seed_illicit_wallets=selected_seeds,
                    exclude_victim_wallet=exclude_victim,
                    trace_id="victim-report-trace",
                    top_k_drivers=5,
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not parse victim transaction report: {exc}")
                active_payload = None

        elif input_mode == "M1/M2 Preset Scenarios":
            scenario_choice = st.selectbox(
                "Select Forensic Scenario",
                options=list(PRESET_SCENARIOS.keys()),
            )
            active_payload = PRESET_SCENARIOS[scenario_choice]
            with st.expander("Inspect M1/M2 Input Payload", expanded=False):
                st.json(active_payload)

        else:
            default_json = json.dumps(next(iter(PRESET_SCENARIOS.values())), indent=2)
            raw_json = st.text_area("M1/M2 Request JSON", value=default_json, height=320)
            try:
                active_payload = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                st.error(f"Invalid JSON syntax: {exc}")
                active_payload = None

        if active_payload is not None:
            try:
                response = _run_scoring_from_payload(active_payload, bundle, use_api=use_api, api_url=api_url)
                st.session_state["last_payload"] = active_payload
                st.session_state["last_response"] = response
            except Exception as exc:  # noqa: BLE001
                st.error(f"Scoring request failed: {exc}")
                response = None

            if response is not None:
                s = response.summary
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Candidate Wallets", s.total_wallets)
                c2.metric("CRITICAL", s.critical_count)
                c3.metric("HIGH", s.high_count)
                c4.metric("MEDIUM", s.medium_count)
                c5.metric("Max Risk Score", f"{s.max_risk_score:.2f}")

                priority_wallets = [r for r in response.results if r.risk_band in {"CRITICAL", "HIGH"}]
                if priority_wallets:
                    top_focus = priority_wallets[0]
                    st.warning(
                        f"**Priority Investigation Focus ({len(priority_wallets)} High/Critical Wallet(s)):** "
                        f"Focus first on **`{top_focus.wallet_address}`** "
                        f"(Risk Score: **{top_focus.risk_score:.2f}/100** | Band: **{top_focus.risk_band}** | "
                        f"Action: `{top_focus.m4_recommended_action}`). {top_focus.narrative_summary}"
                    )
                elif response.results:
                    top_focus = response.results[0]
                    st.info(
                        f"**Highest-Ranked Wallet:** `{top_focus.wallet_address}` "
                        f"(Risk Score: **{top_focus.risk_score:.2f}/100**, Band: **{top_focus.risk_band}**)."
                    )

                queue_rows = [
                    {
                        "Priority Rank": idx + 1,
                        "Wallet Address": r.wallet_address,
                        "Risk Score": r.risk_score,
                        "Band": r.risk_band,
                        "M4 Action": r.m4_recommended_action,
                        "Calibrated Fraud Prob": r.calibrated_probability,
                        "BFS Hop": f"Hop {r.bfs_hop_distance}" if r.bfs_hop_distance is not None else "Unreachable",
                        "Proximity": r.proximity_score,
                        "Primary Driver": r.top_risk_drivers[0].summary if r.top_risk_drivers else "-",
                        "M2 Cluster": r.m2_cluster_id or "-",
                    }
                    for idx, r in enumerate(response.results)
                ]
                queue_df = pd.DataFrame(queue_rows)
                st.dataframe(queue_df, width="stretch", hide_index=True)

                with st.expander("Export Member 4 (M3 -> M4) JSON Response", expanded=False):
                    resp_json = json.dumps(response.model_dump(), indent=2)
                    st.download_button(
                        label="Download M4 Attribution JSON",
                        data=resp_json,
                        file_name=f"{response.trace_id}_m4_scores.json",
                        mime="application/json",
                    )
                    st.json(response.model_dump())

    with tab_deep:
        st.subheader("Single-Wallet Forensic Inspection & TreeSHAP Attributions")
        last_resp: WalletScoreResponse | None = st.session_state.get("last_response")
        last_payload: dict[str, Any] | None = st.session_state.get("last_payload")
        if last_resp is None or last_payload is None:
            st.info("Score a batch in Tab 2 first to inspect wallet-level TreeSHAP explanations.")
        else:
            addr_options = [r.wallet_address for r in last_resp.results]
            selected_addr = st.selectbox("Select Scored Wallet", options=addr_options)
            selected_res = next(r for r in last_resp.results if r.wallet_address == selected_addr)

            ml_contrib = round(ALPHA * selected_res.calibrated_probability * 100.0, 2)
            prox_contrib = round((1.0 - ALPHA) * selected_res.proximity_score * 100.0, 2)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Composite Risk Score", f"{selected_res.risk_score:.2f} / 100")
            m2.metric("Risk Band", selected_res.risk_band)
            m3.metric("ML Contribution (75%)", f"{ml_contrib:.2f} pts")
            m4.metric("Graph Proximity (25%)", f"{prox_contrib:.2f} pts")

            st.info(f"**Forensic Summary:** {selected_res.narrative_summary}")

            left_col, right_col = st.columns(2)
            with left_col:
                drivers_df = pd.DataFrame([d.model_dump() for d in selected_res.top_risk_drivers]).iloc[::-1]
                if not drivers_df.empty:
                    fig_local = go.Figure(
                        go.Bar(
                            x=drivers_df["shap_value"],
                            y=drivers_df["display_name"],
                            orientation="h",
                            marker_color=[
                                "#ef4444" if v >= 0 else "#0284c7" for v in drivers_df["shap_value"]
                            ],
                            text=[
                                f"{v:+.3f} (raw={rv if rv is not None else 'missing'})"
                                for v, rv in zip(drivers_df["shap_value"], drivers_df["raw_value"])
                            ],
                            textposition="auto",
                        )
                    )
                    fig_local.update_layout(
                        title="Local TreeSHAP Feature Attributions",
                        xaxis_title="SHAP Value (Risk Log-Odds Impact)",
                        yaxis_title="",
                        height=380,
                    )
                    st.plotly_chart(fig_local, width="stretch")

            with right_col:
                results_map = {r.wallet_address: r for r in last_resp.results}
                fig_net = _render_subgraph(
                    selected_addr=selected_addr,
                    edges=last_payload.get("edges", []),
                    seeds=last_payload.get("seed_illicit_wallets", []),
                    results_map=results_map,
                )
                st.plotly_chart(fig_net, width="stretch")


if __name__ == "__main__":
    main()
