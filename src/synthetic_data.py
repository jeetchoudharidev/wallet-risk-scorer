"""Synthetic Elliptic++-compatible wallet and edge CSV generator.

Used automatically when ``data/raw/`` contains no Elliptic++ CSV files so the full
training, calibration, API, and dashboard pipeline runs cleanly out of the box.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_SYNTHETIC_DIR, RANDOM_SEED


def _make_btc_address(index: int, seed: int) -> str:
    """Generate a deterministic Bitcoin-style Base58-like address identifier."""
    digest = hashlib.sha256(f"elliptic_synth_{seed}_{index}".encode("utf-8")).hexdigest()
    prefix = "1" if index % 3 != 0 else "bc1q"
    length = 33 if prefix == "1" else 38
    return f"{prefix}{digest[:length]}"


def _draw_archetype_features(
    rng: np.random.Generator,
    archetype: str,
    time_step: int,
    base_block: int,
) -> dict[str, float]:
    """Sample realistic heavy-tailed wallet metrics with non-linear overlap across archetypes.

    Archetypes include hard-negative licit behaviors (high-volume exchanges and rapid
    high-fee arbitrage bots) alongside overlapping retail users, peeling-chain mules,
    and laundering mixers so linear models cannot trivially saturate PR-AUC.
    """
    # Realistic concept drift in later time steps (t >= 38: smurfing & cadence shifts)
    drift_vol = 0.62 if time_step >= 38 else 1.0
    drift_gap = 1.35 if time_step >= 38 else 1.0

    if archetype == "retail_licit":
        n_send = int(rng.integers(0, 10))
        n_recv = int(rng.integers(1, 10))
        if n_send + n_recv == 0:
            n_recv = 1
        total_txs = n_send + n_recv
        btc_recv = float(rng.lognormal(mean=-0.1, sigma=1.25))
        pass_through = float(rng.uniform(0.12, 0.96)) if n_send > 0 else 0.0
        btc_sent = btc_recv * pass_through
        lifetime = int(rng.integers(10, 2000)) if total_txs > 1 else 0
        n_steps = int(min(max(1, rng.poisson(2.2)), 14))
        gap_mean = float(rng.lognormal(mean=3.8, sigma=1.15))
        fee_share_base = float(rng.lognormal(mean=-6.2, sigma=0.75))
        n_counterparties = int(max(1, total_txs - int(rng.integers(0, max(1, total_txs // 2)))))
        n_multi = int(rng.binomial(max(0, n_counterparties - 1), 0.35))

    elif archetype == "arbitrage_licit":
        # Hard negative: fast bursty cadence & high fees, but high repeated counterparties
        n_send = int(rng.integers(6, 36))
        n_recv = int(rng.integers(6, 36))
        total_txs = n_send + n_recv
        btc_recv = float(rng.lognormal(mean=1.4, sigma=0.9))
        pass_through = float(rng.uniform(0.84, 1.05))
        btc_sent = btc_recv * pass_through
        lifetime = int(rng.integers(4, 110))
        n_steps = int(rng.integers(1, 5))
        gap_mean = float(rng.lognormal(mean=1.35, sigma=0.75))
        fee_share_base = float(rng.uniform(0.0028, 0.0145))
        n_counterparties = int(max(2, total_txs * rng.uniform(0.22, 0.48)))
        n_multi = int(max(1, n_counterparties * rng.uniform(0.45, 0.85)))

    elif archetype == "exchange_licit":
        # Hard negative: massive volumes & counterparty counts, longer lifetime
        n_send = int(rng.integers(20, 160))
        n_recv = int(rng.integers(20, 170))
        total_txs = n_send + n_recv
        btc_recv = float(rng.lognormal(mean=3.2, sigma=0.95))
        pass_through = float(rng.uniform(0.75, 1.08))
        btc_sent = btc_recv * pass_through
        lifetime = int(rng.integers(260, 3200))
        n_steps = int(rng.integers(4, 18))
        gap_mean = float(rng.lognormal(mean=2.2, sigma=0.7))
        fee_share_base = float(rng.uniform(0.0003, 0.0045))
        n_counterparties = int(max(10, total_txs * rng.uniform(0.45, 0.82)))
        n_multi = int(n_counterparties * rng.uniform(0.32, 0.65))

    elif archetype == "peel_illicit":
        n_send = int(rng.integers(3, 30))
        n_recv = int(rng.integers(1, 6))
        total_txs = n_send + n_recv
        btc_recv = float(rng.lognormal(mean=1.2, sigma=1.05) * drift_vol)
        pass_through = float(rng.uniform(0.82, 1.02))
        btc_sent = btc_recv * pass_through
        lifetime = int(rng.integers(2, 160))
        n_steps = int(rng.integers(1, 5))
        gap_mean = float(rng.lognormal(mean=1.4, sigma=0.8) * drift_gap)
        fee_share_base = float(rng.uniform(0.0022, 0.0155))
        n_counterparties = int(max(total_txs - 2, rng.integers(3, total_txs + 3)))
        n_multi = int(rng.binomial(max(1, n_counterparties // 4), 0.12))

    else:  # mixer_illicit
        n_send = int(rng.integers(10, 72))
        n_recv = int(rng.integers(10, 68))
        total_txs = n_send + n_recv
        btc_recv = float(rng.lognormal(mean=2.1, sigma=0.95) * drift_vol)
        pass_through = float(rng.uniform(0.84, 1.04))
        btc_sent = btc_recv * pass_through
        lifetime = int(rng.integers(8, 280))
        n_steps = int(rng.integers(1, 6))
        gap_mean = float(rng.lognormal(mean=1.6, sigma=0.8) * drift_gap)
        fee_share_base = float(rng.uniform(0.0018, 0.0135))
        n_counterparties = int(max(total_txs - 2, total_txs * rng.uniform(0.80, 0.99)))
        n_multi = int(rng.binomial(max(1, n_counterparties // 6), 0.08))

    fee_share_base = float(np.clip(fee_share_base, 0.0001, 0.035))
    btc_total = btc_sent + btc_recv
    mean_tx = btc_total / max(1, total_txs)
    dispersion = float(rng.uniform(1.1, 4.5)) if total_txs > 1 else 1.0
    btc_min = mean_tx / dispersion
    btc_max = mean_tx * (dispersion * float(rng.uniform(1.0, 2.2)))
    btc_median = mean_tx * float(rng.uniform(0.75, 1.05))

    sent_mean = btc_sent / max(1, n_send) if n_send > 0 else 0.0
    recv_mean = btc_recv / max(1, n_recv)

    fees_total = btc_total * fee_share_base
    fees_mean = fees_total / max(1, total_txs)
    fees_min = fees_mean * float(rng.uniform(0.4, 0.85))
    fees_max = fees_mean * float(rng.uniform(1.3, 3.2))

    # Realistic sentinel values (-1) for single-transaction wallets lacking inter-tx block gaps
    if total_txs <= 1:
        gap_total = -1.0
        gap_min = -1.0
        gap_max = -1.0
        gap_mean_out = -1.0
        gap_median = -1.0
    else:
        gap_min = max(1.0, gap_mean * float(rng.uniform(0.15, 0.55)))
        gap_max = max(gap_min + 1.0, gap_mean * float(rng.uniform(1.6, 3.8)))
        gap_median = gap_mean * float(rng.uniform(0.75, 1.05))
        gap_total = gap_mean * max(1, total_txs - 1)
        gap_mean_out = gap_mean

    first_block = base_block + int(rng.integers(0, 1200))
    last_block = first_block + lifetime

    return {
        "num_txs_as_sender": float(n_send),
        "num_txs_as_receiver": float(n_recv),
        "first_block_appeared_in": float(first_block),
        "last_block_appeared_in": float(last_block),
        "lifetime_in_blocks": float(lifetime),
        "num_timesteps_appeared_in": float(n_steps),
        "btc_transacted_total": round(btc_total, 6),
        "btc_transacted_min": round(btc_min, 6),
        "btc_transacted_max": round(btc_max, 6),
        "btc_transacted_mean": round(mean_tx, 6),
        "btc_transacted_median": round(btc_median, 6),
        "btc_sent_total": round(btc_sent, 6),
        "btc_sent_min": round(sent_mean * 0.5 if n_send > 0 else -1.0, 6),
        "btc_sent_max": round(sent_mean * 2.1 if n_send > 0 else -1.0, 6),
        "btc_sent_mean": round(sent_mean, 6),
        "btc_sent_median": round(sent_mean * 0.9, 6),
        "btc_received_total": round(btc_recv, 6),
        "btc_received_min": round(recv_mean * 0.5, 6),
        "btc_received_max": round(recv_mean * 2.2, 6),
        "btc_received_mean": round(recv_mean, 6),
        "btc_received_median": round(recv_mean * 0.92, 6),
        "fees_total": round(fees_total, 6),
        "fees_min": round(fees_min, 6),
        "fees_max": round(fees_max, 6),
        "fees_mean": round(fees_mean, 6),
        "fees_median": round(fees_mean * 0.9, 6),
        "fees_as_share_total": round(fee_share_base, 6),
        "fees_as_share_min": round(fee_share_base * 0.5, 6),
        "fees_as_share_max": round(fee_share_base * float(rng.uniform(1.4, 3.0)), 6),
        "fees_as_share_mean": round(fee_share_base * 1.05, 6),
        "fees_as_share_median": round(fee_share_base * 0.95, 6),
        "blocks_btwn_txs_total": round(gap_total, 4),
        "blocks_btwn_txs_min": round(gap_min, 4),
        "blocks_btwn_txs_max": round(gap_max, 4),
        "blocks_btwn_txs_mean": round(gap_mean_out, 4),
        "blocks_btwn_txs_median": round(gap_median, 4),
        "num_addr_transacted_multiple": float(n_multi),
        "transacted_w_address_total": float(n_counterparties),
        "transacted_w_address_min": 1.0,
        "transacted_w_address_max": float(max(1, total_txs // max(1, n_counterparties) + 1)),
        "transacted_w_address_mean": round(total_txs / max(1, n_counterparties), 4),
        "transacted_w_address_median": 1.0,
    }


def generate_synthetic_elliptic_dataset(
    output_dir: Path | None = None,
    n_wallets: int = 8000,
    n_timesteps: int = 49,
    seed: int = RANDOM_SEED,
) -> dict[str, Path]:
    """Generate realistic Elliptic++-compatible wallet feature, class, and edge CSVs.

    Returns a dictionary mapping logical dataset file names to generated CSV paths.
    """
    target_dir = Path(output_dir) if output_dir is not None else DATA_SYNTHETIC_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    records: list[dict[str, float | int | str]] = []
    class_rows: list[dict[str, str]] = []
    step_to_wallets: dict[int, list[tuple[str, str]]] = {t: [] for t in range(1, n_timesteps + 1)}

    wallets_per_step = np.full(n_timesteps, n_wallets // n_timesteps, dtype=int)
    wallets_per_step[: n_wallets % n_timesteps] += 1

    global_idx = 0
    for step_idx in range(1, n_timesteps + 1):
        base_block = 390000 + (step_idx - 1) * 2016
        count = int(wallets_per_step[step_idx - 1])
        for _ in range(count):
            address = _make_btc_address(global_idx, seed)
            global_idx += 1

            p = rng.random()
            if p < 0.065:
                raw_class = "1"  # illicit
                if rng.random() < 0.03:
                    # Realistic borderline/noisy illicit entity
                    archetype = "retail_licit"
                else:
                    archetype = "peel_illicit" if rng.random() < 0.62 else "mixer_illicit"
            elif p < 0.62:
                raw_class = "2"  # licit
                if rng.random() < 0.015:
                    # Realistic borderline/noisy false-alarm licit entity
                    archetype = "peel_illicit"
                else:
                    r_l = rng.random()
                    if r_l < 0.68:
                        archetype = "retail_licit"
                    elif r_l < 0.84:
                        archetype = "arbitrage_licit"
                    else:
                        archetype = "exchange_licit"
            else:
                raw_class = "3"  # unknown / unlabeled
                u_draw = rng.random()
                if u_draw < 0.08:
                    archetype = "peel_illicit"
                elif u_draw < 0.22:
                    archetype = "arbitrage_licit"
                elif u_draw < 0.34:
                    archetype = "exchange_licit"
                else:
                    archetype = "retail_licit"

            feats = _draw_archetype_features(rng, archetype, step_idx, base_block)
            row: dict[str, float | int | str] = {
                "address": address,
                "Time step": step_idx,
                **feats,
            }
            records.append(row)
            class_rows.append({"address": address, "class": raw_class})
            step_to_wallets[step_idx].append((address, raw_class))

    features_df = pd.DataFrame(records)
    classes_df = pd.DataFrame(class_rows)

    # Inject occasional NaN values (mimicking real blockchain scraper gaps) on non-id columns
    nan_mask = rng.random(len(features_df)) < 0.015
    features_df.loc[nan_mask, "fees_as_share_max"] = np.nan

    # Generate realistic wallet-to-wallet directed transaction graph (AddrAddr_edgelist.csv)
    edges: set[tuple[str, str]] = set()
    for step_idx in range(1, n_timesteps + 1):
        current_nodes = step_to_wallets[step_idx]
        past_window_nodes = [
            item
            for t_prev in range(max(1, step_idx - 2), step_idx + 1)
            for item in step_to_wallets[t_prev]
        ]
        if len(current_nodes) < 2 or len(past_window_nodes) < 2:
            continue

        illicit_curr = [addr for addr, cls in current_nodes if cls == "1"]
        unknown_pool = [addr for addr, cls in past_window_nodes if cls == "3"]
        licit_pool = [addr for addr, cls in past_window_nodes if cls == "2"]
        illicit_pool = [addr for addr, cls in past_window_nodes if cls == "1"]
        all_pool = [addr for addr, _ in past_window_nodes]

        # Build 1-3 hop laundering chains from illicit wallets through intermediaries
        for src in illicit_curr:
            hop_target_pool = illicit_pool + unknown_pool
            if len(hop_target_pool) >= 2:
                n_out = int(rng.integers(1, 4))
                chosen = rng.choice(hop_target_pool, size=min(n_out, len(hop_target_pool)), replace=False)
                for dst in chosen:
                    if dst != src:
                        edges.add((src, str(dst)))
                        if rng.random() < 0.55 and licit_pool:
                            exit_node = str(rng.choice(licit_pool))
                            if exit_node != str(dst):
                                edges.add((str(dst), exit_node))

        # Background licit & unknown wallet-to-wallet traffic
        n_bg_edges = int(len(current_nodes) * 1.45)
        src_choices = rng.choice([addr for addr, _ in current_nodes], size=n_bg_edges, replace=True)
        dst_choices = rng.choice(all_pool, size=n_bg_edges, replace=True)
        for s, d in zip(src_choices, dst_choices):
            if s != d:
                edges.add((str(s), str(d)))

    edges_df = pd.DataFrame(sorted(edges), columns=["input_address", "output_address"])

    features_path = target_dir / "wallets_features.csv"
    classes_path = target_dir / "wallets_classes.csv"
    edges_path = target_dir / "AddrAddr_edgelist.csv"

    features_df.to_csv(features_path, index=False)
    classes_df.to_csv(classes_path, index=False)
    edges_df.to_csv(edges_path, index=False)

    return {
        "features": features_path,
        "classes": classes_path,
        "edges": edges_path,
    }
