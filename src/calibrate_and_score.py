"""Validation-only post-hoc calibration, BFS proximity decay, and 0-100 composite risk scoring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.config import (
    ALPHA,
    GAMMA,
    MAX_BFS_HOPS,
    RANDOM_SEED,
    get_m4_action,
    get_risk_band,
)


class PlattCalibrator:
    """Logistic (Platt) post-hoc probability calibrator fitted on clipped log-odds."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=1000)
        self.method_name = "platt"

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        return logit(clipped).reshape(-1, 1)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        """Fit logistic regression on raw probability log-odds."""
        x_logits = self._to_logits(probs)
        self._lr.fit(x_logits, np.asarray(y_true, dtype=int))
        return self

    def predict_proba_1d(self, probs: np.ndarray) -> np.ndarray:
        """Return calibrated positive-class probabilities bounded in [0.0, 1.0]."""
        x_logits = self._to_logits(probs)
        cal = self._lr.predict_proba(x_logits)[:, 1]
        return np.clip(cal, 0.0, 1.0)


class IsotonicCalibrator:
    """Monotonic Isotonic Regression post-hoc probability calibrator."""

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.method_name = "isotonic"

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibrator":
        """Fit isotonic curve strictly on raw probabilities and binary labels."""
        p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
        self._iso.fit(p_arr, np.asarray(y_true, dtype=int))
        return self

    def predict_proba_1d(self, probs: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities strictly within [0.0, 1.0]."""
        p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
        cal = self._iso.predict(p_arr)
        return np.clip(np.nan_to_num(cal, nan=0.5), 0.0, 1.0)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width [0, 1] probability bins."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y_t) == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)
        count = int(mask.sum())
        if count > 0:
            acc = float(y_t[mask].mean())
            conf = float(y_p[mask].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Compute reliability diagram bin statistics for diagnostics and visualization."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    for i in range(n_bins):
        low, high = float(bin_edges[i]), float(bin_edges[i + 1])
        mask = (y_p >= low) & (y_p <= high if i == n_bins - 1 else y_p < high)
        cnt = int(mask.sum())
        if cnt > 0:
            bins.append(
                {
                    "bin_lower": round(low, 2),
                    "bin_upper": round(high, 2),
                    "mean_predicted_prob": round(float(y_p[mask].mean()), 6),
                    "fraction_of_positives": round(float(y_t[mask].mean()), 6),
                    "count": cnt,
                }
            )
    return bins


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose the classification threshold maximizing F1 on validation predictions."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.10, 0.90, 81):
        preds = (y_p >= thresh).astype(int)
        score = float(f1_score(y_t, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute PR-AUC, ROC-AUC, F1, Precision, Recall, Brier Score, and ECE."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_p >= threshold).astype(int)

    has_both_classes = len(np.unique(y_t)) >= 2
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both_classes else 0.0

    return {
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "f1": round(float(f1_score(y_t, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 6),
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 6),
        "ece": round(compute_ece(y_t, y_p), 6),
        "threshold": round(float(threshold), 4),
        "n_samples": int(len(y_t)),
        "n_illicit": int((y_t == 1).sum()),
    }


def fit_best_calibrator_on_validation(
    p_raw_val: np.ndarray,
    y_val: np.ndarray,
    n_splits: int = 5,
) -> tuple[PlattCalibrator | IsotonicCalibrator, str, dict[str, Any]]:
    """Compare Isotonic and Platt calibration using validation-only cross-fitting.

    Fits strictly on ``(p_raw_val, y_val)`` without accessing training or test labels,
    selects the calibrator minimizing out-of-fold validation Brier score, and refits
    the winning calibrator on the full validation set.
    """
    p_val = np.clip(np.asarray(p_raw_val, dtype=float), 0.0, 1.0)
    y_arr = np.asarray(y_val, dtype=int)

    pos_count = int((y_arr == 1).sum())
    neg_count = int((y_arr == 0).sum())
    effective_splits = max(2, min(n_splits, pos_count, neg_count))

    oof_platt = np.zeros_like(p_val, dtype=float)
    oof_iso = np.zeros_like(p_val, dtype=float)

    if pos_count >= 2 and neg_count >= 2:
        skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=RANDOM_SEED)
        for tr_idx, hold_idx in skf.split(p_val.reshape(-1, 1), y_arr):
            platt_cv = PlattCalibrator().fit(p_val[tr_idx], y_arr[tr_idx])
            iso_cv = IsotonicCalibrator().fit(p_val[tr_idx], y_arr[tr_idx])
            oof_platt[hold_idx] = platt_cv.predict_proba_1d(p_val[hold_idx])
            oof_iso[hold_idx] = iso_cv.predict_proba_1d(p_val[hold_idx])
    else:
        oof_platt = PlattCalibrator().fit(p_val, y_arr).predict_proba_1d(p_val)
        oof_iso = IsotonicCalibrator().fit(p_val, y_arr).predict_proba_1d(p_val)

    val_metrics = {
        "uncalibrated": {
            "brier_score": round(float(brier_score_loss(y_arr, p_val)), 6),
            "ece": round(compute_ece(y_arr, p_val), 6),
            "reliability_curve": compute_reliability_curve(y_arr, p_val),
        },
        "platt": {
            "brier_score": round(float(brier_score_loss(y_arr, oof_platt)), 6),
            "ece": round(compute_ece(y_arr, oof_platt), 6),
            "reliability_curve": compute_reliability_curve(y_arr, oof_platt),
        },
        "isotonic": {
            "brier_score": round(float(brier_score_loss(y_arr, oof_iso)), 6),
            "ece": round(compute_ece(y_arr, oof_iso), 6),
            "reliability_curve": compute_reliability_curve(y_arr, oof_iso),
        },
    }

    platt_brier = val_metrics["platt"]["brier_score"]
    iso_brier = val_metrics["isotonic"]["brier_score"]

    if iso_brier <= platt_brier:
        winner_name = "isotonic"
        winner_cal: PlattCalibrator | IsotonicCalibrator = IsotonicCalibrator().fit(p_val, y_arr)
    else:
        winner_name = "platt"
        winner_cal = PlattCalibrator().fit(p_val, y_arr)

    return winner_cal, winner_name, val_metrics


def _build_adjacency(
    edges: pd.DataFrame | Sequence[tuple[str, str]] | None,
    directed: bool = False,
) -> dict[str, set[str]]:
    """Construct adjacency list from an edge DataFrame or edge tuple sequence."""
    adj: dict[str, set[str]] = {}
    if edges is None:
        return adj

    if isinstance(edges, pd.DataFrame):
        if edges.empty:
            return adj
        src_col = "source" if "source" in edges.columns else "input_address"
        dst_col = "target" if "target" in edges.columns else "output_address"
        pairs = zip(edges[src_col].astype(str), edges[dst_col].astype(str))
    else:
        pairs = ((str(u), str(v)) for u, v in edges)

    for u, v in pairs:
        if u == v:
            continue
        adj.setdefault(u, set()).add(v)
        if not directed:
            adj.setdefault(v, set()).add(u)
    return adj


def compute_bfs_proximity(
    target_addresses: Sequence[str],
    edges: pd.DataFrame | Sequence[tuple[str, str]] | None,
    seed_illicit_wallets: Iterable[str],
    gamma: float = GAMMA,
    max_hops: int = MAX_BFS_HOPS,
    directed: bool = False,
) -> dict[str, tuple[int | None, str | None, float]]:
    """Compute shortest BFS hop distance and geometric proximity decay from illicit seeds.

    Returns ``{wallet_address: (hop_distance, nearest_seed, proximity_score)}`` where
    ``proximity_score = gamma ** hop_distance`` if reachable within ``max_hops``,
    otherwise ``(None, None, 0.0)``.
    """
    seeds = sorted({str(s) for s in seed_illicit_wallets if str(s).strip()})
    if not seeds:
        return {str(addr): (None, None, 0.0) for addr in target_addresses}

    adj = _build_adjacency(edges, directed=directed)
    distances: dict[str, int] = {}
    nearest_seed: dict[str, str] = {}
    queue: deque[str] = deque()

    for seed in seeds:
        distances[seed] = 0
        nearest_seed[seed] = seed
        queue.append(seed)

    while queue:
        curr = queue.popleft()
        curr_dist = distances[curr]
        if curr_dist >= max_hops:
            continue
        for nbr in sorted(adj.get(curr, ())):
            if nbr not in distances:
                distances[nbr] = curr_dist + 1
                nearest_seed[nbr] = nearest_seed[curr]
                queue.append(nbr)

    results: dict[str, tuple[int | None, str | None, float]] = {}
    for raw_addr in target_addresses:
        addr = str(raw_addr)
        hop = distances.get(addr)
        if hop is None or hop > max_hops:
            results[addr] = (None, None, 0.0)
        else:
            prox = float(np.clip(gamma**hop, 0.0, 1.0))
            results[addr] = (int(hop), nearest_seed.get(addr), round(prox, 6))
    return results


@dataclass(frozen=True)
class CompositeScoreOutput:
    """Structured composite risk scoring result for a single wallet."""

    wallet_address: str
    raw_probability: float
    calibrated_probability: float
    bfs_hop_distance: int | None
    nearest_seed_wallet: str | None
    proximity_score: float
    risk_score: float
    risk_band: str
    m4_recommended_action: str


def compute_composite_risk_score(
    calibrated_probability: float,
    proximity_score: float,
    alpha: float = ALPHA,
) -> tuple[float, str, str]:
    """Compute bounded [0, 100] composite risk score, band, and M4 action.

    Formula:
        ``risk_score = clip(100 * (alpha * p_cal + (1 - alpha) * proximity_score), 0, 100)``
    """
    p_cal = float(np.clip(calibrated_probability, 0.0, 1.0))
    prox = float(np.clip(proximity_score, 0.0, 1.0))
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))

    blended = alpha_clamped * p_cal + (1.0 - alpha_clamped) * prox
    score = round(float(np.clip(blended * 100.0, 0.0, 100.0)), 2)
    band = get_risk_band(score)
    action = get_m4_action(band)
    return score, band, action


def score_wallet_batch(
    addresses: Sequence[str],
    raw_probs: np.ndarray,
    calibrator: PlattCalibrator | IsotonicCalibrator | None,
    edges: pd.DataFrame | Sequence[tuple[str, str]] | None,
    seed_illicit_wallets: Iterable[str],
    m1_hop_overrides: Sequence[int | None] | None = None,
    alpha: float = ALPHA,
    gamma: float = GAMMA,
    max_hops: int = MAX_BFS_HOPS,
) -> list[CompositeScoreOutput]:
    """Calibrate raw probabilities, apply BFS proximity decay, and compute 0-100 scores."""
    raw_arr = np.clip(np.asarray(raw_probs, dtype=float), 0.0, 1.0)
    cal_arr = calibrator.predict_proba_1d(raw_arr) if calibrator is not None else raw_arr

    bfs_map = compute_bfs_proximity(
        target_addresses=addresses,
        edges=edges,
        seed_illicit_wallets=seed_illicit_wallets,
        gamma=gamma,
        max_hops=max_hops,
        directed=False,
    )

    outputs: list[CompositeScoreOutput] = []
    for idx, addr in enumerate(addresses):
        hop, seed, prox = bfs_map.get(str(addr), (None, None, 0.0))

        # Allow upstream M1 precomputed hop distance if closer or if edges were omitted
        if m1_hop_overrides is not None and m1_hop_overrides[idx] is not None:
            m1_hop = int(m1_hop_overrides[idx])  # type: ignore[arg-type]
            if 0 <= m1_hop <= max_hops and (hop is None or m1_hop < hop):
                hop = m1_hop
                prox = round(float(np.clip(gamma**m1_hop, 0.0, 1.0)), 6)
                if seed is None:
                    seed = "M1_UPSTREAM_SEED"

        p_raw = round(float(raw_arr[idx]), 6)
        p_cal = round(float(cal_arr[idx]), 6)
        score, band, action = compute_composite_risk_score(
            calibrated_probability=p_cal,
            proximity_score=prox,
            alpha=alpha,
        )
        outputs.append(
            CompositeScoreOutput(
                wallet_address=str(addr),
                raw_probability=p_raw,
                calibrated_probability=p_cal,
                bfs_hop_distance=hop,
                nearest_seed_wallet=seed,
                proximity_score=prox,
                risk_score=score,
                risk_band=band,
                m4_recommended_action=action,
            )
        )
    return outputs
