"""Model tournament trainer: LR, RF, XGBoost, LightGBM (+ optional 2-layer GCN).

Selects the winning classifier strictly by Validation PR-AUC, fits validation-only
post-hoc calibration, computes global SHAP feature attributions, and persists all
inference artifacts to ``artifacts/``.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.calibrate_and_score import (
    compute_classification_metrics,
    compute_ece,
    compute_reliability_curve,
    find_optimal_f1_threshold,
    fit_best_calibrator_on_validation,
    score_wallet_batch,
)
from src.config import (
    ALPHA,
    ARTIFACTS_DIR,
    BENCHMARK_METRICS_PATH,
    BEST_MODEL_PATH,
    CALIBRATOR_PATH,
    CLASS_ILLICIT,
    GAMMA,
    GCN_MODEL_PATH,
    GLOBAL_SHAP_PATH,
    MAX_BFS_HOPS,
    MODEL_VERSION,
    RANDOM_SEED,
    RISK_BAND_CUTOFFS,
    TEST_MAX_TIMESTEP,
    TRAIN_MAX_TIMESTEP,
    VAL_MAX_TIMESTEP,
)
from src.data_loader import load_elliptic_data
from src.explain import WalletExplainer
from src.feature_engineering import WalletFeaturePipeline

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency path
    TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


if TORCH_AVAILABLE:

    class _TwoLayerGCNNet(nn.Module):
        """Pure-PyTorch 2-layer Graph Convolutional Network for binary node risk."""

        def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
            super().__init__()
            self.lin1 = nn.Linear(in_features, hidden_dim)
            self.lin2 = nn.Linear(hidden_dim, 1)
            self.dropout = nn.Dropout(dropout)
            self.relu = nn.ReLU()

        def forward(self, adj_norm: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            h = torch.sparse.mm(adj_norm, x)
            h = self.relu(self.lin1(h))
            h = self.dropout(h)
            h = torch.sparse.mm(adj_norm, h)
            return self.lin2(h).squeeze(-1)


class GCNClassifierWrapper:
    """Scikit-learn-compatible wrapper around a causal 2-layer PyTorch GCN."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
        lr: float = 0.015,
        weight_decay: float = 5e-4,
        epochs: int = 140,
        seed: int = RANDOM_SEED,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required to instantiate GCNClassifierWrapper.")
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.seed = seed
        self.net = _TwoLayerGCNNet(in_features=in_features, hidden_dim=hidden_dim, dropout=dropout)

    @staticmethod
    def _build_normalized_adj(
        n_nodes: int,
        addresses: Sequence[str],
        edges_df: pd.DataFrame | None,
        allowed_mask: np.ndarray | None = None,
    ) -> Any:
        """Build symmetric normalized adjacency D^{-1/2}(A + I)D^{-1/2} as sparse tensor."""
        addr_to_idx = {str(a): i for i, a in enumerate(addresses)}
        self_idx = np.arange(n_nodes, dtype=np.int64)
        row_parts = [self_idx]
        col_parts = [self_idx]

        if edges_df is not None and not edges_df.empty:
            src_col = "source" if "source" in edges_df.columns else "input_address"
            dst_col = "target" if "target" in edges_df.columns else "output_address"
            u_s = edges_df[src_col].astype(str).map(addr_to_idx)
            v_s = edges_df[dst_col].astype(str).map(addr_to_idx)
            valid = u_s.notna() & v_s.notna()
            if valid.any():
                u_arr = u_s[valid].to_numpy(dtype=np.int64)
                v_arr = v_s[valid].to_numpy(dtype=np.int64)
                keep = u_arr != v_arr
                if allowed_mask is not None:
                    keep &= allowed_mask[u_arr] & allowed_mask[v_arr]
                u_arr = u_arr[keep]
                v_arr = v_arr[keep]
                if len(u_arr) > 0:
                    row_parts.extend((u_arr, v_arr))
                    col_parts.extend((v_arr, u_arr))

        rows_np = np.concatenate(row_parts)
        cols_np = np.concatenate(col_parts)
        idx_tensor = torch.from_numpy(np.vstack([rows_np, cols_np]))
        vals = torch.ones(len(rows_np), dtype=torch.float32)
        adj = torch.sparse_coo_tensor(idx_tensor, vals, size=(n_nodes, n_nodes)).coalesce()

        deg = torch.sparse.sum(adj, dim=1).to_dense().clamp(min=1.0)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        r_idx, c_idx = adj.indices()
        norm_vals = adj.values() * deg_inv_sqrt[r_idx] * deg_inv_sqrt[c_idx]
        return torch.sparse_coo_tensor(adj.indices(), norm_vals, size=(n_nodes, n_nodes)).coalesce()

    def fit_graph(
        self,
        X_scaled: np.ndarray,
        y_all: np.ndarray,
        train_mask: np.ndarray,
        train_subgraph_mask: np.ndarray,
        addresses: Sequence[str],
        edges_df: pd.DataFrame | None,
    ) -> "GCNClassifierWrapper":
        """Train 2-layer GCN strictly within the causal training subgraph."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        adj_train = self._build_normalized_adj(
            n_nodes=len(addresses),
            addresses=addresses,
            edges_df=edges_df,
            allowed_mask=train_subgraph_mask,
        )
        x_tensor = torch.tensor(np.asarray(X_scaled, dtype=np.float32))
        y_tensor = torch.tensor(np.clip(y_all, 0, 1), dtype=torch.float32)
        tr_idx = torch.tensor(np.where(train_mask)[0], dtype=torch.long)

        y_tr = y_all[train_mask]
        n_pos = max(1, int((y_tr == 1).sum()))
        n_neg = max(1, int((y_tr == 0).sum()))
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(
            self.net.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        self.net.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = self.net(adj_train, x_tensor)
            loss = criterion(logits[tr_idx], y_tensor[tr_idx])
            loss.backward()
            optimizer.step()
        return self

    def predict_proba_graph(
        self,
        X_scaled: np.ndarray,
        addresses: Sequence[str],
        edges_df: pd.DataFrame | None,
        allowed_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict [P(0), P(1)] probabilities on causal graph snapshot."""
        self.net.eval()
        adj = self._build_normalized_adj(
            n_nodes=len(addresses),
            addresses=addresses,
            edges_df=edges_df,
            allowed_mask=allowed_mask,
        )
        x_tensor = torch.tensor(np.asarray(X_scaled, dtype=np.float32))
        with torch.no_grad():
            logits = self.net(adj, x_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()
        probs = np.clip(probs, 0.0, 1.0)
        return np.column_stack([1.0 - probs, probs])

    def predict_proba(self, X_scaled: np.ndarray) -> np.ndarray:
        """Self-loop fallback predict_proba when no external edge list is supplied."""
        n = len(X_scaled)
        dummy_addrs = [str(i) for i in range(n)]
        return self.predict_proba_graph(X_scaled, addresses=dummy_addrs, edges_df=None)

    def save(self, path: Path) -> None:
        """Persist PyTorch model weights and architecture hyperparameters."""
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "in_features": self.in_features,
                "hidden_dim": self.hidden_dim,
                "dropout": self.dropout,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "GCNClassifierWrapper":
        """Restore a persisted GCNClassifierWrapper from checkpoint."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        wrapper = cls(
            in_features=int(ckpt["in_features"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            dropout=float(ckpt["dropout"]),
        )
        wrapper.net.load_state_dict(ckpt["state_dict"])
        wrapper.net.eval()
        return wrapper


def run_training_benchmark(
    artifacts_dir: Path | None = None,
    raw_dir: Path | None = None,
    synthetic_dir: Path | None = None,
    include_gcn: bool = True,
) -> dict[str, Any]:
    """Run end-to-end training, benchmarking, validation calibration, and artifact export.

    Returns the complete benchmark report dictionary persisted to
    ``artifacts/benchmark_metrics.json``.
    """
    out_dir = Path(artifacts_dir) if artifacts_dir is not None else ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Elliptic++ or synthetic fallback with strict temporal masks
    loaded = load_elliptic_data(raw_dir=raw_dir, synthetic_dir=synthetic_dir)
    wallets_df = loaded.wallets_df
    edges_df = loaded.edges_df
    train_mask = loaded.train_mask
    val_mask = loaded.val_mask
    test_mask = loaded.test_mask

    # 2. Fit feature pipeline strictly on training rows (zero leakage)
    pipeline = WalletFeaturePipeline()
    raw_features_df, X_all = pipeline.fit_transform(
        wallets_df=wallets_df,
        edges_df=edges_df,
        train_mask=train_mask,
    )
    pipeline.save(out_dir)

    y_all = wallets_df["label"].to_numpy(dtype=int)
    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = max(1, int((y_train == 0).sum()))
    scale_pos_weight = float(n_neg / n_pos)
    boosted_weight = float(np.sqrt(scale_pos_weight))

    # 3. Define tabular tournament models
    candidates: dict[str, Any] = {
        "LR": LogisticRegression(
            class_weight="balanced",
            alpha=1.0,
            tol=1e-3,
            max_iter=3000,
            random_state=RANDOM_SEED,
        ),
        "RF": RandomForestClassifier(
            n_estimators=250,
            max_depth=16,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=350,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5,
            reg_lambda=5.0,
            scale_pos_weight=boosted_weight,
            eval_metric="aucpr",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=350,
            max_depth=7,
            num_leaves=45,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=30,
            reg_lambda=5.0,
            scale_pos_weight=boosted_weight,
            force_col_wise=True,
            verbose=-1,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    trained_models: dict[str, Any] = {}
    val_probs_by_model: dict[str, np.ndarray] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}
    benchmark_results: dict[str, dict[str, Any]] = {}

    for name, model in candidates.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        p_val = model.predict_proba(X_val)[:, 1]
        p_test = model.predict_proba(X_test)[:, 1]
        opt_thresh = find_optimal_f1_threshold(y_val, p_val)

        trained_models[name] = model
        val_probs_by_model[name] = p_val
        test_probs_by_model[name] = p_test
        benchmark_results[name] = {
            "val_metrics": compute_classification_metrics(y_val, p_val, threshold=opt_thresh),
            "test_metrics": compute_classification_metrics(y_test, p_test, threshold=opt_thresh),
            "train_seconds": round(elapsed, 4),
            "model_family": "linear" if name == "LR" else "tree_ensemble",
        }

    # 4. Optional 2-layer GCN benchmark (pure PyTorch, strict causal graph masking)
    if include_gcn and TORCH_AVAILABLE:
        time_steps = wallets_df["time_step"].to_numpy(dtype=int)
        addresses = wallets_df["address"].astype(str).tolist()
        gcn_epochs = 50 if len(addresses) > 100_000 else 140
        t0 = time.perf_counter()
        gcn = GCNClassifierWrapper(in_features=X_all.shape[1], epochs=gcn_epochs)
        gcn.fit_graph(
            X_scaled=X_all,
            y_all=y_all,
            train_mask=train_mask,
            train_subgraph_mask=(time_steps <= TRAIN_MAX_TIMESTEP),
            addresses=addresses,
            edges_df=edges_df,
        )
        elapsed = time.perf_counter() - t0

        p_val_gcn = gcn.predict_proba_graph(
            X_all,
            addresses=addresses,
            edges_df=edges_df,
            allowed_mask=(time_steps <= VAL_MAX_TIMESTEP),
        )[val_mask, 1]
        p_test_gcn = gcn.predict_proba_graph(
            X_all,
            addresses=addresses,
            edges_df=edges_df,
            allowed_mask=(time_steps <= TEST_MAX_TIMESTEP),
        )[test_mask, 1]
        opt_thresh_gcn = find_optimal_f1_threshold(y_val, p_val_gcn)

        trained_models["GCN"] = gcn
        val_probs_by_model["GCN"] = p_val_gcn
        test_probs_by_model["GCN"] = p_test_gcn
        benchmark_results["GCN"] = {
            "val_metrics": compute_classification_metrics(y_val, p_val_gcn, threshold=opt_thresh_gcn),
            "test_metrics": compute_classification_metrics(y_test, p_test_gcn, threshold=opt_thresh_gcn),
            "train_seconds": round(elapsed, 4),
            "model_family": "graph_neural_network",
        }

    # 5. Select tournament winner strictly by Validation PR-AUC (tie-break by ROC-AUC, lower Brier)
    ranked_models = sorted(
        benchmark_results.keys(),
        key=lambda m: (
            benchmark_results[m]["val_metrics"]["pr_auc"],
            benchmark_results[m]["val_metrics"]["roc_auc"],
            -benchmark_results[m]["val_metrics"]["brier_score"],
        ),
        reverse=True,
    )
    winning_model_name = ranked_models[0]
    winning_model = trained_models[winning_model_name]

    # Track best tree model for TreeSHAP fallback if a non-tree wins
    tree_candidates = [m for m in ranked_models if benchmark_results[m]["model_family"] == "tree_ensemble"]
    best_tree_name = tree_candidates[0]
    best_tree_model = trained_models[best_tree_name]

    # Persist winning model (+ GCN weights separately if GCN won)
    if winning_model_name == "GCN" and TORCH_AVAILABLE:
        winning_model.save(out_dir / GCN_MODEL_PATH.name)
        joblib.dump(best_tree_model, out_dir / BEST_MODEL_PATH.name)
    else:
        joblib.dump(winning_model, out_dir / BEST_MODEL_PATH.name)

    # 6. Validation-only calibration (Isotonic vs Platt)
    p_raw_val_win = val_probs_by_model[winning_model_name]
    p_raw_test_win = test_probs_by_model[winning_model_name]

    calibrator, cal_method, val_cal_report = fit_best_calibrator_on_validation(
        p_raw_val=p_raw_val_win,
        y_val=y_val,
    )
    joblib.dump(calibrator, out_dir / CALIBRATOR_PATH.name)

    p_cal_test_win = calibrator.predict_proba_1d(p_raw_test_win)
    opt_cal_thresh = find_optimal_f1_threshold(
        y_val,
        calibrator.predict_proba_1d(p_raw_val_win),
    )

    test_cal_before = {
        "brier_score": round(float(compute_classification_metrics(y_test, p_raw_test_win)["brier_score"]), 6),
        "ece": round(compute_ece(y_test, p_raw_test_win), 6),
        "reliability_curve": compute_reliability_curve(y_test, p_raw_test_win),
    }
    test_cal_after = {
        **compute_classification_metrics(y_test, p_cal_test_win, threshold=opt_cal_thresh),
        "reliability_curve": compute_reliability_curve(y_test, p_cal_test_win),
    }

    # 7. Held-out test composite scoring using strictly causal past illicit seeds (t <= VAL_MAX)
    time_steps = wallets_df["time_step"].to_numpy(dtype=int)
    causal_seed_mask = (y_all == CLASS_ILLICIT) & (time_steps <= VAL_MAX_TIMESTEP)
    causal_seed_wallets = wallets_df.loc[causal_seed_mask, "address"].astype(str).tolist()
    test_addresses = wallets_df.loc[test_mask, "address"].astype(str).tolist()

    test_scores = score_wallet_batch(
        addresses=test_addresses,
        raw_probs=p_raw_test_win,
        calibrator=calibrator,
        edges=edges_df,
        seed_illicit_wallets=causal_seed_wallets,
        alpha=ALPHA,
        gamma=GAMMA,
        max_hops=MAX_BFS_HOPS,
    )
    test_score_vals = np.array([s.risk_score for s in test_scores], dtype=float)
    band_counts = {
        band: int(sum(1 for s in test_scores if s.risk_band == band))
        for band in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    }
    illicit_test_scores = test_score_vals[y_test == 1]
    licit_test_scores = test_score_vals[y_test == 0]

    # 8. Global SHAP importance summary
    explainer = WalletExplainer(
        model=winning_model,
        feature_columns=pipeline.feature_columns,
        model_name=winning_model_name,
        background_X=X_train,
        surrogate_tree_model=best_tree_model,
    )
    global_shap = explainer.compute_global_importance(X_val, max_samples=500)
    (out_dir / GLOBAL_SHAP_PATH.name).write_text(
        json.dumps(
            {
                "model_name": winning_model_name,
                "explainer_mode": explainer._explainer_mode,
                "feature_importance": global_shap,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 9. Persist full benchmark and metadata report
    report: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": loaded.source_mode,
        "split_summary": {
            "total_wallets": int(len(wallets_df)),
            "total_edges": int(len(edges_df)),
            "train_labeled": int(train_mask.sum()),
            "train_illicit": int((y_train == 1).sum()),
            "val_labeled": int(val_mask.sum()),
            "val_illicit": int((y_val == 1).sum()),
            "test_labeled": int(test_mask.sum()),
            "test_illicit": int((y_test == 1).sum()),
            "unlabeled_wallets": int((y_all == -1).sum()),
            "train_timestep_range": [1, TRAIN_MAX_TIMESTEP],
            "val_timestep_range": [TRAIN_MAX_TIMESTEP + 1, VAL_MAX_TIMESTEP],
            "test_timestep_range": [VAL_MAX_TIMESTEP + 1, TEST_MAX_TIMESTEP],
        },
        "selection_criterion": "validation_pr_auc",
        "winning_model": winning_model_name,
        "ranking_by_val_pr_auc": ranked_models,
        "models": benchmark_results,
        "calibration": {
            "selected_method": cal_method,
            "validation_oof": val_cal_report,
            "test_uncalibrated": test_cal_before,
            "test_calibrated": test_cal_after,
            "optimal_val_threshold": opt_cal_thresh,
        },
        "test_composite_scoring_summary": {
            "causal_seed_count": len(causal_seed_wallets),
            "band_counts": band_counts,
            "mean_score_illicit_test": round(float(illicit_test_scores.mean()), 2) if len(illicit_test_scores) else 0.0,
            "mean_score_licit_test": round(float(licit_test_scores.mean()), 2) if len(licit_test_scores) else 0.0,
        },
        "scoring_config": {
            "alpha": ALPHA,
            "gamma": GAMMA,
            "max_bfs_hops": MAX_BFS_HOPS,
            "risk_band_cutoffs": {k: list(v) for k, v in RISK_BAND_CUTOFFS.items()},
        },
        "raw_feature_count": len(pipeline.feature_columns),
    }

    (out_dir / BENCHMARK_METRICS_PATH.name).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    """CLI entrypoint for training, benchmarking, calibrating, and saving artifacts."""
    report = run_training_benchmark()
    print(f"Dataset source: {report['dataset_source']}")
    print(f"Winner (by Validation PR-AUC): {report['winning_model']}")
    print(f"Selected Calibrator (validation-only): {report['calibration']['selected_method']}")
    for name in report["ranking_by_val_pr_auc"]:
        vm = report["models"][name]["val_metrics"]
        tm = report["models"][name]["test_metrics"]
        print(
            f"  {name:10s} | Val PR-AUC={vm['pr_auc']:.4f} ROC-AUC={vm['roc_auc']:.4f} | "
            f"Test PR-AUC={tm['pr_auc']:.4f} ROC-AUC={tm['roc_auc']:.4f} Brier={tm['brier_score']:.4f}"
        )


if __name__ == "__main__":
    main()
