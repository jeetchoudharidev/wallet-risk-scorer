"""Local and global SHAP explainability formatted as investigator-friendly drivers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
import shap

from src.feature_engineering import FEATURE_DISPLAY_NAMES, FEATURE_FAMILIES


def _build_feature_to_family_map() -> dict[str, str]:
    """Map every engineered feature column to its forensic feature family."""
    mapping: dict[str, str] = {}
    for family, cols in FEATURE_FAMILIES.items():
        for col in cols:
            mapping[col] = family
    return mapping


_FEATURE_TO_FAMILY: dict[str, str] = _build_feature_to_family_map()


def _extract_positive_class_shap(
    shap_values: Any,
    n_samples: int,
    n_features: int,
) -> np.ndarray:
    """Normalize SHAP output across XGBoost, LightGBM, RandomForest, and SHAP versions."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)

    if arr.ndim == 3:
        # Shape: (n_samples, n_features, 2) -> positive class index 1
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    elif arr.ndim == 1:
        arr = arr.reshape(1, n_features)

    if arr.shape != (n_samples, n_features):
        arr = arr.reshape(n_samples, n_features)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass(frozen=True)
class FormattedDriver:
    """Single investigator-friendly feature contribution for a wallet."""

    feature_name: str
    display_name: str
    family: str
    raw_value: float | None
    shap_value: float
    direction: str  # "increases_risk" or "mitigates_risk"
    summary: str


class WalletExplainer:
    """Computes local TreeSHAP (or linear/fallback) attributions for scored wallets."""

    def __init__(
        self,
        model: Any,
        feature_columns: Sequence[str],
        model_name: str = "unknown",
        background_X: np.ndarray | None = None,
        surrogate_tree_model: Any | None = None,
    ) -> None:
        self.model = model
        self.feature_columns = list(feature_columns)
        self.model_name = model_name
        self.surrogate_tree_model = surrogate_tree_model
        self._explainer_mode = "tree"
        self._explainer: Any = None
        self._bg_mean = (
            np.mean(background_X, axis=0)
            if background_X is not None and len(background_X) > 0
            else np.zeros(len(self.feature_columns), dtype=float)
        )
        self._init_explainer(background_X)

    def _init_explainer(self, background_X: np.ndarray | None) -> None:
        tree_target = self._resolve_tree_model()
        if tree_target is not None:
            self._explainer_mode = "tree"
            self._explainer = shap.TreeExplainer(tree_target)
            return

        if hasattr(self.model, "coef_"):
            self._explainer_mode = "linear"
            bg = background_X[:100] if background_X is not None and len(background_X) > 0 else np.zeros((1, len(self.feature_columns)))
            self._explainer = shap.LinearExplainer(self.model, bg)
            return

        if self.surrogate_tree_model is not None:
            self._explainer_mode = "tree"
            self._explainer = shap.TreeExplainer(self.surrogate_tree_model)
            return

        self._explainer_mode = "mean_shift"

    def _resolve_tree_model(self) -> Any | None:
        cls_name = type(self.model).__name__.lower()
        if any(tag in cls_name for tag in ("xgb", "lgbm", "randomforest", "extratrees", "gradientboosting")):
            return self.model
        return None

    def compute_shap_matrix(self, X_scaled: np.ndarray) -> np.ndarray:
        """Compute SHAP attribution matrix of shape ``(n_samples, n_features)``."""
        X_arr = np.asarray(X_scaled, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        n_samples, n_features = X_arr.shape

        if self._explainer_mode in {"tree", "linear"} and self._explainer is not None:
            raw_shap = self._explainer.shap_values(X_arr)
            return _extract_positive_class_shap(raw_shap, n_samples, n_features)

        # Fallback attribution for custom neural/graph architectures without tree structure
        return X_arr - self._bg_mean

    def compute_global_importance(
        self,
        X_scaled: np.ndarray,
        max_samples: int = 500,
    ) -> list[dict[str, Any]]:
        """Compute mean absolute SHAP importance ranked across all engineered features."""
        X_sub = np.asarray(X_scaled[:max_samples], dtype=float)
        shap_mat = self.compute_shap_matrix(X_sub)
        mean_abs = np.mean(np.abs(shap_mat), axis=0)

        rows: list[dict[str, Any]] = []
        for idx, feat in enumerate(self.feature_columns):
            rows.append(
                {
                    "feature_name": feat,
                    "display_name": FEATURE_DISPLAY_NAMES.get(feat, feat),
                    "family": _FEATURE_TO_FAMILY.get(feat, "sentinel_missingness"),
                    "mean_abs_shap": round(float(mean_abs[idx]), 6),
                }
            )
        rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
        return rows

    @staticmethod
    def _format_raw_val(val: float | None, feat_name: str) -> str:
        if val is None or not np.isfinite(val):
            return "missing (imputed)"
        if feat_name.startswith("sentinel_"):
            return "flagged (1)" if val >= 0.5 else "clear (0)"
        if abs(val) >= 100.0:
            return f"{val:,.1f}"
        if abs(val) >= 1.0:
            return f"{val:.2f}"
        return f"{val:.4f}"

    def explain_batch(
        self,
        X_scaled: np.ndarray,
        raw_features_df: pd.DataFrame,
        top_k: int = 5,
        bfs_hops: Sequence[int | None] | None = None,
        m2_roles: Sequence[str | None] | None = None,
    ) -> tuple[list[list[FormattedDriver]], list[str]]:
        """Generate top-K local SHAP drivers and narrative summaries for each wallet."""
        shap_matrix = self.compute_shap_matrix(X_scaled)
        all_drivers: list[list[FormattedDriver]] = []
        narratives: list[str] = []

        for row_idx in range(shap_matrix.shape[0]):
            shap_row = shap_matrix[row_idx]
            raw_row = raw_features_df.iloc[row_idx]
            sorted_idx = np.argsort(np.abs(shap_row))[::-1][:top_k]

            drivers: list[FormattedDriver] = []
            for col_idx in sorted_idx:
                feat = self.feature_columns[int(col_idx)]
                display = FEATURE_DISPLAY_NAMES.get(feat, feat)
                family = _FEATURE_TO_FAMILY.get(feat, "sentinel_missingness")
                s_val = float(shap_row[int(col_idx)])
                direction = "increases_risk" if s_val >= 0.0 else "mitigates_risk"

                raw_entry = raw_row.get(feat, np.nan)
                raw_val: float | None = (
                    float(raw_entry) if raw_entry is not None and pd.notna(raw_entry) and np.isfinite(float(raw_entry)) else None
                )
                val_str = self._format_raw_val(raw_val, feat)
                verb = "elevates illicit risk" if direction == "increases_risk" else "reduces illicit risk"
                summary = f"{display} ({val_str}) {verb} ({s_val:+.3f} SHAP)."

                drivers.append(
                    FormattedDriver(
                        feature_name=feat,
                        display_name=display,
                        family=family,
                        raw_value=round(raw_val, 6) if raw_val is not None else None,
                        shap_value=round(s_val, 6),
                        direction=direction,
                        summary=summary,
                    )
                )

            all_drivers.append(drivers)
            narratives.append(
                self._compose_narrative(
                    drivers=drivers,
                    bfs_hop=bfs_hops[row_idx] if bfs_hops is not None else None,
                    m2_role=m2_roles[row_idx] if m2_roles is not None else None,
                )
            )

        return all_drivers, narratives

    @staticmethod
    def _compose_narrative(
        drivers: list[FormattedDriver],
        bfs_hop: int | None,
        m2_role: str | None,
    ) -> str:
        pos = [d for d in drivers if d.direction == "increases_risk"][:2]
        neg = [d for d in drivers if d.direction == "mitigates_risk"][:1]

        parts: list[str] = []
        if pos:
            pos_txt = " and ".join(
                f"{d.display_name} ({WalletExplainer._format_raw_val(d.raw_value, d.feature_name)})"
                for d in pos
            )
            parts.append(f"Primary risk drivers: {pos_txt}.")
        elif neg:
            parts.append(
                f"Predominantly benign signals led by {neg[0].display_name} "
                f"({WalletExplainer._format_raw_val(neg[0].raw_value, neg[0].feature_name)})."
            )

        if neg and pos:
            parts.append(
                f"Offsetting factor: {neg[0].display_name} "
                f"({WalletExplainer._format_raw_val(neg[0].raw_value, neg[0].feature_name)})."
            )

        if bfs_hop is not None:
            if bfs_hop == 0:
                parts.append("Wallet is directly flagged as an illicit seed in upstream tracing.")
            else:
                parts.append(f"Located {bfs_hop} hop(s) from a known illicit seed in the transaction graph.")

        if m2_role:
            parts.append(f"Upstream M2 intermediary role tag: '{m2_role}'.")

        return " ".join(parts) if parts else "Risk scored from calibrated behavioral and structural indicators."
