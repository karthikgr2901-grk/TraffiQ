"""Generate genuine ML evaluation charts, residual diagnostics, calibration plots, and latency metrics for review docs."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((Path(__file__).resolve().parent.parent / "instance" / "mplconfig").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.config import CONGESTION_THRESHOLDS
from ml.feature_engineering import build_bengaluru_daily_features
from ml.inference import list_city_models, load_model_bundle
from ml.train_v2 import _make_features_v2


BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "docs" / "review" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run() -> dict:
    # 1. Measure inference latency & extract holdout-split predictions for active Bengaluru daily model
    raw = pd.read_csv(BASE_DIR / "Data" / "processed" / "bengaluru" / "bengaluru_daily_clean.csv")
    df_v2, _, _, _ = _make_features_v2(raw)
    df_v2 = df_v2.sort_values(["date", "area_name", "road_name"]).reset_index(drop=True)

    bundle, meta = load_model_bundle("bengaluru", "bengaluru_daily")
    model = bundle["congestion_model"]
    fcols = bundle["feature_cols"]
    version = str(meta.get("version") or bundle.get("version") or "v2.0.0")

    if version.startswith("v2"):
        holdout_df = df_v2[df_v2["date"] >= "2024-04-01"].copy()
        split_label = "Holdout Set, n=1,225 (2024-04 to 2024-08)"
    else:
        df_v1 = build_bengaluru_daily_features(raw, subdiv="KA").sort_values(["date", "area_name", "road_name"]).reset_index(drop=True)
        holdout_df = df_v1.iloc[int(len(df_v1) * 0.85):].copy()
        split_label = f"Test Set, n={len(holdout_df)}"

    t0 = time.perf_counter()
    preds = np.clip(model.predict(holdout_df[fcols]), 0.0, 100.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_row_ms = elapsed_ms / max(len(holdout_df), 1)

    y_true = holdout_df["congestion_level"].to_numpy()
    residuals = y_true - preds

    # Chart 1: Actual vs Predicted Congestion
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    ax.scatter(y_true, preds, alpha=0.25, s=16, color="#176B87", edgecolors="none")
    ax.plot([0, 100], [0, 100], "--", color="#BF4545", linewidth=1.2, label="Ideal y = x")
    ax.axhline(CONGESTION_THRESHOLDS["LOW_MAX"], color="#15803D", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axhline(CONGESTION_THRESHOLDS["NEUTRAL_MAX"], color="#B91C1C", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_title(f"Bengaluru Daily ({version}): Actual vs Predicted ({split_label})")
    ax.set_xlabel("Actual Congestion Level (%)")
    ax.set_ylabel("Predicted Congestion Level (%)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bengaluru_actual_vs_pred.png")
    plt.close(fig)

    # Chart 2: Residual Distribution
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.hist(residuals, bins=30, color="#31748A", edgecolor="#14232D", alpha=0.85)
    ax.axvline(0.0, color="#BF4545", linestyle="--", linewidth=1.2, label="Zero Residual")
    ax.axvline(float(np.mean(residuals)), color="#F59E0B", linestyle="-.", linewidth=1.2, label=f"Mean = {np.mean(residuals):+.2f} pp")
    ax.set_title(f"Bengaluru Daily ({version}) Holdout Residual Distribution (Actual - Predicted)")
    ax.set_xlabel("Residual (percentage points)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bengaluru_residuals.png")
    plt.close(fig)

    # Chart 3: Area-wise Mean Congestion Comparison (using unified LOW<60, NEUTRAL 60-84.9, HIGH>=85 thresholds)
    area_means = df_v2.groupby("area_name")["congestion_level"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
    colors = [
        "#BF4545" if v >= CONGESTION_THRESHOLDS["NEUTRAL_MAX"] else ("#C68A28" if v >= CONGESTION_THRESHOLDS["LOW_MAX"] else "#33865B")
        for v in area_means.values
    ]
    ax.barh(area_means.index, area_means.values, color=colors)
    ax.axvline(CONGESTION_THRESHOLDS["LOW_MAX"], color="#33865B", linestyle="--", linewidth=1.0, label="LOW < 60%")
    ax.axvline(CONGESTION_THRESHOLDS["NEUTRAL_MAX"], color="#BF4545", linestyle="--", linewidth=1.0, label="HIGH >= 85%")
    ax.set_title("Bengaluru Historical Mean Congestion by Area (2022-2024, Unified Bands)")
    ax.set_xlabel("Mean Congestion Level (%)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bengaluru_area_congestion.png")
    plt.close(fig)

    # Chart 4: Multi-City Selected Model R2 Comparison (kept cleanly)
    all_models = list_city_models(BASE_DIR / "ml" / "artifacts")
    labels, r2s = [], []
    for cid in ["bengaluru", "chennai", "delhi", "hyderabad", "mumbai", "pune"]:
        for mkey, minfo in all_models.get(cid, {}).get("models", {}).items():
            ev = minfo["metadata"].get("evaluation_metrics", {})
            if "r2" in ev:
                labels.append(mkey)
                r2s.append(ev.get("r2", 0.0))

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    ax.barh(labels, r2s, color="#176B87")
    ax.set_title("Out-of-Sample Test R-squared Across Validated Corridor Models")
    ax.set_xlabel("Test R-squared")
    ax.set_xlim(0, 1.0)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "multi_city_model_r2.png")
    plt.close(fig)

    # Chart 5 (Review 3): v2.x Walk-Forward CV & Holdout Model Comparison
    v2_metrics_path = BASE_DIR / "ml" / "artifacts" / "bengaluru" / version / "metrics.json"
    if not v2_metrics_path.exists():
        v2_metrics_path = BASE_DIR / "ml" / "artifacts" / "bengaluru" / "v2.0.0" / "metrics.json"
    if v2_metrics_path.exists():
        m2 = json.loads(v2_metrics_path.read_text(encoding="utf-8"))
        cv_map = m2.get("walk_forward_cv", {})
        ho_map = m2.get("holdout_metrics", {})
        order = [
            "AreaRoadWeekdayMonthBaseline",
            "AreaRoadWeekdayBaseline",
            "Ridge",
            "TwoPartCensored_HGB",
            "HistGradientBoosting_Mean",
            "HistGradientBoosting_Median",
            "GlobalMeanBaseline",
        ]
        short_names = {
            "AreaRoadWeekdayMonthBaseline": "Area+Road+\nDOW+Month\n(SHIPPED)",
            "AreaRoadWeekdayBaseline": "Area+Road+DOW",
            "Ridge": "Ridge (a=15)",
            "TwoPartCensored_HGB": "TwoPart Censored HGB",
            "HistGradientBoosting_Mean": "HGB Mean",
            "HistGradientBoosting_Median": "HGB Median\n(Ceiling-Pinned)",
            "GlobalMeanBaseline": "Global Mean",
        }
        cv_maes = [cv_map[k]["cv_mae_mean"] for k in order]
        cv_stds = [cv_map[k]["cv_mae_std"] for k in order]
        ho_maes = [ho_map[k]["mae"] for k in order]
        ho_rmses = [ho_map[k]["rmse"] for k in order]

        x = np.arange(len(order))
        w = 0.27
        fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=140)
        ax.bar(x - w, cv_maes, width=w, yerr=cv_stds, capsize=3, color="#2563EB", alpha=0.88, label="4-Fold Walk-Forward CV MAE (±std)")
        ax.bar(x, ho_maes, width=w, color="#0D9488", alpha=0.90, label="Untouched Holdout MAE (2024-04..08)")
        ax.bar(x + w, ho_rmses, width=w, color="#D97706", alpha=0.85, label="Untouched Holdout RMSE")
        for idx in range(len(order)):
            ax.text(x[idx], ho_maes[idx] + 0.35, f"{ho_maes[idx]:.2f}", ha="center", va="bottom", fontsize=7.5)
            ax.text(x[idx] + w, ho_rmses[idx] + 0.35, f"{ho_rmses[idx]:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([short_names[k] for k in order], fontsize=8.5)
        ax.set_ylim(0, 27.5)
        ax.set_ylabel("Error (Congestion Percentage Points)")
        ax.set_title("TraffiQ v2.0.0 Chronological Evaluation & Ship-Gate Benchmark (Holdout n=1,225)")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "v2_cv_and_holdout_comparison.png")
        plt.close(fig)

        # Chart 6 (Review 3): Calibration Curve + Holdout Subgroup Errors
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=140)
        bins = m2.get("high_risk_classifier", {}).get("calibration_bins", [])
        brier = m2.get("high_risk_classifier", {}).get("holdout_brier_score", 0.0)
        cqr = m2.get("quantile_conformal", {})
        px = [b["mean_pred_prob"] for b in bins]
        py = [b["empirical_freq"] for b in bins]
        cnts = [b["count"] for b in bins]
        ax1.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.2, label="Perfect Calibration (y=x)")
        ax1.plot(px, py, "o-", color="#0F766E", linewidth=2.0, markersize=6, label=f"Isotonic HGB Classifier (Brier={brier:.4f})")
        for bx, by, bc in zip(px, py, cnts):
            ax1.annotate(f"n={bc}", (bx, by), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color="#334155")
        ax1.set_title(
            f"P(HIGH >= 85%) Reliability & CQR Coverage ({cqr.get('holdout_empirical_coverage', 0)*100:.1f}% vs 80%)"
        )
        ax1.set_xlabel("Predicted Probability of HIGH Congestion")
        ax1.set_ylabel("Observed Holdout Frequency")
        ax1.set_xlim(0, 1.0)
        ax1.set_ylim(0, 1.02)
        ax1.legend(loc="upper left", fontsize=8.5)
        ax1.grid(alpha=0.25)

        sub = m2.get("subgroup_errors_holdout", {})
        s_labels, s_vals, s_cols = [], [], []
        for area, info in sorted(sub.get("by_area", {}).items(), key=lambda kv: kv[1]["mae"]):
            s_labels.append(f"{area} (n={info['n']})")
            s_vals.append(info["mae"])
            s_cols.append("#0E7490")
        for reg_name, reg_label in [("holiday", "Holiday"), ("weekday", "Weekday"), ("weekend", "Weekend")]:
            info = sub.get("by_day_type", {}).get(reg_name)
            if info:
                s_labels.append(f"{reg_label} (n={info['n']})")
                s_vals.append(info["mae"])
                s_cols.append("#D97706")
        for reg_key, reg_label in [("saturated_gte_99_5", "Saturated >=99.5"), ("unsaturated_lt_99_5", "Unsaturated <99.5")]:
            info = sub.get("by_regime", {}).get(reg_key)
            if info:
                s_labels.append(f"{reg_label} (n={info['n']})")
                s_vals.append(info["mae"])
                s_cols.append("#7C3AED")

        ax2.barh(s_labels, s_vals, color=s_cols, alpha=0.88)
        for idx, val in enumerate(s_vals):
            ax2.text(val + 0.25, idx, f"{val:.2f}", va="center", fontsize=7.5)
        ax2.set_title("v2.0.0 Holdout MAE: Area, Day Type & Regime", fontsize=10.5)
        ax2.set_xlabel("Holdout MAE (percentage points)")
        ax2.set_xlim(0, max(s_vals) * 1.18)
        ax2.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "v2_calibration_and_subgroups.png")
        plt.close(fig)

    # Chart 7 (Review 3): 3-Band Confusion Matrix (v1.2 ExtraTrees Test) + BTP K-Means Silhouette Curve
    v12_meta_path = BASE_DIR / "ml" / "artifacts" / "bengaluru" / "v1.2.0" / "bengaluru_daily_metadata.json"
    km_path = BASE_DIR / "Data" / "metadata" / "hotspot_clustering_report.json"
    if v12_meta_path.exists() and km_path.exists():
        m12 = json.loads(v12_meta_path.read_text(encoding="utf-8"))
        km_rep = json.loads(km_path.read_text(encoding="utf-8"))
        cm = np.array(m12["classifier_comparison"]["ExtraTreesClassifier"]["test"]["confusion_matrix"], dtype=int)
        cm_labels = m12["classifier_comparison"]["ExtraTreesClassifier"]["test"]["labels"]
        sil = km_rep.get("silhouette_scores_by_k", {})
        ks = sorted(int(k) for k in sil.keys())
        svals = [sil[str(k)] for k in ks]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=140)
        im = ax1.imshow(cm, cmap="Blues")
        ax1.set_xticks(range(len(cm_labels)))
        ax1.set_yticks(range(len(cm_labels)))
        ax1.set_xticklabels(cm_labels)
        ax1.set_yticklabels(cm_labels)
        ax1.set_xlabel("Predicted Band")
        ax1.set_ylabel("True Band")
        ax1.set_title("3-Band Classification Confusion Matrix (Test n=1,341, ExtraTrees)")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax1.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "#0F172A", fontweight="bold")
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

        ax2.plot(ks, svals, "o-", color="#0F766E", linewidth=2.2, markersize=7)
        best_k = km_rep.get("selected_k", 2)
        best_s = km_rep.get("selected_silhouette_score", 0.4711)
        ax2.scatter([best_k], [best_s], color="#DC2626", s=95, zorder=5, label=f"Selected k={best_k} (Silhouette={best_s:.4f})")
        for kx, kv in zip(ks, svals):
            ax2.annotate(f"{kv:.4f}", (kx, kv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax2.set_title(f"BTP Junctions K-Means Clustering (N={km_rep.get('total_junctions', 558)})")
        ax2.set_xlabel("Number of Clusters (k)")
        ax2.set_ylabel("Silhouette Score")
        ax2.set_ylim(min(svals) - 0.04, max(svals) + 0.06)
        ax2.legend(loc="upper right", fontsize=8.5)
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "v2_confusion_matrix_and_clustering.png")
        plt.close(fig)

    timings = {
        "model_version": version,
        "bengaluru_daily_test_batch_ms": round(elapsed_ms, 3),
        "bengaluru_daily_per_row_ms": round(per_row_ms, 4),
        "test_rows": int(len(holdout_df)),
        "residual_mean": round(float(np.mean(residuals)), 3),
        "residual_std": round(float(np.std(residuals)), 3),
    }
    (OUT_DIR / "eval_timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return timings


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
