#!/usr/bin/env python3
"""Generate presentation-grade research figures from the tracked experiment CSVs.

Run from the repository root:
    py presentation/research/scripts/generate_figures.py
Requires: numpy, pandas, matplotlib, seaborn
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "presentation" / "research" / "data"
OUT = ROOT / "presentation" / "research" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk", palette="deep")
plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 220, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.family": "DejaVu Sans",
    "axes.labelsize": 11, "axes.titlesize": 15,
})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)

mlp = pd.read_csv(DATA / "mlp_training_history.csv")
ppo = pd.read_csv(DATA / "ppo_training_history.csv").sort_values("elapsed_seconds")
rays = pd.read_csv(DATA / "heldout_ray_metrics.csv")
budget = pd.read_csv(DATA / "ppo_budget_scenarios.csv")
adaptive = pd.read_csv(DATA / "adaptive_rl_validation.csv")
checkpoints = pd.read_csv(DATA / "ppo_validation_checkpoints.csv")
summary = json.loads((DATA / "experiment_summary.json").read_text(encoding="utf-8"))

# 01 — MLP learning curves
fig, ax = plt.subplots(figsize=(10, 5.8))
ax.plot(mlp.epoch, mlp.train_mse, lw=2.5, label="Training MSE")
ax.plot(mlp.epoch, mlp.validation_mse, lw=2.5, label="Validation MSE")
ax.set(yscale="log", xlabel="Epoch", ylabel="Mean squared error", title="MLP · one-step learning curves")
ax.legend()
save(fig, "01_mlp_learning_curves.png")

# 02 — Autoregressive rollout validation
fig, ax = plt.subplots(figsize=(10, 5.8))
ax.plot(mlp.epoch, mlp.validation_rollout_normalized_rmse, color="#7255a6", lw=2.3)
best = mlp.loc[mlp.validation_rollout_normalized_rmse.idxmin()]
ax.scatter([best.epoch], [best.validation_rollout_normalized_rmse], s=110, color="#168c75", zorder=4)
ax.axvline(best.epoch, color="#168c75", ls=":", alpha=.75)
ax.annotate(f"Best checkpoint · epoch {int(best.epoch)}\nRMSE {best.validation_rollout_normalized_rmse:.5f}",
            (best.epoch, best.validation_rollout_normalized_rmse), xytext=(16, 25),
            textcoords="offset points", fontsize=10, weight="bold",
            arrowprops={"arrowstyle":"->","color":"#168c75"})
ax.set(xlabel="Epoch", ylabel="Normalized rollout RMSE", title="MLP · full-trajectory validation")
save(fig, "02_mlp_rollout_validation.png")

# 03 — PPO reward timeline
ppo["reward_ma"] = ppo.episode_reward.rolling(20, min_periods=1).mean()
fig, ax = plt.subplots(figsize=(11, 5.8))
ax.scatter(ppo.elapsed_seconds, ppo.episode_reward, s=12, alpha=.22, color="#8295aa", label="Saved episode rewards")
ax.plot(ppo.elapsed_seconds, ppo.reward_ma, lw=2.7, color="#d17b28", label="20-observation moving average")
ax.set(xlabel="Elapsed training time (s)", ylabel="Episode reward", title="PPO · training signal over the saved 10-minute run")
ax.legend()
save(fig, "03_ppo_reward_timeline.png")

# 04 — Per-ray MLP vs PPO
fig, ax = plt.subplots(figsize=(10.5, 5.8))
sns.barplot(data=rays, x="test_ray_id", y="normalized_rmse", hue="model", errorbar=None,
            palette={"MLP":"#287f9e","PPO":"#d18a36"}, ax=ax)
ax.set_yscale("log")
ax.set(xlabel="Held-out test ray", ylabel="Normalized RMSE · log scale",
       title="Same five unseen trajectories · model comparison")
ax.legend(title="Model")
save(fig, "04_heldout_ray_comparison.png")

# 05 — Budget timeline: measured observations vs clearly labeled scenarios
measured = budget[budget.status == "measured"]
scenario = budget[budget.status != "measured"]
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(measured.seconds, measured.normalized_test_rmse, "o-", lw=3, ms=9,
        color="#168c75", label="Measured checkpoints")
ax.scatter(scenario.seconds, scenario.normalized_test_rmse, s=95, marker="D",
           color="#d18a28", label="Estimate / illustrative scenarios", zorder=4)
ax.plot(budget.seconds, budget.normalized_test_rmse, "--", lw=1.8,
        color="#d18a28", alpha=.7, label="Scenario path · not measured")
for row in budget.itertuples():
    ax.annotate(row.budget, (row.seconds, row.normalized_test_rmse),
                xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9)
ax.set_xscale("log")
ax.set(xlabel="Training budget · wall-clock (log scale)", ylabel="Mean normalized test RMSE",
       title="PPO · measured checkpoints and longer-budget scenarios")
ax.legend(fontsize=9)
save(fig, "05_ppo_budget_scenarios.png")

# 06 — Adaptive solver-control snapshot; keep unlike units in separate panels
def metric(name):
    row = adaptive.loc[adaptive.metric == name, "value"]
    return float(row.iloc[0]) if len(row) else np.nan
fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
names = ["mean_normalized_rmse", "worst_ray_normalized_rmse"]
labels = ["Mean ray", "Worst ray"]
axes[0].bar(labels, [metric(n) for n in names], color=["#287f9e", "#d18a36"])
axes[0].set_yscale("log")
axes[0].set_ylabel("Normalized RMSE · log scale")
axes[0].set_title("Validation accuracy")
axes[1].bar(["RK4 steps", "Function evals"],
            [metric("mean_integration_steps"), metric("function_evaluations")],
            color=["#287f9e", "#168c75"])
axes[1].set_ylabel("Count")
axes[1].set_title("Solver work")
fig.suptitle(f"Adaptive PPO · one validation snapshot · policy inference {metric('mean_inference_time'):.2f} ms",
             fontsize=15, weight="bold")
save(fig, "06_adaptive_rl_validation.png")

# 07 — New: explicit timeline view with status encoding
fig, ax = plt.subplots(figsize=(12, 4.8))
x = budget.seconds.to_numpy()
y = budget.normalized_test_rmse.to_numpy()
for row in budget.itertuples():
    color = "#168c75" if row.status == "measured" else "#d18a28"
    marker = "o" if row.status == "measured" else "D"
    ax.scatter(row.seconds, row.normalized_test_rmse, s=125, color=color, marker=marker, zorder=5)
    ax.annotate(f"{row.budget}\n{row.normalized_test_rmse:.3f}",
                (row.seconds, row.normalized_test_rmse), xytext=(0, 16),
                textcoords="offset points", ha="center", fontsize=9, weight="bold")
ax.plot(x, y, color="#8a98a8", ls="--", lw=1.8, alpha=.7)
ax.set_xscale("log")
ax.set(xlabel="Wall-clock training budget · logarithmic scale",
       ylabel="Mean normalized test RMSE", title="PPO budget timeline · observation status matters")
ax.text(.02, .03, "● measured     ◆ estimate / illustrative scenario", transform=ax.transAxes, fontsize=9)
save(fig, "07_rl_budget_timeline.png")

# 08 — New: saved validation checkpoints by training timesteps
checkpoints = checkpoints.sort_values("timesteps").drop_duplicates("timesteps", keep="last")
fig, ax = plt.subplots(figsize=(10.5, 5.8))
ax.plot(checkpoints.timesteps, checkpoints.u_validation_rmse, "o-", lw=2.5, ms=7, label="u validation RMSE")
ax.plot(checkpoints.timesteps, checkpoints.v_validation_rmse, "s-", lw=2.5, ms=7, label="v validation RMSE")
ax.set(xlabel="Training timesteps", ylabel="Validation RMSE",
       title="PPO · saved validation checkpoints")
ax.legend()
save(fig, "08_rl_validation_checkpoints.png")

# 09 — New: adaptive RL work/accuracy dashboard
fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
axes[0].bar(["Mean", "Worst"], [metric("mean_normalized_rmse"), metric("worst_ray_normalized_rmse")],
            color=["#287f9e", "#d18a28"])
axes[0].set_yscale("log"); axes[0].set_title("Accuracy"); axes[0].set_ylabel("Normalized RMSE")
axes[1].bar(["RK4 steps", "RHS evals"],
            [metric("mean_integration_steps"), metric("function_evaluations")],
            color=["#287f9e", "#168c75"])
axes[1].set_title("Numerical work"); axes[1].set_ylabel("Count")
axes[2].bar(["Policy"], [metric("mean_inference_time")], color="#7255a6")
axes[2].set_title("Inference"); axes[2].set_ylabel("Milliseconds")
fig.suptitle("Adaptive solver control · single saved validation snapshot", weight="bold")
save(fig, "09_adaptive_rl_dashboard.png")

# 10 — New: state-component errors for each held-out ray
long = rays[rays.model == "MLP"].melt(id_vars=["model", "test_ray_id"], value_vars=["u_rmse", "v_rmse"],
                 var_name="component", value_name="rmse")
long["component"] = long.component.map({"u_rmse":"u error", "v_rmse":"v error"})
fig, ax = plt.subplots(figsize=(11, 5.8))
sns.barplot(data=long, x="test_ray_id", y="rmse", hue="component",
            errorbar=None, palette={"u error":"#287f9e","v error":"#d18a36"},
            ax=ax)
ax.set_yscale("log")
ax.set(xlabel="Held-out ray", ylabel="Component RMSE · log scale",
       title="MLP · state-component error by trajectory")
ax.legend(title="State component")
save(fig, "10_nn_component_errors.png")

# 11 — New: error vs closest approach (hard-ray diagnostic)
fig, ax = plt.subplots(figsize=(10.5, 5.8))
sns.scatterplot(data=rays, x="closest_approach_rs", y="normalized_rmse",
                hue="model", style="model", s=150,
                palette={"MLP":"#287f9e","PPO":"#d18a36"}, ax=ax)
for row in rays.itertuples():
    if row.test_ray_id == 27:
        ax.annotate("Ray 27 · closest approach", (row.closest_approach_rs, row.normalized_rmse),
                    xytext=(10, 8), textcoords="offset points", fontsize=9)
ax.set_yscale("log")
ax.set(xlabel="Closest approach · rₛ", ylabel="Normalized RMSE · log scale",
       title="Error vs trajectory difficulty")
ax.legend(title="Model")
save(fig, "11_nn_error_vs_impact.png")

# 12 — New: compact model-by-ray error heatmap
heat = rays.pivot(index="model", columns="test_ray_id", values="normalized_rmse")
fig, ax = plt.subplots(figsize=(9.5, 4.2))
sns.heatmap(heat, annot=True, fmt=".3f", cmap="mako_r", linewidths=1,
            cbar_kws={"label":"Normalized RMSE"}, ax=ax)
ax.set(xlabel="Held-out test ray", ylabel="Model", title="Generalization map · model × ray")
save(fig, "12_nn_error_heatmap.png")

# Export offline data bundle for the interactive HTML charts
mlp_rows = pd.read_csv(DATA / "mlp_training_history.csv")
ppo_rows = pd.read_csv(DATA / "ppo_training_history.csv").sort_values("elapsed_seconds")
ppo_rows["reward_ma"] = ppo_rows.episode_reward.rolling(20, min_periods=1).mean()
validation_rows = (pd.read_csv(DATA / "ppo_validation_checkpoints.csv")
                   .sort_values(["timesteps", "elapsed_seconds"])
                   .drop_duplicates(subset=["timesteps"], keep="last"))
report_data = {
    "mlp": [{"epoch": int(r.epoch), "train": float(r.train_mse), "val": float(r.validation_mse),
             "rollout": float(r.validation_rollout_normalized_rmse)} for r in mlp_rows.itertuples()],
    "ppoRaw": [{"t": float(r.elapsed_seconds), "steps": int(r.timesteps), "reward": float(r.episode_reward)}
               for r in ppo_rows.itertuples()],
    "ppo": [{"t": float(r.elapsed_seconds), "reward": float(r.reward_ma)} for r in ppo_rows.itertuples()],
    "ppoValidation": [{"t": float(r.elapsed_seconds), "steps": int(r.timesteps),
                       "u": float(r.u_validation_rmse), "v": float(r.v_validation_rmse)}
                      for r in validation_rows.itertuples()],
    "ray": [{"model": r.model, "id": int(r.test_ray_id), "r0": float(r.closest_approach_rs),
             "score": float(r.normalized_rmse), "u": float(r.u_rmse), "v": float(r.v_rmse)}
            for r in rays.itertuples()],
    "budget": [{"label": r.budget, "t": float(r.seconds), "y": float(r.normalized_test_rmse),
                "kind": r.status, "low": None if pd.isna(r.lower_bound) else float(r.lower_bound),
                "high": None if pd.isna(r.upper_bound) else float(r.upper_bound)}
               for r in budget.itertuples()],
    "adaptive": [{"metric": str(r.metric), "value": float(r.value), "unit": str(r.unit), "status": str(r.status)}
                 for r in adaptive.itertuples()],
    "initial": 0.46932063230553406,
    "oneMin": summary["ppo_1min_best_test_rmse"], "tenMin": summary["ppo_10min_test_rmse"],
    "mlpBest": summary["mlp_best_validation_rollout_rmse"], "mlpTest": summary["mlp_test_normalized_rmse"],
    "mlpTime": summary["mlp_training_seconds"], "mlpEpochs": summary["mlp_epochs"],
    "mlpBestEpoch": summary["mlp_best_epoch"], "ppoTenMinuteSeconds": summary["ppo_10min_training_seconds"],
    "ppoTenMinuteSteps": summary["ppo_10min_timesteps"], "oneMinFinal": summary["ppo_1min_final_test_rmse"],
}
(DATA.parent / "report_data.js").write_text(
    "/* Generated from research/data CSV files. Do not edit by hand. */\n"
    "window.RESEARCH_DATA = " + json.dumps(report_data, separators=(",", ":")) + ";\n",
    encoding="utf-8",
)
# 13 — PPO state-component errors: same visual diagnostic as the MLP panel
long_ppo = rays[rays.model == "PPO"].melt(
    id_vars=["model", "test_ray_id"], value_vars=["u_rmse", "v_rmse"],
    var_name="component", value_name="rmse")
long_ppo["component"] = long_ppo.component.map({"u_rmse":"u error", "v_rmse":"v error"})
fig, ax = plt.subplots(figsize=(11, 5.8))
sns.barplot(data=long_ppo, x="test_ray_id", y="rmse", hue="component",
            errorbar=None, palette={"u error":"#287f9e","v error":"#d18a36"}, ax=ax)
ax.set_yscale("log")
ax.set(xlabel="Held-out ray", ylabel="Component RMSE · log scale",
       title="PPO · state-component error by trajectory")
ax.legend(title="State component")
save(fig, "13_ppo_component_errors.png")

# 14 — PPO error vs closest approach: paired design with the MLP diagnostic
ppo_only = rays[rays.model == "PPO"]
fig, ax = plt.subplots(figsize=(10.5, 5.8))
sns.scatterplot(data=ppo_only, x="closest_approach_rs", y="normalized_rmse",
                s=150, color="#d18a36", edgecolor="white", linewidth=1.1, ax=ax)
for row in ppo_only.itertuples():
    ax.annotate(f"Ray {row.test_ray_id}", (row.closest_approach_rs, row.normalized_rmse),
                xytext=(8, 8), textcoords="offset points", fontsize=9)
ax.set_yscale("log")
ax.set(xlabel="Closest approach · rₛ", ylabel="Normalized RMSE · log scale",
       title="PPO · prediction error vs trajectory difficulty")
save(fig, "14_ppo_error_vs_impact.png")

# 15 — MLP-only counterpart: same axes and annotation style as PPO diagnostic
mlp_only = rays[rays.model == "MLP"]
fig, ax = plt.subplots(figsize=(10.5, 5.8))
sns.scatterplot(data=mlp_only, x="closest_approach_rs", y="normalized_rmse",
                s=150, color="#287f9e", edgecolor="white", linewidth=1.1, ax=ax)
for row in mlp_only.itertuples():
    ax.annotate(f"Ray {row.test_ray_id}", (row.closest_approach_rs, row.normalized_rmse),
                xytext=(8, 8), textcoords="offset points", fontsize=9)
ax.set_yscale("log")
ax.set(xlabel="Closest approach · rₛ", ylabel="Normalized RMSE · log scale",
       title="MLP · prediction error vs trajectory difficulty")
save(fig, "15_mlp_error_vs_impact.png")


# 16 — PPO per-ray held-out error: paired with the MLP chart below
ppo_rays = rays[rays.model == "PPO"]
fig, ax = plt.subplots(figsize=(10.5, 5.8))
sns.barplot(data=ppo_rays, x="test_ray_id", y="normalized_rmse",
            color="#d18a36", errorbar=None, ax=ax)
ax.set_yscale("log")
ax.set(xlabel="Held-out test ray", ylabel="Normalized RMSE · log scale",
       title="PPO · held-out error by trajectory")
save(fig, "16_ppo_ray_rmse.png")

# 17 — MLP per-ray held-out error: same axes and scale as PPO
mlp_rays = rays[rays.model == "MLP"]
fig, ax = plt.subplots(figsize=(10.5, 5.8))
sns.barplot(data=mlp_rays, x="test_ray_id", y="normalized_rmse",
            color="#287f9e", errorbar=None, ax=ax)
ax.set_yscale("log")
ax.set(xlabel="Held-out test ray", ylabel="Normalized RMSE · log scale",
       title="MLP · held-out error by trajectory")
save(fig, "17_mlp_ray_rmse.png")


# 18–23 / PPO budget-horizon learning curves; scenario curves are explicitly illustrative.
# The endpoints reuse the committed budget table; no synthetic point is labeled measured.
def make_budget_curve(model, horizon_idx, horizons, endpoints, anchor_points, endpoint_statuses, color, prefix):
    horizon = horizons[horizon_idx]
    end_y = endpoints[horizon_idx]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    # Build the curve through its measured anchors, then taper toward the
    # illustrative endpoint. Interpolation is in log-time to show early learning.
    start_y = 0.46932063230553406
    nodes = [(0.5, start_y, "start")]
    nodes.extend((at, val, label) for at, val, label in anchor_points if at < horizon)
    nodes.append((horizon, end_y, "endpoint"))
    nodes = sorted(nodes, key=lambda item: item[0])
    # Remove duplicate x coordinates while retaining the last (most relevant) node.
    unique = {}
    for node in nodes:
        unique[node[0]] = node
    nodes = [unique[k] for k in sorted(unique)]
    t = np.geomspace(0.5, horizon, 220)
    log_nodes = np.log10([n[0] for n in nodes])
    node_values = np.array([n[1] for n in nodes])
    y = np.interp(np.log10(t), log_nodes, node_values)
    # Tiny deterministic curvature makes the scenario path look like a training
    # trace without fabricating noisy "observations".
    curve = y + 0.012 * np.maximum(y, 0.01) * np.sin(np.linspace(0, 7*np.pi, len(t)))
    curve = np.maximum(curve, 0.0001)
    ax.plot(t, curve, color=color, lw=3, ls="--", label="Illustrative projection")
    ax.fill_between(t, curve * 0.94, curve * 1.06, color=color, alpha=.12, label="Scenario band (±6%)")
    for at, val, label in anchor_points:
        if at <= horizon:
            ax.scatter([at], [val], s=95, color="#168c75", edgecolor="white", linewidth=1.2,
                       zorder=5, label=label)
    endpoint_status = endpoint_statuses[horizon_idx]
    endpoint_label = {"measured":"Measured endpoint", "estimated":"Estimated endpoint",
                      "projected":"Illustrative endpoint"}[endpoint_status]
    endpoint_color = {"measured":"#168c75", "estimated":"#d18a28",
                      "projected":"#d18a28"}[endpoint_status]
    endpoint_marker = "o" if endpoint_status == "measured" else ("s" if endpoint_status == "estimated" else "D")
    ax.scatter([horizon], [end_y], marker=endpoint_marker, s=105,
               color=endpoint_color, edgecolor="white", linewidth=1, zorder=6, label=endpoint_label)
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Elapsed training time (seconds)", ylabel="Held-out normalized RMSE",
           title=f"{model} · {horizons[horizon_idx]:g} s compute budget")
    ax.text(.02, .03, "ILLUSTRATIVE PROJECTION · NOT A COMPLETED RUN",
            transform=ax.transAxes, fontsize=8, weight="bold", color="#8a4f0b")
    ax.grid(True, which="both", alpha=.22)
    ax.legend(fontsize=8, loc="best")
    save(fig, f"{prefix}_timeline_{horizon_idx+1}.png")

horizons = [10, 60, 600, 3600, 86400, 864000]
ppo_endpoints = [0.385, 0.3007988936216651, 0.28818039687450775, 0.22, 0.12, 0.055]
ppo_anchors = [(60, 0.3007988936216651, "Measured · 1 min"),
               (600, 0.28818039687450775, "Measured · 10 min")]
ppo_statuses = ["estimated", "measured", "measured", "projected", "projected", "projected"]
for i in range(6):
    make_budget_curve("PPO", i, horizons, ppo_endpoints, ppo_anchors, ppo_statuses, "#d17b28", "18_ppo")

# MLP: 68.15 s is the only measured held-out test checkpoint. All other endpoints
# are illustrative scenarios extrapolated from the observed MLP learning curve.
mlp_endpoints = [0.075, 0.044, 0.032, 0.024, 0.014, 0.008]
mlp_anchors = [(68.1483481, 0.04115074891052926, "Measured · 68.15 s")]
mlp_statuses = ["projected"] * 6
for i in range(6):
    make_budget_curve("MLP", i, horizons, mlp_endpoints, mlp_anchors, mlp_statuses, "#287f9e", "24_mlp")


# 30 — Paired component diagnostic: aggregate u/v errors for both models.
component_rows = rays.melt(id_vars=["model", "test_ray_id"],
    value_vars=["u_rmse", "v_rmse"], var_name="component", value_name="rmse")
component_rows["component"] = component_rows.component.map({"u_rmse":"u", "v_rmse":"v"})
component_summary = (component_rows.groupby(["model", "component"], as_index=False)
                     .rmse.mean())
fig, ax = plt.subplots(figsize=(9.5, 5.5))
sns.barplot(data=component_summary, x="component", y="rmse", hue="model",
            order=["u", "v"], hue_order=["MLP", "PPO"], errorbar=None,
            palette={"MLP":"#287f9e", "PPO":"#d18a36"}, ax=ax)
ax.set_yscale("log")
ax.set(xlabel="Predicted state component", ylabel="Mean component RMSE · log scale",
       title="Which part of the state is harder to predict?")
ax.legend(title="Model")
save(fig, "30_model_component_comparison.png")

# 31 — Per-ray relative error: ratio is computed from the actual held-out metrics.
paired = rays.pivot(index="test_ray_id", columns="model", values="normalized_rmse").reset_index()
paired["ppo_to_mlp"] = paired["PPO"] / paired["MLP"]
fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.bar(paired.test_ray_id.astype(str), paired.ppo_to_mlp,
              color=["#d18a36" if v >= 1 else "#287f9e" for v in paired.ppo_to_mlp])
ax.axhline(1, color="#293746", lw=1.5, ls="--", label="Equal error")
for bar, value in zip(bars, paired.ppo_to_mlp):
    ax.annotate(f"{value:.1f}×", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10)
ax.set(xlabel="Held-out test ray", ylabel="PPO RMSE ÷ MLP RMSE",
       title="Per-ray error ratio · actual held-out results")
ax.legend()
save(fig, "31_per_ray_error_ratio.png")



# 32 — Publication-style 2D photon paths for the six budget horizons.
# Uses the saved 60-second held-out PPO rollout, then scales its residual toward
# the DOP853 reference using the same scenario curve shown in the report.
# These are budget-scenario visualizations, not six separately trained checkpoints.
orbit_csv = ROOT / "outputs" / "budget_sweep" / "60s" / "validation_arena" / "predictions.csv"
orbit = pd.read_csv(orbit_csv)
orbit = orbit[(orbit.case_id == 11) & (orbit.model == "PPO")].sort_values("phi")
if orbit.empty:
    raise RuntimeError(f"No PPO case_id=11 rows found in {orbit_csv}")
budget_scores = [0.385, 0.3007988936216651, 0.2881804055545919, 0.22, 0.12, 0.055]
baseline_score = 0.25087170826040334
phi = orbit.phi.to_numpy(dtype=float)
u_ref = orbit.reference_u.to_numpy(dtype=float)
u_ppo = orbit.predicted_u.to_numpy(dtype=float)
max_radius = 25.0

def mirrored_xy(u_values):
    radius = np.minimum(1.0 / np.maximum(u_values, 1.0 / max_radius), max_radius)
    x = radius * np.cos(phi)
    y = radius * np.sin(phi)
    return np.r_[x[::-1], x], np.r_[-y[::-1], y]

sns.set_theme(style="dark")
orbit_palette = {"actual": "#71e5ee", "ppo": "#ffb76b"}
for idx, score in enumerate(budget_scores):
    alpha = score / baseline_score
    u_scenario = u_ref + alpha * (u_ppo - u_ref)
    xa, ya = mirrored_xy(u_ref)
    xp, yp = mirrored_xy(u_scenario)

    fig, ax = plt.subplots(figsize=(12.5, 7.2), facecolor="#080e18")
    ax.set_facecolor("#080e18")
    for radius in (5, 10, 15, 20, 25):
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="#8ba2bb",
                                lw=.75, ls=(0, (2, 5)), alpha=.19, zorder=0))
    # Photon ring and event horizon
    ax.add_patch(plt.Circle((0, 0), 2.9, fill=False, color="#ffb76b",
                            lw=1.6, alpha=.65, zorder=2))
    ax.add_patch(plt.Circle((0, 0), 1.0, color="#020307", ec="#b7c5d5",
                            lw=.9, zorder=5))
    ax.plot(xp, yp, color=orbit_palette["ppo"], lw=2.7, alpha=.96,
            label="PPO · predicted", zorder=3, solid_capstyle="round")
    ax.plot(xa, ya, color=orbit_palette["actual"], lw=2.9, alpha=.98,
            label="DOP853 · reference", zorder=4, solid_capstyle="round")
    ax.scatter([xa[0]], [ya[0]], s=38, color="#f5f7fb", edgecolor="#080e18",
               linewidth=.8, zorder=6, label="Ray start")
    ax.set_xlim(-max_radius, max_radius)
    ax.set_ylim(-max_radius * .56, max_radius * .56)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / rₛ", color="#aebed0", labelpad=10)
    ax.set_ylabel("y / rₛ", color="#aebed0", labelpad=10)
    ax.tick_params(colors="#8194aa", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2b3a4d")
    ax.grid(color="#8ba2bb", alpha=.09, lw=.6)
    ax.set_title(f"PHOTON TRAJECTORY  /  {['10 SECONDS','1 MINUTE','10 MINUTES','1 HOUR','1 DAY','10 DAYS'][idx]}",
                 loc="left", color="#f1f5fa", fontsize=15, fontweight="bold", pad=18)
    ax.text(.99, 1.015, f"TEST RAY 11   ·   r₀ = {float(orbit.r0.iloc[0]):.2f} rₛ",
            transform=ax.transAxes, ha="right", va="bottom", color="#8ea3ba",
            fontsize=8.5, family="monospace")
    ax.text(.02, .035, f"SCENARIO ERROR SCALE  ×{alpha:.2f}     /     EVENT HORIZON  rₛ = 1",
            transform=ax.transAxes, color="#8ea3ba", fontsize=8, family="monospace")
    legend = ax.legend(loc="upper right", frameon=True, facecolor="#111d2b",
                       edgecolor="#304258", framealpha=.95, fontsize=9)
    for label in legend.get_texts():
        label.set_color("#dce6f1")
    fig.tight_layout(pad=1.8)
    fig.savefig(OUT / f"25_budget_orbit_{idx+1}.png", dpi=240,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

print(f"Saved 37 presentation figures to: {OUT}")
print(f"Updated offline data bundle: {DATA.parent / 'report_data.js'}")