#!/usr/bin/env python3
"""Rebuild the Black Hole Lab research figures from committed CSV exports.

Run from the repository root:
    python presentation/research/scripts/generate_figures.py

Dependencies: pandas, matplotlib, seaborn, numpy
All figures are saved under presentation/research/figures/.
"""
from pathlib import Path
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
    "figure.dpi": 140,
    "savefig.dpi": 220,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "font.family": "DejaVu Sans",
})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# 1 — MLP training and validation loss
mlp = pd.read_csv(DATA / "mlp_training_history.csv")
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(mlp.epoch, mlp.train_mse, label="Training MSE", lw=2.4)
ax.plot(mlp.epoch, mlp.validation_mse, label="Validation MSE", lw=2.4)
ax.set(yscale="log", xlabel="Epoch", ylabel="Mean squared error",
       title="MLP learning curves")
ax.legend()
save(fig, "01_mlp_learning_curves.png")

# 2 — Autoregressive validation score, which is more informative than one-step loss
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(mlp.epoch, mlp.validation_rollout_normalized_rmse, color="#7b61a8", lw=2.2)
best = mlp.loc[mlp.validation_rollout_normalized_rmse.idxmin()]
ax.scatter([best.epoch], [best.validation_rollout_normalized_rmse],
           s=100, color="#168c75", zorder=4, label=f"Best: epoch {int(best.epoch)}")
ax.annotate(f"{best.validation_rollout_normalized_rmse:.5f}",
            (best.epoch, best.validation_rollout_normalized_rmse),
            xytext=(12, 14), textcoords="offset points", weight="bold")
ax.set(xlabel="Epoch", ylabel="Normalized rollout RMSE",
       title="MLP full-trajectory validation")
ax.legend()
save(fig, "02_mlp_rollout_validation.png")

# 3 — PPO reward: raw observations + moving average
ppo = pd.read_csv(DATA / "ppo_training_history.csv").sort_values("elapsed_seconds")
ppo["reward_ma"] = ppo.episode_reward.rolling(20, min_periods=1).mean()
fig, ax = plt.subplots(figsize=(11, 6))
ax.scatter(ppo.elapsed_seconds, ppo.episode_reward, s=11, alpha=.22,
           color="#7890a8", label="Saved reward observations")
ax.plot(ppo.elapsed_seconds, ppo.reward_ma, lw=2.6, color="#d17b28",
        label="20-observation moving average")
ax.set(xlabel="Elapsed training time (s)", ylabel="Episode reward",
       title="PPO training signal · 10-minute run")
ax.legend()
save(fig, "03_ppo_reward_timeline.png")

# 4 — Held-out trajectory comparison; logarithmic scale preserves difficult/easy rays
rays = pd.read_csv(DATA / "heldout_ray_metrics.csv")
fig, ax = plt.subplots(figsize=(11, 6))
sns.barplot(data=rays, x="test_ray_id", y="normalized_rmse", hue="model",
            errorbar=None, ax=ax, palette={"MLP": "#287f9e", "PPO": "#d18a36"})
ax.set_yscale("log")
ax.set(xlabel="Held-out test ray ID", ylabel="Normalized RMSE (log scale)",
       title="Autoregressive error on the same five unseen rays")
ax.legend(title="Model")
save(fig, "04_heldout_ray_comparison.png")

# 5 — PPO wall-clock budget. Measured and scenario points are deliberately distinct.
budget = pd.read_csv(DATA / "ppo_budget_scenarios.csv")
measured = budget[budget.status == "measured"]
scenario = budget[budget.status == "estimated"]
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(measured.seconds, measured.normalized_test_rmse, "o-",
        lw=2.8, ms=9, color="#168c75", label="Measured checkpoints")
ax.plot(budget.seconds, budget.normalized_test_rmse, "--",
        lw=2, color="#d18a36", alpha=.9, label="Illustrative scenario path")
if {"lower_bound", "upper_bound"}.issubset(scenario.columns):
    ax.fill_between(scenario.seconds, scenario.lower_bound, scenario.upper_bound,
                    color="#d18a36", alpha=.15, label="Scenario range")
for row in budget.itertuples():
    ax.annotate(row.budget, (row.seconds, row.normalized_test_rmse),
                xytext=(0, 11), textcoords="offset points", ha="center", fontsize=9)
ax.set_xscale("log")
ax.set(xlabel="Training budget (seconds, logarithmic)", ylabel="Mean normalized test RMSE",
       title="PPO training-budget comparison")
ax.legend()
save(fig, "05_ppo_budget_scenarios.png")

# 6 — Adaptive RL solver validation snapshot. Keep units explicit.
adaptive = pd.read_csv(DATA / "adaptive_rl_validation.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
err = adaptive[adaptive.metric.str.contains("rmse")]
axes[0].barh(err.metric.str.replace("_", " "), err.value, color=["#287f9e", "#d18a36"])
axes[0].set_xscale("log")
axes[0].set_xlabel("Normalized RMSE (log scale)")
axes[0].set_title("Adaptive PPO · accuracy")
cost = adaptive[adaptive.metric.isin(["mean_integration_steps", "function_evaluations", "mean_inference_time"])]
axes[1].barh(cost.metric.str.replace("_", " "), cost.value, color="#168c75")
axes[1].set_xlabel("Reported value (native unit)")
axes[1].set_title("Adaptive PPO · solver cost")
save(fig, "06_adaptive_rl_validation.png")

print(f"Saved 6 research figures to: {OUT}")
