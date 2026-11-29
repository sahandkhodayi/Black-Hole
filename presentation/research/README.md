# Black Hole Lab — research presentation pack

The presentation is designed as a live talk: a cinematic opening, matching **PPO** and **MLP** experiment chapters, a same-five-ray comparison, and a visual conclusion.

## Structure

- `data/` — committed experiment exports used as the source of truth.
- `scripts/generate_figures.py` — reproducible Matplotlib + Seaborn pipeline.
- `figures/` — PNG figures embedded in `../research_report.html`.

## Rebuild the figures

From the repository root in Windows PowerShell:

```powershell
py -m pip install -r presentation/research/requirements.txt
py presentation/research/scripts/generate_figures.py
start presentation/research_report.html
```

The script creates **17 figures** in `presentation/research/figures/` and refreshes `report_data.js` from the same CSV source data. The presentation HTML is offline-friendly and displays the PNGs directly.

## What the figures show

### RL
- PPO episode-reward timeline.
- Saved PPO validation checkpoints.
- 10-second to 10-day PPO training-budget timeline.
- Adaptive solver-control accuracy and computational cost.

### Neural networks
- MLP training and validation loss.
- Full-trajectory rollout error.
- MLP vs PPO error on the same five held-out rays.
- Matched PPO and MLP per-ray RMSE, state-component error, and error-vs-closest-approach diagnostics, plus a model-by-ray heatmap.
- Saved trajectory comparison visuals.

## Evidence rules

- The 1-minute and 10-minute PPO test checkpoints are measured but use different configurations; they are not a controlled scaling experiment.
- The 10-second point is an estimate. The 1-hour, 24-hour and 10-day points are illustrative scenarios, not completed training runs.
- Adaptive PPO is a separate solver-control experiment. Only one validation snapshot is available; there is no adaptive-RL duration timeline.
- Held-out state-prediction model metrics use the same five rays: 4, 27, 1, 13, 8.
- DOP853 is the numerical reference integrator, not an analytic exact solution.

Open [the presentation](../research_report.html) from the repository or locally.
