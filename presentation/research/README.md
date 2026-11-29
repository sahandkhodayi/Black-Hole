# Black Hole Lab — research presentation pack

This folder separates the evidence behind the presentation from the HTML used to show it.

## Structure

- `data/` — committed, machine-readable experiment exports.
- `scripts/generate_figures.py` — reproducible Matplotlib + Seaborn plotting pipeline; also rebuilds `report_data.js`.
- `figures/` — generated publication/presentation PNGs (created by the script).

## Rebuild the figures

From the repository root:

```powershell
py -m pip install -r presentation/research/requirements.txt
py presentation/research/scripts/generate_figures.py
```

The script writes six figures to `presentation/research/figures/` and refreshes `presentation/research/report_data.js`. The report loads this JavaScript data bundle directly, so it also works when opened from Windows Explorer.

## Evidence rules

- MLP learning history and PPO reward observations are exported from saved experiment logs.
- Held-out model metrics use the same five test rays: 4, 27, 1, 13, 8.
- The 1-minute and 10-minute PPO checkpoints are measured, but came from different configurations; they are not a controlled scaling experiment.
- 10-second, 1-hour, 1-day and 10-day budget points are illustrative scenarios, not completed training runs.
- Adaptive PPO metrics are a separate solver-control validation snapshot. They must not be compared as if they were state-prediction PPO results.
- A DOP853 numerical integration is the reference trajectory; it is not an analytic exact solution.

See [the interactive report](../research_report.html) for the presentation view.
