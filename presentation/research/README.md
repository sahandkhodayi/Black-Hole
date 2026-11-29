# Black Hole Lab — research presentation pack

A presentation-first report with paired PPO and MLP chapters, matched diagnostics, six matched training-budget horizons per method, a head-to-head comparison, and a visual conclusion.

## Rebuild figures

From the repository root in Windows PowerShell:

```powershell
py -m pip install -r presentation/research/requirements.txt
py presentation/research/scripts/generate_figures.py
start presentation/research_report.html
```

The generator creates 31 PNG figures and refreshes `report_data.js`.

## Matched timeline panels

Both algorithms have six individual timeline charts, all with the same layout, axes, horizon sequence, and visual language:

1. 10 seconds
2. 1 minute
3. 10 minutes
4. 1 hour
5. 1 day
6. 10 days

The curves are deliberately separated into measured anchors and illustrative projections:

- **PPO:** measured held-out checkpoints at 1 and 10 minutes; 10 seconds is estimated; 1 hour, 1 day, and 10 days are scenarios.
- **MLP:** one measured held-out test checkpoint at 68.15 seconds; all other endpoints are illustrative extrapolations.
- Smooth lines between anchors are visualized scenarios, not recorded training logs.
- Same chart styling does not imply the PPO and MLP runs are controlled equivalents.
- Adaptive PPO solver-control is a separate task and has one validation snapshot only.

The five-ray head-to-head uses the same held-out split: 4, 27, 1, 13, 8.

## Additional held-out diagnostics

The latest generator also creates two paired diagnostics directly from
`heldout_ray_metrics.csv`:

- `30_model_component_comparison.png`: mean u/v component RMSE for both models.
- `31_per_ray_error_ratio.png`: PPO-to-MLP error ratio for each held-out ray; values above 1 indicate higher PPO error.

The HTML report includes an in-page figure viewer. Click a chart to enlarge it;
use the toolbar, arrow keys, mouse wheel, or Escape to navigate and close.
The cosmic background is CSS-only and respects reduced-motion preferences.
