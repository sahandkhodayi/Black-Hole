# Black Hole Lab

**A numerical-physics and machine-learning study of photon trajectories around a Schwarzschild black hole.**

This repository explores gravitational light bending, numerical ODE integration, and data-driven trajectory prediction. It includes a browser-based presentation, experiment figures and data, and the Python research code used for the numerical and machine-learning experiments.

> **Want to see the project?** Start with the interactive HTML presentation. You do not need Python, Node.js, or a virtual environment to view it.

## Preview

### Photon trajectories

![Reference and predicted photon trajectories](presentation/research/figures/05_reference_trajectory_gallery.png)

### MLP and PPO comparison

![Trajectory prediction comparison](presentation/research/figures/04_trajectory_prediction_comparison.png)

![Model component comparison](presentation/research/figures/30_model_component_comparison.png)

![Per-ray error comparison](presentation/research/figures/31_per_ray_error_ratio.png)

## Open the presentation

The presentation is a local HTML page with a cinematic black-hole introduction, an interactive photon-orbit demonstration, experiment visualizations, and an MLP-versus-PPO comparison.

### Option A — Download only the presentation folder with Git

On Windows, open PowerShell and run:

```powershell
cd Desktop

git clone --depth 1 --filter=blob:none --sparse https://github.com/sahandkhodayi/Black-Hole.git

cd Black-Hole

git sparse-checkout set presentation

Start-Process ".\presentation\research_report.html"
```

This checks out the `presentation/` folder rather than the entire research repository. The figures used by the report are inside `presentation/research/figures/` and are included in that folder.

### Option B — Download ZIP

1. Open the [GitHub repository](https://github.com/sahandkhodayi/Black-Hole).
2. Select **Code → Download ZIP**.
3. Extract the archive.
4. Open `presentation/research_report.html` in Chrome or Edge.

### Using the presentation

- Scroll through the page or use its navigation to move between sections.
- Use the photon-orbit controls to explore the simulated trajectory.
- Select the available training-budget views to inspect the saved visual comparisons.
- Click a research figure to open its zoom view; use the viewer controls to inspect details.
- For presenting, use browser full-screen mode (F11).

**Offline note:** The report's charts and research figures are local files and do not require a Python server. The cinematic black-hole background video is loaded from NASA's public media server, so that visual needs an internet connection. If you present offline, the report and local figures remain available, but the remote background video may not play.

## What is the research question?

The project studies how machine-learning models can approximate photon-trajectory evolution around a Schwarzschild black hole.

The numerical solver provides reference trajectories. Two learning approaches are compared:

- **MLP (supervised learning):** learns to predict the next trajectory state from training examples.
- **PPO (teacher-guided reinforcement learning):** learns trajectory-state predictions using a reward informed by the reference solution.

In the current experiment, PPO predicts the next `(u, v)` state. It does **not** control the numerical solver's step size. The MLP is a supervised model, not a PINN.

## Numerical and experimental workflow

1. Formulate the Schwarzschild photon-orbit equation as a first-order ODE system.
2. Integrate reference trajectories with SciPy's DOP853 solver.
3. Prepare trajectory data and split complete trajectories into training, validation, and held-out test sets.
4. Train the MLP and teacher-guided PPO models.
5. Evaluate both models autoregressively on the same held-out rays.
6. Compare trajectory predictions and error metrics against the numerical reference.

## Reported comparison

On the documented five-ray held-out test set:

| Metric | PPO | MLP |
|---|---:|---:|
| Mean normalized RMSE | 0.28818 | **0.04115** |
| RMSE for state component (u) | 0.10387 | **0.00394** |
| RMSE for state component (v) | 0.06793 | **0.01151** |

The MLP's mean normalized RMSE is approximately **7 times lower** than PPO's on this particular test set. This is an experiment-specific result, not a universal claim that MLPs outperform reinforcement learning.

## Repository layout

```text
presentation/
  research_report.html       # Browser-based project presentation
  research/
    figures/                 # PNG charts and trajectory visualizations
    data/                    # Experiment summaries and metric tables
    report_data.js           # Data used by the report
src/                         # Numerical, data, ML and RL implementation
data/                        # Trajectory datasets and manifests
outputs/                     # Curated final results and selected models
docs/                        # Research notes, guides and experiment details
GUIDEBOOK.md                 # Extended theory and research-design guide
```

The tracked `outputs/` directory keeps only the selected MLP and PPO checkpoints, their comparison metrics, and a small set of numerical-simulation outputs. Intermediate PPO snapshots, TensorBoard logs, exploratory run folders, and generated dashboards are intentionally left out of the submission tree.

## Run the Python research code

The HTML presentation does not need these steps. Use this section only if you want to run the numerical experiments, tests, or training scripts.

### Requirements

- Python (use a version supported by the project dependencies)
- Git
- Windows, Linux, or macOS

### Install

From the repository root, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For the machine-learning and reinforcement-learning extras used by the paired presentation experiment:

```powershell
python -m pip install -e ".[dev,rl,ml]"
```

Run the test suite:

```powershell
python -m pytest -q
```

The paired experiment and classroom demo are documented in [PRESENTATION_PIPELINE_README.md](PRESENTATION_PIPELINE_README.md). The broader research and PPO instructions are in [GUIDEBOOK.md](GUIDEBOOK.md) and the [documentation folder](docs/).

## Reproducibility and interpretation

- Compare models using the same held-out test rays and the same reference trajectories.
- Keep validation results separate from final test results.
- Treat training-budget extrapolations as projections, not measured experiments.
- The reported comparison above describes this saved experiment and its evaluation protocol; retraining can produce different results depending on configuration and random seed.

## License

See [LICENSE](LICENSE).
