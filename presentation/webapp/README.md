# Black Hole Lab — React presentation

A React + Vite presentation app with Framer Motion transitions, Recharts data visualizations, and Lucide icons.

## Run on Windows PowerShell

From the repository root:

```powershell
cd presentation/webapp
npm install
npm run dev
```

Open the local URL printed by Vite (normally http://127.0.0.1:5173).

## Build a static site

```powershell
npm run build
npm run preview
```

The app reads the generated research data from `../research/report_data.js` and existing figures from `../research/figures/`. Regenerate the figures/data first if you update the experiment outputs:

```powershell
cd ../..
py presentation/research/scripts/generate_figures.py
cd presentation/webapp
npm run dev
```

Timeline curves are explicitly illustrative scenarios except for the plotted measured checkpoints. The MLP's measured 68.15-second result and PPO's measured 1-minute/10-minute results are called out separately. This app does not claim the methods were trained under identical compute conditions.
