# Jurassic Bikes — TiRex-2 on Capital Bikeshare


**Team Jurassic Bikes:** Ilknur Ulas, David Kopper, Deniz Ekmekcioglu

This repository contains the two-phase study of a frozen, zero-shot time-series foundation model on hourly bike-share demand in Washington, DC. Phase I studies the model's external forecasting behaviour. Phase II opens the model and asks what it represents versus what it actually uses, culminating in a self-contained interactive article.

---

## Task

### Phase I — external behaviour

Forecast hourly bike-share demand with pretrained **TiRex-2** and study when and how the forecasts fail.

The main controlled comparison is:

- **Calendar-only:** target history plus calendar information known in advance.
- **Calendar + past weather:** the same target and calendar inputs, plus historical weather covariates.

Phase I analyses include rolling-origin forecasts, daily error curves, signed date × hour error heatmaps, error stratification by rain/temperature/demand regime, and comparisons across context lengths and forecast start days.

### Phase II — internal behaviour

Treat the model as a function and ask which parts of the input it represents, which parts it uses, and where the forecast actually comes from.

Phase II combines:

- linear probes on frozen hidden representations,
- block-wise activation patching,
- variate attention analysis,
- xLSTM memory/gate diagnostics,
- partial dependence, ICE and exact Shapley values,
- error-regime and latent-geometry analyses,
- an interactive, self-contained HTML article.

The human-only Phase II pair asks: do windows with similar internal representations also have similar forecast errors?



---

## Model(s)

| Model | Role | Notes |
|---|---|---|
| **`NX-AI/TiRex-2`** | Primary forecaster | Pretrained zero-shot time-series foundation model. Frozen throughout; no fine-tuning or training on the bike data. 12 xLSTM blocks, 512-dimensional hidden state, 32-hour input patches, nine output quantiles. Default context up to 2048 hours |


## Dataset(s)

| Item | Details |
|---|---|
| **Trip source** | Official **Capital Bikeshare** monthly trip-history archives (Washington, DC), downloaded from the Capital Bikeshare S3 bucket. |
| **Weather source** | **Open-Meteo** historical weather archive for Washington, DC. |
| **Granularity** | Hourly. |
| **Target** | `rides_started` — total trip starts per hour. |
| **Weather covariates** | `temp`, `precip`, `humidity`, `windspeed`, `windgust`, `cloudcover`, `snowfall`; derived flags include `is_rain`, `is_heavy_rain`, `is_snow`, `weather_regime`. |
| **Calendar covariates** | `hour`, `dow`, `month`, `is_weekend`, `is_holiday` (US federal holidays). |
| **Additional trip fields** | `member_rides`, `casual_rides`, `classic_rides`, `docked_rides`, `electric_rides`, `avg_duration_min`, `avg_distance_km`. |
| **Phase II copy** | `Phase_II/AI_aided_pair/capital_hourly.csv`. |
| **Regeneration** | `data_generation.py` downloads the monthly trip archives, merges Open-Meteo weather, derives calendar/weather features and writes `capital_hourly.csv` (plus optional station-day and weather tables). |

### Evaluation subsets

- **Phase I AI-aided:** December 2023–June 2024, 198 eligible daily forecast origins, 4,752 hourly forecasts (24-hour horizon).
- **Phase I human-only:** rolling one-week forecasts across the full 2020–2026 table, with context lengths of 14, 30, 90, 180 and 365 days.
- **Phase II AI aided:** the article evaluates 330 weekly forecast windows (55,440 hourly forecasts).

---

## Repository structure

```text
.
├── README.md                              
├── data_generation.py                     ← builds capital_hourly.csv from Capital Bikeshare + Open-Meteo
├── ai_reflections_midpoint.md             ← Phase I AI reflection
├── ai_reflections_final.md                ← Phase II AI reflection
├── Final_Presentation.pdf                 ← Slide deck for the final presentation
│
├── ai-interactions/
│   ├── Jurassic_Bikes_Phase_I_AI_interaction.md            ← Phase I AI interactions
│   └── Jurassic_Bikes_Phase_II_ai_interactions.md          ← Phase II AI interactions
│
├──workload.json
├──team-info.json

CODE for Phase I and Phase II seperated by folders for AI-aided and Human-only pairs
├── Phase_I/
│   ├── AI_aided_pair/
│   │   └── Jurassic_Bikes_Phase_I_AI_part.ipynb
│   └── Human_only_pair/
│       └── Phase_I_human_only.ipynb
│
└── Phase_II/
    ├── AI_aided_pair/
    │   ├── README_Phase_II.md             ← detailed pipeline/reproduction notes
    │   ├── capital_hourly.csv             ← shared hourly dataset
    │   ├── phase1_visuals.py              ← Phase I profile tables used by the article
    │   ├── phase2_core_pipeline.py        ← Stage 1–4 forecasts/embeddings/artifacts
    │   ├── phase2_deep_analysis.py        ← probes, patching, attention, xLSTM, IML
    │   ├── build_article.py               ← builds the self-contained article
    │   ├── requirements-article.txt
    │   ├── requirements-pipeline.txt
    │   └── article/
    │       ├── template.html
    │       ├── styles.css
    │       ├── app.js
    │       ├── index.html                 ← generated article
    │       └── whole/
    │           └── index.html
    └── Human_only_pair/
        └── Jurassic_Bikes_Phase_ll_Human_only.ipynb
```

### Where each phase and pair lives

| Phase | Pair | Code location | What it contains |
|---|---|---|---|
| **Phase I** | AI-aided | `Phase_I/AI_aided_pair/Jurassic_Bikes_Phase_I_AI_part.ipynb` | Controlled calendar-only vs calendar+past-weather comparison, 198-day rolling evaluation, error and weather analyses. |
| **Phase I** | Human-only | `Phase_I/Human_only_pair/Phase_I_human_only.ipynb` | One-week rolling forecasts, context-length comparison, day-type bias, rainfall counterfactuals and start-day effects. |
| **Phase II** | AI-aided | `Phase_II/AI_aided_pair/` | Full mechanistic pipeline: forecasts, embeddings, probes, patching, attention, xLSTM diagnostics, PDP/ICE/Shapley, article builder and generated article. |
| **Phase II** | Human-only | `Phase_II/Human_only_pair/Jurassic_Bikes_Phase_ll_Human_only.ipynb` | Phase II PCA of the 512-dimensional pre-head representation and nearest-neighbour comparison of daily forecast errors. |

Some notebooks retain their original Phase I title/header when they were extended for Phase II. The **folder name plus the section headings** are the authoritative map of the submitted pair/phase. In particular, `Phase_II/Human_only_pair` reuses the Phase I rolling-forecast notebook as its base and appends the PCA/nearest-neighbour section. The title still says "Phase I". 


## AI interaction records


- `ai-interactions/Jurassic_Bikes_Phase_I_AI_interaction.md`
- `ai-interactions/Jurassic_Bikes_Phase_II_ai_interactions.md`
- `ai_reflections_midpoint.md`
- `ai_reflections_final.md`

