# Sustainable Building Energy Management

[![CI](https://github.com/reza-mansouri1998/Sustainable-Building-Energy-Management/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/reza-mansouri1998/Sustainable-Building-Energy-Management/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sustainable-building-energy-management.streamlit.app/)

A data-driven approach to electricity forecasting, anomaly detection and sustainable energy management.

This project studies historical energy measurements from the Honda R&D Europe office building. The goal is to understand normal electricity use and solar generation, identify unusual behaviour, and estimate the potential financial and environmental impact of the detected deviations.

The project combines exploratory data analysis, time-series forecasting, anomaly detection, a reusable Python pipeline and an interactive Streamlit dashboard.

## Live dashboard

**[Open the deployed Streamlit application](https://sustainable-building-energy-management.streamlit.app/)**

Explore the Honda R&D Europe office building's historical energy performance through five interactive pages: Overview, Forecasting, Anomalies, Impact and Evaluation. The application is deployed on Streamlit Community Cloud and reads saved analytical results; it does not retrain models or query Supabase during dashboard use.

## Key results

The main results below refer to the 2023 retrospective evaluation.

| Indicator | Result |
| --- | ---: |
| Potential grid electricity reduction | 4,985.64 kWh |
| Estimated wholesale electricity cost exposure | €598.25 |
| Estimated grid-associated CO₂ | 1,985.62 kg |
| Flagged 15-minute intervals | 3,621 |
| Historical anomaly events | 876 |

Ventilation contributes approximately 49% of the estimated grid electricity reduction, making it the first system worth investigating by energy impact.

These are conditional estimates based on detected deviations, not measured savings or confirmed equipment faults.

## Data

The main source is the [Honda R&D Europe building dataset](https://doi.org/10.5061/dryad.73n5tb363), published on Dryad. The analysis covers four electrical systems: office consumption, ventilation, lobby consumption and solar photovoltaic (PV) generation. The site grid meter is used to calculate the potential impact on imported electricity.

Building measurements, weather observations, wholesale electricity prices and carbon-intensity factors are retrieved through Supabase and stored in a local cache. The carbon factors represent direct fossil CO₂ associated with German electricity production, rather than marginal or lifecycle emissions.

The analysis uses 15-minute intervals, with data-quality checks and explicit handling of missing observations. Data from 2018–2022 supports exploration and model development, with 2022 used for detailed model comparisons. The 2023 data is used for retrospective evaluation. Heating and cooling as thermal energy are outside the scope.

## Methodology

The research is organized into five notebooks, each answering a different question about the building.

| Notebook | Purpose |
| --- | --- |
| [01 — Exploratory data analysis](notebooks/01_EDA.ipynb) | Understand consumption patterns, weather, missing data and measurement quality. |
| [02 — Day-ahead forecasting](notebooks/02_day_ahead_forecasting.ipynb) | Develop and compare reference models for expected power. |
| [03 — Anomaly detection](notebooks/03_Anomaly_Detection.ipynb) | Compare detectors, calibrate thresholds and identify unusual energy behaviour. |
| [04 — Financial and environmental impact](notebooks/04_Financial_Environmental_Impact.ipynb) | Estimate potential energy, cost and CO₂ impacts. |
| [05 — End-to-end evaluation](notebooks/05_End_to_End_Evaluation.ipynb) | Bring the results together, assess performance and identify investigation priorities. |

### Forecasting

The selected reference models estimate expected power for each system using historical information. Models were compared against a previous-week persistence baseline using chronological development periods.

| System | Selected reference | 2023 MAE (kW) | RMSE (kW) | R² |
| --- | --- | ---: | ---: | ---: |
| Office | CatBoost | 1.671 | 2.996 | 0.927 |
| Ventilation | Four-week median | 1.245 | 3.248 | 0.781 |
| Lobby | Extra Trees | 0.687 | 0.998 | 0.836 |
| Solar PV | Linear regression with non-negative coefficient | 3.821 | 8.379 | 0.974 |

MAE and RMSE measure prediction error; lower values are better. R² describes how well predictions explain variation in measured power. These scores use each system's full usable 2023 cohort. The PV score includes night and low-light periods, so daylight performance is also evaluated separately in the notebooks and dashboard.

The selected ventilation reference performed better during development, but the simpler weekly baseline had a lower MAE on matched 2023 observations. The PV reference uses delayed measured irradiance, not an issued day-ahead weather forecast.

### Anomaly detection

Anomalies are identified by comparing measured and expected power. The analysis focuses on excess consumption and lower-than-expected solar generation.

| System | Selected detector |
| --- | --- |
| Office | Contextual Q99 residual threshold |
| Ventilation | Global quantile threshold |
| Lobby | DBSCAN-based novelty detection |
| Solar PV | DBSCAN-based novelty detection |

Detector selection uses synthetic anomaly scenarios and comparable calibration alert rates. Consecutive flagged intervals are grouped into events. The same selected detectors and historical flags are used throughout monitoring and impact estimation.

Because confirmed historical fault labels are unavailable, classification performance is evaluated using injected synthetic anomalies.

| Metric | 2023 synthetic benchmark |
| --- | ---: |
| Accuracy | 91.16% |
| Precision | 89.49% |
| Recall | 78.90% |
| F1-score | 83.86% |

The scores are pooled across the four systems, using 9,781 evaluated intervals. They do not measure real-world equipment fault detection accuracy.

### Financial and environmental impact

Flagged power deviations are converted to energy using the 15-minute interval duration. Estimates are restricted to eligible observations and capped by measured grid imports to avoid double counting. Consumption reductions are allocated first, followed by potential PV recovery within the remaining grid import.

Wholesale prices and carbon-intensity factors are then applied to the allocated energy. Alternative residual estimates are used to examine sensitivity to the assumptions. Missing periods are not extrapolated.

## Project architecture

```text
Supabase → Local source cache
                  |
        +---------+---------+
        |                   |
   Research notebooks   Python package
        |                   |
   notebook_runs/       Ingestion
                            |
                        Processing
                            |
                         Training
                            |
                        Evaluation
                            |
                     application_runs/
                            |
                    Streamlit dashboard
```

The notebooks and Python package use the same source data but compute and save their results independently. The application does not execute notebooks or use notebook-generated models and predictions as inputs.

The pipeline saves stage manifests with artifact checksums and upstream references. The dashboard verifies the relevant manifests and file checksums before displaying results. Logging records execution stages, runtime and memory usage.

## Project structure

```text
.
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── notebooks/                     # Research and model development
├── src/sustainable_building_energy_management/
│   ├── ingestion/                  # Supabase access and local cache
│   ├── processing/                 # Cleaning, validation and features
│   ├── training/                   # Forecasting and anomaly detection
│   ├── evaluation/                 # Performance and impact estimates
│   ├── pipeline/                   # End-to-end execution
│   └── utils/                      # Logging and error handling
├── scripts/                       # Data management scripts
├── tests/                         # Package and dashboard tests
├── artifacts/                     # Saved research and application results
├── app.py                         # Streamlit dashboard
├── .env.example
├── .gitattributes
├── .gitignore
├── requirements.txt
├── setup.py
└── README.md
```

Local data, logs, private credentials, temporary experiments and large trained model binaries are not required in the public repository. The pipeline can regenerate the analytical outputs when the source data is available.

## Getting started

Use Python 3.12. Run the commands from the project root.

### 1. Install the project

```bash
python -m venv venv
```

Activate the virtual environment:

```cmd
:: Windows Command Prompt
venv\Scripts\activate
```

```bash
# Linux / macOS
source venv/bin/activate
```

Install the dependencies and the local package:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
```

### 2. Run the Streamlit dashboard

The [deployed dashboard](https://sustainable-building-energy-management.streamlit.app/) can be opened in a browser without installing the project locally. To run it locally, use the following command. If the completed dashboard artifacts are already available, no cloud connection or model training is needed.

```bash
python -m streamlit run app.py
```

The dashboard opens in the browser, normally at `http://localhost:8501`. It has five pages:

- **Overview:** key indicators, system comparison and investigation priorities.
- **Forecasting:** actual and expected power, model performance and baseline comparison.
- **Anomalies:** flagged intervals, events and date-based exploration.
- **Impact:** estimated energy, cost and CO₂ impacts by system and month.
- **Evaluation:** synthetic classification metrics, confusion matrices and coverage.

The dashboard is read-only. Changing a filter does not train models, contact Supabase or overwrite analytical results.

### 3. Regenerate the analytical results (optional)

For data retrieval, configure access to the project’s Supabase source using the settings documented in `.env.example`. The relevant environment variables are `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY`. A compatible source cache or access to the configured datasets is required. Never commit private credentials.

Run the full pipeline:

```bash
python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage all
```

Individual stages can also be run in order:

```bash
python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage ingestion
python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage processing
python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage training
python -m sustainable_building_energy_management.pipeline.end_to_end_pipeline --stage evaluation
```

Each downstream stage requires the completed upstream artifacts. Use `--help` to see additional options, including refreshing source data and exporting synthetic benchmark evidence.

To reproduce the research separately, make the same source cache available and execute notebooks 01–05 in order.

## Testing and CI/CD

The project uses pytest for the computational package and Streamlit's `AppTest` for dashboard functionality. The standard test suite covers the analytical pipeline and dashboard; three optional notebook parity tests require the local source cache and notebook artifacts.

```bash
# Standard package and dashboard tests
python -m pytest tests/ -q

# Dashboard tests only
python -m pytest tests/test_app.py -v
```

The dashboard success-path tests require the completed application artifacts. Error-path tests use isolated temporary files. Real-data notebook parity tests are optional and require the complete source cache and notebook artifacts.

The [GitHub Actions CI workflow](https://github.com/reza-mansouri1998/Sustainable-Building-Energy-Management/actions/workflows/ci.yml) runs on pushes and pull requests to `main`, and can also be started manually. It uses Python 3.12, installs the dependencies and local package, checks dependency consistency, runs the pipeline tests, verifies that the tests did not modify saved dashboard artifacts, and runs the Streamlit dashboard tests. Optional notebook parity tests remain disabled in CI because they require local research data.

## Deployment

The dashboard is deployed on **Streamlit Community Cloud** and is available at [sustainable-building-energy-management.streamlit.app](https://sustainable-building-energy-management.streamlit.app/).

| Deployment setting | Value |
| --- | --- |
| Repository | `reza-mansouri1998/Sustainable-Building-Energy-Management` |
| Branch | `main` |
| Main file | `app.py` |
| Python version | 3.12 |
| Dependencies | `requirements.txt` |
| Secrets | Not required for the saved-results dashboard |

The hosted application uses the committed stage manifests and saved analytical results under `artifacts/application_runs/`. Keep these files byte-for-byte unchanged unless regenerating a consistent set of pipeline results, because the dashboard validates their checksums. No local source cache or trained model binaries are required to view the dashboard.

To reproduce the deployment, sign in at [Streamlit Community Cloud](https://share.streamlit.io/), select the repository, branch and entrypoint above, choose Python 3.12 in the advanced settings, and deploy. Supabase access is only needed when retrieving data to regenerate the analytical results.

## Limitations

- The 2023 evaluation is retrospective, not a prospective test on unseen future data.
- Synthetic anomaly labels are not confirmed historical equipment faults.
- PV predictions depend on delayed measured weather rather than issued day-ahead weather forecasts.
- Missing or unsuitable measurements reduce usable coverage and are not extrapolated.
- Energy and cost estimates are potential impacts, not verified savings or electricity bill reductions. Carbon estimates are not marginal avoided emissions.
- This is a historical analysis and decision-support dashboard, not a live building control system.

## Tools

Python · Pandas · NumPy · Polars · PyArrow · Scikit-learn · CatBoost · Plotly · Streamlit · Supabase · Pytest · GitHub Actions

## Data acknowledgement

Building data: [Honda R&D Europe dataset, Dryad](https://doi.org/10.5061/dryad.73n5tb363).

The original data and external factors remain subject to their respective source terms. This repository documents the analysis and its implementation.
