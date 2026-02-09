# NFL Interception Modelling

A machine learning model to predict interception probability on NFL pass plays.

## Overview

Uses NFL play-by-play data to train models that predict the likelihood of an interception based on game situation factors.

## Features

- 📊 **Play-by-play Analysis** — Analyzes 2021-2022 NFL passing plays
- 🧠 **Multiple Models** — Compares Logistic Regression, Random Forest, and XGBoost
- 📈 **Situation Features** — Down, distance, field position, game context
- 🎯 **Brier Score Evaluation** — Measures probability calibration

## Models Compared

| Model | Description |
|-------|-------------|
| Logistic Regression | Baseline interpretable model |
| Random Forest | Ensemble decision trees |
| XGBoost | Gradient boosted trees |

## Data Source

Uses [nfl_data_py](https://github.com/cooperdff/nfl_data_py) to pull official NFL play-by-play data.

## Run Locally

```bash
# Clone the repo
git clone https://github.com/meharpalbasi/interception_modelling.git
cd interception_modelling

# Install dependencies
pip install nfl_data_py pandas matplotlib seaborn scikit-learn xgboost

# Run the analysis
python "Interception modelling.py"
```

## Key Findings

- Interception rates vary significantly by down (4th down = highest risk)
- Air yards and defender positioning are strong predictors
- XGBoost achieves best calibrated probabilities

## License

MIT
