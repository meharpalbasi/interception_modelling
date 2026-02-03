# NFL Interception Prediction Model

Predicts NFL interceptions using play-by-play data and compares three ML approaches: Logistic Regression, Random Forest, and XGBoost.

## What It Does

1. Loads NFL play-by-play data (2021–2022 seasons) via [nfl_data_py](https://github.com/nflverse/nfl_data_py)
2. Engineers features from pass plays (down, yards to go, defenders in box, pass rushers, air yards, obvious pass situations)
3. Trains and evaluates three models using Brier score
4. Generates **Interception Over Expectation** rankings — which QBs throw more/fewer INTs than the model predicts

## Results

| Model | Brier Score |
|-------|-------------|
| Logistic Regression | Baseline |
| Random Forest | Improved |
| **XGBoost** | **Best** |

XGBoost is used for the final over-expectation analysis. QBs with negative interception OE are "luckier" (fewer INTs than expected); positive means they're throwing into more danger than the model predicts.

## Features Used

- `down` (one-hot encoded)
- `ydstogo` — yards to first down
- `yardline_100` — field position
- `game_seconds_remaining`
- `defenders_in_box`
- `number_of_pass_rushers`
- `xpass` — expected pass probability
- `obvious_pass` — engineered: 3rd down with 6+ yards to go
- `qb_hit`
- `no_huddle`
- `air_yards`

## Usage

```bash
pip install -r requirements.txt
python interception_modelling.py
```

## Data Source

Play-by-play data from [nflverse](https://github.com/nflverse/nflverse-data) via the `nfl_data_py` package.
