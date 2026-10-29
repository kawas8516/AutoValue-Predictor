# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Activate virtual environment (Windows)
venv\Scripts\activate

pip install -r requirements-dev.txt   # runtime deps + pytest

python train.py          # retrain: writes final_model.joblib + model_metadata.json
streamlit run app.py     # run the app
python -m pytest -q      # tests (includes a Streamlit AppTest smoke test)
```

## Architecture

AutoAtlas is a Streamlit app that estimates used car prices (Indian market, in lakhs).

- **`features.py`**: single source of truth for cleaning (`clean`) and derived features (`add_features`). Used by both training and the app, so the two cannot drift apart.
- **`train.py`**: grouped holdout split by `car_name`, tunes RF / ExtraTrees / HGB with `GroupKFold`, picks the best by MAPE, scores the holdout once, then refits on all data and exports.
- **`final_model.joblib`**: the full sklearn pipeline (`add_features` → encoders → model, on a log1p target). The app passes it raw strings and numbers; there are no encoding maps in `app.py`.
- **`model_metadata.json`**: metrics, 80% interval multipliers, dropdown choices, and the brand → model → variant spec catalog the app uses to auto-fill inputs.
- **`models.ipynb`**: the original exploration, superseded. Its Phase 3 cell calls `train.main()`.
- **`final_model.pkl`**: legacy 5-feature KNN, no longer used.

## Data gotchas (handled in `features.clean`)

- Luxury-brand prices under 5 are in crore, not lakhs (×100). Prices over 1000 are in rupees (÷100000).
- 395 duplicate rows are dropped. Always split by `car_name` group; never use a random row split.
- `max_power(bhp)` is a copy of `engine(cc)`; `torque(Nm)` is corrupt. Both are dropped.
- The raw column is spelled `ownsership`; `clean` renames it to `ownership`.
- Brand is a two-word name for Land Rover (`TWO_WORD_BRANDS`).
- If you change `INPUT_COLUMNS` or `add_features`, retrain. The pickled pipeline references `features.add_features` by import path.
