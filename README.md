# AutoAtlas — Used Car Price Estimator

Estimates the resale price of a used car in India from its make, model, variant, age, kilometres and ownership history. It returns a point estimate and an 80% price range.

## Results

Evaluated on a **held-out 20% of listings** that were never seen during training or tuning. The split is grouped by `car_name`, so repeated listings of the same car never appear on both sides.

| Model | MAPE | Median error | Within ±20% | MAE (lakhs) | R² |
|---|---|---|---|---|---|
| Original app (KNN, 5 features, raw data) | 140% | — | — | 10.6 | 0.09 |
| Ridge (log target), CV | 24.2% | 17.8% | 56% | 4.73 | 0.57 |
| RandomForest, CV | 17.8% | 11.6% | 71% | 3.71 | 0.61 |
| ExtraTrees, CV | 17.7% | 12.0% | 70% | 3.68 | 0.62 |
| HistGradientBoosting, CV | 18.6% | 12.3% | 71% | 4.03 | 0.62 |
| **Ensemble (RF + ET + HGB), CV** | **17.1%** | **11.7%** | **73%** | 3.65 | 0.62 |
| **Ensemble — holdout** | **15.4%** | **9.6%** | **74%** | 4.15 | 0.68 |

A typical prediction is within about 10% of the listed price.

R² looks modest because a handful of ₹1–4 crore cars dominate squared error. Percentage error is the fairer metric for prices.

Holdout error by segment:

| Price band | Listings | MAPE |
|---|---|---|
| < ₹5 L | 74 | 19.6% |
| ₹5–10 L | 80 | 10.1% |
| ₹10–25 L | 33 | 9.8% |
| ₹25–60 L | 22 | 21.6% |
| ₹60 L+ | 10 | 31.0% |

The model is strongest in the mass market (₹5–25 L) and weakest on luxury cars, which have few examples in the data.

The most important inputs, by permutation importance, are manufacturing year, brand, model, transmission and engine size.

## Data issues found and fixed

The raw scrape (`Car Dataset Processed.csv`, 1,499 rows) had several problems that silently corrupted the earlier model:

1. **Crore vs lakh unit bug.** 19 luxury listings were stored in crore but labelled lakhs. For example, a 2023 Porsche Cayenne was listed at "1.47 lakhs" and a Lamborghini Urus at "3.60 lakhs". This also made Porsche and Lamborghini rank *below* Maruti in the brand price ranking.
2. **Rupee entries.** A Ford Figo at "70,000 lakhs" and a Maruti Alto at "95,000 lakhs" were really prices in rupees.
3. **395 duplicate rows (26%)**, some differing only in how `registration_year` was formatted. With a random split, these leak test cars into training and inflate scores. The old pipeline showed R² 0.83, but much of that came from cars it had already seen.
4. **Target leakage.** Brand was encoded by median price computed over the full dataset, test rows included. It is now target-encoded inside the pipeline, fit on training folds only.
5. **Redundant or corrupt columns.** `max_power(bhp)` is an exact copy of `engine(cc)`. `torque(Nm)` mixes Nm and rpm into one number. Both were dropped.
6. **Impossible specs.** Mileage values that are really engine sizes, and engine sizes under 600 cc. These are re-imputed from the same model's median, not the global median.

After cleaning, 1,104 unique listings remain, covering 28 brands, 159 models and 678 variants.

## Approach

- **Features:** car age, kms per year, ownership, fuel, transmission, insurance, seats, engine, mileage, brand and model (target-encoded), and trim flags parsed from the variant name (AMG/M Sport, 4WD/xDrive, top trim, BS6, automatic tag).
- **Target:** log(price). Depreciation is multiplicative, and the log target cuts error on cheap cars sharply.
- **Validation:** `GroupKFold(5)` by `car_name` for tuning and model selection (`RandomizedSearchCV`, optimising MAPE). The holdout is scored once, at the end.
- **Price range:** the 10th and 90th percentiles of out-of-fold residuals give an empirical 80% interval.
- **One pipeline:** `features.add_features`, then encoders, then the model, saved as a single `final_model.joblib`. The app feeds it raw values, so training and serving cannot drift apart.

## Usage

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt

python train.py                  # optional: retrain and re-export the model
streamlit run app.py
python -m pytest -q
```

In the app, pick brand, model and variant. Engine, mileage, seats, fuel and transmission auto-fill from that variant. Then set year, kms, ownership and insurance. The app shows the estimate, an 80% range, and comparable listings from the dataset.

## Project structure

```
features.py           cleaning + feature engineering (shared by training and app)
train.py              tuning, evaluation, export
app.py                Streamlit UI
final_model.joblib    trained pipeline
model_metadata.json   metrics, interval, dropdown catalog
models.ipynb          original exploration notebook
tests/                feature, model and app smoke tests
```

## Limitations and next steps

- **Small data.** 1,104 listings is thin, especially for luxury cars (10 holdout cars above ₹60 L). More listings would be the single biggest improvement.
- **Single source and snapshot.** Prices reflect one site at one point in time (around 2024). There is no adjustment for city or market drift.
- Cars outside the catalog can't be selected in the app. A free-text fallback that matches the nearest model would help.
- Possible next steps: CatBoost or LightGBM, a separate model for the luxury segment, SHAP explanations per prediction, and deployment to Streamlit Community Cloud.

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).
