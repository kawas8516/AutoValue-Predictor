"""Train, evaluate and export the AutoAtlas price model.

Usage: python train.py
Writes final_model.joblib and model_metadata.json.
"""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

import features as F

SEED = 42
MODEL_PATH = 'final_model.joblib'
METADATA_PATH = 'model_metadata.json'
PRICE_BANDS = [0, 5, 10, 25, 60, np.inf]


def build_pipeline(regressor):
    """Raw INPUT_COLUMNS -> derived features -> encoders -> regressor, trained on log(price)."""
    encode = ColumnTransformer([
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), F.CATEGORICAL_LOW),
        ('target', TargetEncoder(random_state=SEED), F.CATEGORICAL_HIGH),
        ('scale', StandardScaler(), F.NUMERIC),
    ])
    pipe = Pipeline([
        ('features', FunctionTransformer(F.add_features)),
        ('encode', encode),
        ('model', regressor),
    ])
    return TransformedTargetRegressor(pipe, func=np.log1p, inverse_func=np.expm1)


def metrics(y, pred):
    err = F.ape(y, pred)
    return {
        'r2': round(float(r2_score(y, pred)), 3),
        'mae_lakhs': round(float(mean_absolute_error(y, pred)), 2),
        'mape_pct': round(float(err.mean()) * 100, 1),
        'median_ape_pct': round(float(np.median(err)) * 100, 1),
        'within_20pct': round(float(np.mean(err < 0.2)) * 100, 1),
    }


def tune(name, regressor, space, X, y, groups, cv):
    search = RandomizedSearchCV(
        build_pipeline(regressor),
        {f'regressor__model__{k}': v for k, v in space.items()},
        n_iter=15, cv=cv, scoring='neg_mean_absolute_percentage_error',
        random_state=SEED, n_jobs=-1,
    )
    search.fit(X, y, groups=groups)
    best = {k.split('__')[-1]: v for k, v in search.best_params_.items()}
    print(f'  tuned {name}: {best}')
    return search.best_estimator_.regressor.named_steps['model']


def error_report(y, pred, brands):
    frame = pd.DataFrame({'y': y.values, 'ape': F.ape(y, pred).values, 'brand': brands.values})
    frame['band'] = pd.cut(frame['y'], PRICE_BANDS, labels=['<5L', '5-10L', '10-25L', '25-60L', '60L+'])
    print('\nHoldout error by price band:')
    print(frame.groupby('band', observed=True)['ape'].agg(n='size', mape=lambda s: round(s.mean() * 100, 1)))
    worst = frame.groupby('brand')['ape'].agg(n='size', mape='mean').query('n >= 3')
    print('\nWorst brands on holdout (n >= 3):')
    print((worst.sort_values('mape', ascending=False).head(5) * [1, 100]).round(1))


def main():
    df = F.load_clean()
    X, y, groups = df[F.INPUT_COLUMNS], df[F.TARGET], df['car_name']
    print(f'{len(df)} unique listings, price {y.min():.2f}-{y.max():.0f} lakhs')

    # Listings of the same car_name stay on one side of every split.
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    X_tr, X_te, y_tr, y_te, g_tr = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx], groups.iloc[train_idx]
    cv = GroupKFold(n_splits=5)

    print('\nTuning...')
    rf = tune('RandomForest', RandomForestRegressor(random_state=SEED, n_jobs=-1), {
        'n_estimators': [300, 500, 800], 'max_features': [0.3, 0.5, 0.7, 1.0],
        'min_samples_leaf': [1, 2, 3], 'max_depth': [None, 12, 20],
    }, X_tr, y_tr, g_tr, cv)
    et = tune('ExtraTrees', ExtraTreesRegressor(random_state=SEED, n_jobs=-1), {
        'n_estimators': [300, 500, 800], 'max_features': [0.3, 0.5, 0.7, 1.0],
        'min_samples_leaf': [1, 2, 3], 'max_depth': [None, 12, 20],
    }, X_tr, y_tr, g_tr, cv)
    hgb = tune('HistGradientBoosting', HistGradientBoostingRegressor(random_state=SEED), {
        'learning_rate': [0.03, 0.05, 0.1], 'max_iter': [200, 400, 800],
        'max_leaf_nodes': [8, 15, 31], 'min_samples_leaf': [5, 10, 20], 'l2_regularization': [0, 0.1, 1.0],
    }, X_tr, y_tr, g_tr, cv)

    candidates = {
        'Ridge': RidgeCV(alphas=np.logspace(-2, 3, 20)),
        'RandomForest': rf,
        'ExtraTrees': et,
        'HistGradientBoosting': hgb,
        'Ensemble(RF+ET+HGB)': VotingRegressor([('rf', rf), ('et', et), ('hgb', hgb)]),
    }

    print('\nGrouped 5-fold CV on training split:')
    cv_results, oof = {}, {}
    for name, reg in candidates.items():
        oof[name] = cross_val_predict(build_pipeline(reg), X_tr, y_tr, cv=cv, groups=g_tr, n_jobs=-1)
        cv_results[name] = metrics(y_tr, oof[name])
        print(f'  {name:22} {cv_results[name]}')

    best_name = min(cv_results, key=lambda n: cv_results[n]['mape_pct'])
    print(f'\nSelected: {best_name}')

    # Holdout is scored exactly once, after model selection.
    model = build_pipeline(candidates[best_name]).fit(X_tr, y_tr)
    pred_te = model.predict(X_te)
    holdout = metrics(y_te, pred_te)
    print(f'Holdout: {holdout}')
    error_report(y_te, pred_te, X_te['brand'])

    imp = permutation_importance(model, X_te, y_te, scoring='neg_mean_absolute_percentage_error',
                                 n_repeats=10, random_state=SEED, n_jobs=-1)
    importance = dict(sorted(zip(F.INPUT_COLUMNS, imp.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]))
    print(f'\nPermutation importance (MAPE increase): {importance}')

    # Prediction interval from out-of-fold log residuals of the chosen model.
    log_resid = np.log(y_tr.values) - np.log(oof[best_name])
    interval = {'low': float(np.exp(np.quantile(log_resid, 0.1))), 'high': float(np.exp(np.quantile(log_resid, 0.9)))}

    final = build_pipeline(candidates[best_name]).fit(X, y)
    joblib.dump(final, MODEL_PATH)

    metadata = {
        'model': best_name,
        'trained_on': date.today().isoformat(),
        'sklearn_version': sklearn.__version__,
        'reference_year': F.REFERENCE_YEAR,
        'input_columns': F.INPUT_COLUMNS,
        'rows': len(df),
        'train_size': len(X_tr),
        'test_size': len(X_te),
        'cv_metrics': cv_results,
        'holdout_metrics': holdout,
        'permutation_importance': importance,
        'interval_80pct': interval,
        'choices': {
            'fuel_type': sorted(df['fuel_type'].unique().tolist()),
            'transmission': sorted(df['transmission'].unique().tolist()),
            'insurance_validity': sorted(df['insurance_validity'].unique().tolist()),
            'ownership': sorted(int(o) for o in df['ownership'].unique()),
        },
        'ranges': {
            'manufacturing_year': [int(df['manufacturing_year'].min()), int(df['manufacturing_year'].max())],
            'kms_driven': [0, int(df['kms_driven'].max())],
        },
        'catalog': F.catalog(df),
    }
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f'\nSaved {MODEL_PATH} and {METADATA_PATH}')


if __name__ == '__main__':
    main()
