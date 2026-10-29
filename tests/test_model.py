import json

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import features as F


@pytest.fixture(scope='module')
def model():
    return joblib.load('final_model.joblib')


def test_predicts_known_listing_within_reason(model):
    df = F.load_clean()
    sample = df.sample(50, random_state=0)
    pred = model.predict(sample[F.INPUT_COLUMNS])
    assert (pred > 0).all()
    # Trained on these rows, so in-sample error should be small.
    assert F.ape(sample[F.TARGET], pred).median() < 0.15


def test_older_car_is_cheaper(model):
    base = {'brand': 'Maruti', 'model': 'Swift', 'variant': 'Swift VXI', 'kms_driven': 40000, 'ownership': 1,
            'fuel_type': 'Petrol', 'transmission': 'Manual', 'insurance_validity': 'Comprehensive',
            'seats': 5, 'engine_cc': 1197.0, 'mileage_kmpl': 21.2}
    rows = pd.DataFrame([{**base, 'manufacturing_year': y} for y in (2013, 2021)])[F.INPUT_COLUMNS]
    old, new = model.predict(rows)
    assert old < new


def test_metadata_matches_feature_code():
    with open('model_metadata.json') as f:
        meta = json.load(f)
    assert meta['input_columns'] == F.INPUT_COLUMNS
    assert meta['interval_80pct']['low'] < 1 < meta['interval_80pct']['high']


def test_app_runs_and_predicts():
    at = AppTest.from_file('app.py', default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert at.metric[0].value.startswith('₹')
