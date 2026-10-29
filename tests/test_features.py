import pandas as pd
import pytest

import features as F


@pytest.fixture(scope='module')
def df():
    return F.load_clean()


def test_split_name_handles_two_word_brand():
    assert F.split_name('2019 Land Rover Range Rover Sport SE') == ('Land Rover', 'Range', 'Range Rover Sport SE')
    assert F.split_name('2018 BMW X1 sDrive 20d xLine') == ('BMW', 'X1', 'X1 sDrive 20d xLine')


def test_fix_price_units():
    price = pd.Series([1.47, 1.47, 70000.0, 8.5])
    brand = pd.Series(['Porsche', 'Maruti', 'Ford', 'BMW'])
    assert F.fix_price_units(price, brand).tolist() == [147.0, 1.47, 0.7, 8.5]


def test_clean_removes_duplicates_and_unit_errors(df):
    assert not df.duplicated().any()
    assert not (df['brand'].isin(F.LUXURY_BRANDS) & (df[F.TARGET] < F.CRORE_THRESHOLD)).any()
    assert df[F.TARGET].max() > 100
    assert df[F.TARGET].max() < F.RUPEE_THRESHOLD
    assert df[F.INPUT_COLUMNS].notna().all().all()


def test_clean_value_domains(df):
    assert df['engine_cc'].between(600, 7000).all()
    assert df['mileage_kmpl'].between(5, 40).all()
    assert set(df['ownership']) <= set(F.OWNERSHIP_MAP.values())
    assert 'Third Party insurance' not in set(df['insurance_validity'])


def test_add_features_outputs_expected_columns(df):
    out = F.add_features(df[F.INPUT_COLUMNS].head(20))
    assert list(out.columns) == F.NUMERIC + F.CATEGORICAL_LOW + F.CATEGORICAL_HIGH
    assert (out['car_age'] >= 0).all()


def test_trim_flags():
    row = pd.DataFrame([{**{c: 0 for c in F.INPUT_COLUMNS}, 'variant': 'G 63 AMG 4MATIC',
                         'manufacturing_year': 2023, 'kms_driven': 3000}])
    out = F.add_features(row).iloc[0]
    assert out['is_performance'] == 1 and out['is_4wd'] == 1 and out['is_bs6'] == 0
