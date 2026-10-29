"""Data cleaning and feature engineering shared by train.py and app.py."""
import re

import numpy as np
import pandas as pd

DATA_PATH = 'Car Dataset Processed.csv'

# Listings were scraped in 2024; age is measured from the listing date, not today.
REFERENCE_YEAR = 2024

# Brands whose names span two words in car_name ("2019 Land Rover Range Rover ...").
TWO_WORD_BRANDS = {'Land': 'Land Rover'}

# The scraper dropped the "Crore" unit, so these brands show up as 1.05-4.00 "lakhs".
# Lowest genuine luxury price in the data is 6.5 lakhs (2012 Audi Q3), so < 5 is unambiguous.
LUXURY_BRANDS = {
    'Audi', 'BMW', 'Jaguar', 'Lamborghini', 'Land Rover', 'Lexus',
    'Mercedes-Benz', 'Mini', 'Porsche', 'Volvo',
}
CRORE_THRESHOLD = 5
# A few rows were entered in rupees (Ford Figo at 70000, Maruti Alto at 95000).
RUPEE_THRESHOLD = 1000

OWNERSHIP_MAP = {'First': 1, 'Second': 2, 'Third': 3, 'Fourth': 4, 'Fifth': 5}
INSURANCE_MAP = {'Third Party insurance': 'Third Party'}

TRIM_PATTERNS = {
    'is_performance': r'\b(?:AMG|M Sport|RS|GT|Turbo|V8|S line)\b',
    'is_4wd': r'\b(?:4MATIC|xDrive|Quattro|4WD|4x4|AWD)\b',
    'is_top_trim': r'\b(?:ZXI|VX|ZX|SX|Asta|Alpha|Zeta|Plus|Opt|Option|Titanium|Highline|Signature|Platinum|Prestige|Luxury)\b',
    'is_bs6': r'\bBS ?VI\b',
    'is_automatic_tag': r'\b(?:AT|AMT|CVT|DCT|DSG)\b',
}

CATEGORICAL_LOW = ['fuel_type', 'transmission', 'insurance_validity']
CATEGORICAL_HIGH = ['brand', 'model']
NUMERIC = [
    'manufacturing_year', 'car_age', 'kms_driven', 'kms_per_year', 'ownership',
    'seats', 'engine_cc', 'mileage_kmpl', *TRIM_PATTERNS,
]
# Raw columns a caller must supply for a prediction.
INPUT_COLUMNS = [
    'brand', 'model', 'variant', 'manufacturing_year', 'kms_driven', 'ownership',
    'fuel_type', 'transmission', 'insurance_validity', 'seats', 'engine_cc', 'mileage_kmpl',
]
TARGET = 'price'


def split_name(car_name):
    """'2019 Land Rover Range Rover Sport SE' -> ('Land Rover', 'Range', 'Range Rover Sport SE')."""
    words = car_name.split()[1:]
    brand = TWO_WORD_BRANDS.get(words[0], words[0])
    rest = words[2:] if brand in TWO_WORD_BRANDS.values() else words[1:]
    model = rest[0] if rest else ''
    return brand, model, ' '.join(rest)


def fix_price_units(price, brand):
    """Convert crore- and rupee-denominated prices to lakhs."""
    price = price.copy()
    crore = brand.isin(LUXURY_BRANDS) & (price < CRORE_THRESHOLD)
    rupees = price > RUPEE_THRESHOLD
    price[crore] *= 100
    price[rupees] /= 100_000
    return price


def _impute_by_model(df, col, low, high):
    """Null physically impossible values, then fill from the same model's median."""
    valid = df[col].where(df[col].between(low, high))
    by_model = valid.groupby([df['brand'], df['model']]).transform('median')
    return valid.fillna(by_model).fillna(valid.median())


def clean(raw):
    """Turn the raw scraped CSV into one row per unique listing with tidy columns."""
    # max_power(bhp) is a copy of engine(cc); torque(Nm) mixes Nm and rpm into one integer.
    # Dedupe after dropping: some repeats differ only in registration_year formatting.
    df = raw.drop(columns=['Unnamed: 0', 'max_power(bhp)', 'torque(Nm)', 'registration_year'],
                  errors='ignore').drop_duplicates()

    names = df['car_name'].apply(split_name)
    df['brand'] = names.str[0]
    df['model'] = names.str[1]
    df['variant'] = names.str[2]

    df['ownership'] = df.pop('ownsership').str.split().str[0].map(OWNERSHIP_MAP)
    df['insurance_validity'] = df['insurance_validity'].replace(INSURANCE_MAP)
    df[TARGET] = fix_price_units(df.pop('price(in lakhs)'), df['brand'])

    df = df.rename(columns={'engine(cc)': 'engine_cc', 'mileage(kmpl)': 'mileage_kmpl'})
    df['engine_cc'] = _impute_by_model(df, 'engine_cc', 600, 7000)
    df['mileage_kmpl'] = _impute_by_model(df, 'mileage_kmpl', 5, 40)
    df['kms_driven'] = df['kms_driven'].clip(upper=300_000)

    return df.reset_index(drop=True)


def add_features(df):
    """Derive model inputs from INPUT_COLUMNS. Runs inside the pipeline, so the app sends raw values."""
    df = df.copy()
    df['car_age'] = (REFERENCE_YEAR - df['manufacturing_year']).clip(lower=0)
    df['kms_per_year'] = df['kms_driven'] / df['car_age'].clip(lower=1)
    variant = df['variant'].fillna('')
    for flag, pattern in TRIM_PATTERNS.items():
        df[flag] = variant.str.contains(pattern, flags=re.IGNORECASE, regex=True).astype(int)
    return df[NUMERIC + CATEGORICAL_LOW + CATEGORICAL_HIGH]


def load_clean(path=DATA_PATH):
    return clean(pd.read_csv(path))


def catalog(df):
    """Brand -> model -> variant specs, used to populate and auto-fill the app's dropdowns."""
    out = {}
    for (brand, model), grp in df.groupby(['brand', 'model']):
        variants = {}
        for variant, v in grp.groupby('variant'):
            variants[variant] = {
                'fuel_type': v['fuel_type'].mode()[0],
                'transmission': v['transmission'].mode()[0],
                'seats': int(v['seats'].mode()[0]),
                'engine_cc': float(v['engine_cc'].median()),
                'mileage_kmpl': float(round(v['mileage_kmpl'].median(), 2)),
                'years': sorted(int(y) for y in v['manufacturing_year'].unique()),
            }
        out.setdefault(brand, {})[model] = variants
    return out


def ape(y_true, y_pred):
    return np.abs(y_pred - y_true) / y_true
