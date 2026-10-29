import json

import joblib
import pandas as pd
import streamlit as st

import features as F

OWNERSHIP_LABELS = {1: 'First', 2: 'Second', 3: 'Third', 4: 'Fourth', 5: 'Fifth'}


@st.cache_resource
def load_model():
    return joblib.load('final_model.joblib')


@st.cache_data
def load_metadata():
    with open('model_metadata.json') as f:
        return json.load(f)


@st.cache_data
def load_listings():
    return F.load_clean()


def format_price(lakhs):
    if lakhs >= 100:
        return f'₹{lakhs / 100:.2f} Cr'
    return f'₹{lakhs:.2f} L'


st.set_page_config(page_title='AutoAtlas', page_icon='🚗', layout='centered')
model = load_model()
meta = load_metadata()
listings = load_listings()
catalog, choices, ranges = meta['catalog'], meta['choices'], meta['ranges']

st.title('AutoAtlas — used car price estimate')
st.caption(
    f"{meta['model']} trained on {meta['rows']} unique Indian listings. "
    f"Typical error on unseen cars: {meta['holdout_metrics']['median_ape_pct']}%."
)

col1, col2, col3 = st.columns(3)
brand = col1.selectbox('Brand', sorted(catalog))
car_model = col2.selectbox('Model', sorted(catalog[brand]))
variants = catalog[brand][car_model]
variant = col3.selectbox('Variant', sorted(variants))
spec = variants[variant]

col1, col2 = st.columns(2)
year_min, year_max = ranges['manufacturing_year']
year = col1.number_input('Manufacturing year', year_min, year_max, value=max(spec['years']))
kms_min, kms_max = ranges['kms_driven']
kms = col2.number_input('Kilometres driven', kms_min, kms_max, value=50_000, step=1_000)

col1, col2, col3 = st.columns(3)
fuel = col1.selectbox('Fuel', choices['fuel_type'], index=choices['fuel_type'].index(spec['fuel_type']))
transmission = col2.radio('Transmission', choices['transmission'],
                          index=choices['transmission'].index(spec['transmission']), horizontal=True)
ownership = col3.selectbox('Owner', choices['ownership'], format_func=OWNERSHIP_LABELS.get)
insurance = st.selectbox('Insurance', choices['insurance_validity'])

with st.expander('Specs (auto-filled from variant)'):
    col1, col2, col3 = st.columns(3)
    engine = col1.number_input('Engine (cc)', 600, 7000, value=int(spec['engine_cc']))
    mileage = col2.number_input('Mileage (kmpl)', 5.0, 40.0, value=float(spec['mileage_kmpl']))
    seats = col3.number_input('Seats', 2, 9, value=spec['seats'])

if st.button('Estimate price', type='primary'):
    row = pd.DataFrame([{
        'brand': brand, 'model': car_model, 'variant': variant,
        'manufacturing_year': year, 'kms_driven': kms, 'ownership': ownership,
        'fuel_type': fuel, 'transmission': transmission, 'insurance_validity': insurance,
        'seats': seats, 'engine_cc': engine, 'mileage_kmpl': mileage,
    }])[F.INPUT_COLUMNS]
    price = float(model.predict(row)[0])
    low, high = price * meta['interval_80pct']['low'], price * meta['interval_80pct']['high']

    st.metric('Estimated price', format_price(price))
    st.write(f'80% of similar cars sell between **{format_price(low)}** and **{format_price(high)}**.')

    similar = listings[(listings['brand'] == brand) & (listings['model'] == car_model)]
    if not similar.empty:
        st.subheader(f'{len(similar)} {brand} {car_model} listings in the dataset')
        st.dataframe(
            similar[['variant', 'manufacturing_year', 'kms_driven', 'fuel_type', 'transmission', 'price']]
            .sort_values('manufacturing_year', ascending=False),
            hide_index=True,
            column_config={'price': st.column_config.NumberColumn('price (lakhs)', format='%.2f')},
        )
