import pickle
import streamlit as st

d1 = {'Comprehensive':0, 'Third Party insurance':1, 'Zero Dep':2, 'Not Available':3, 'Third Party':1}
d2= {'Manual':0, 'Automatic':1}
d3= {'Petrol': 0, 'Diesel': 1, 'CNG':2}
d4 = {'First Owner':1, 'Second Owner': 2, 'Third Owner':3,'Fifth Owner':5, 'fourth owner':4}
final_model= pickle.load(open('final_model.pkl', 'rb'))


st.title('Car price prediction')
insurance_validity= st.text_input('Insurance validity:')
fuel_type = st.text_input('Fuel type:')
kms_driven = st.text_input('kms driven:')
ownsership =st.text_input('ownsership:')
transmission= st.text_input('transmission type:')

if st.button('predict'):
	insurance_validity= d1[insurance_validity]
	transmission= d2[transmission]
	fuel_type= d3[fuel_type]
	ownsership = d4[ownsership]
	kms_driven = int(kms_driven)
	yp =int(final_model.predict(test)[0])
	st.write("Predicted price of the car is ", yp)
#try to use all cols
#scaling
#streamlit app-> user drop down, Radio Button,slider
#deployement on AWS or PaaS (Python Anywhere, Heroku, Render)