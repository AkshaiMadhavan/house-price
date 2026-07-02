import streamlit as st
import pickle
import numpy as np

# Load the model and polynomial transformer
with open("model (1).pkl", "rb") as file:
    model, poly = pickle.load(file)

st.set_page_config(page_title="Prediction App", page_icon="📊")

st.title("📊 Prediction App")
st.write("Enter the values below to get the prediction.")

# Input fields (Rename these according to your dataset)
feature1 = st.number_input("Feature 1", value=0.0)
feature2 = st.number_input("Feature 2", value=0.0)
feature3 = st.number_input("Feature 3", value=0.0)

if st.button("Predict"):
    input_data = np.array([[feature1, feature2, feature3]])

    # Apply polynomial transformation
    input_poly = poly.transform(input_data)

    # Prediction
    prediction = model.predict(input_poly)

    st.success(f"Prediction: {prediction[0]:,.2f}")
