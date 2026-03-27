import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression

# Dataset
hours = np.array([1,2,3,4,5,6,7,8]).reshape(-1,1)
marks = np.array([20,30,35,50,55,65,70,80])

# Train model
model = LinearRegression()
model.fit(hours, marks)

# Title
st.title("📊 Student Marks Predictor")

st.write("Enter study hours to predict marks")

# Input slider
study_hours = st.slider("Study Hours", 0.0, 10.0, 5.0)

# Prediction
prediction = model.predict([[study_hours]])

# Output
st.success(f"Predicted Marks: {prediction[0]:.2f}")