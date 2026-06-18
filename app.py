import streamlit as st
import pickle
import numpy as np



with open("model/flower_model.pkl", "rb") as file:
    model = pickle.load(file)



st.title(" Flower Classification")


st.write("Enter flower measurements to predict the species")




sepal_length = st.number_input(
    "Sepal Length",
    min_value=0.0
)

sepal_width = st.number_input(
    "Sepal Width",
    min_value=0.0
)

petal_length = st.number_input(
    "Petal Length",
    min_value=0.0
)

petal_width = st.number_input(
    "Petal Width",
    min_value=0.0
)




if st.button("Predict"):

    input_data = np.array(
        [
            [
                sepal_length,
                sepal_width,
                petal_length,
                petal_width
            ]
        ]
    )


    prediction = model.predict(input_data)


    st.success(
        f"Predicted Flower: {prediction[0]}"
    )