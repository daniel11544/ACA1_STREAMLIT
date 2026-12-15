import streamlit as st

st.title("Hola desde Google Colab 🚀")
nombre = st.text_input("¿Cómo te llamas?")
if nombre:
    st.write(f"¡Bienvenido, {nombre}!")
