import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Detecção de Fraudes", layout="wide")
st.title("🔍 Detecção de Anomalias em Transações de Cartão")

st.sidebar.header("Carregar Modelo")
model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/robust_scaler.pkl")

uploaded_file = st.file_uploader("Faça upload de uma transação (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### Dados carregados:", df.head())
    
    # Pré-processamento simples
    scaled = scaler.transform(df[['Time', 'Amount']])
    df_scaled = df.copy()
    df_scaled[['Time', 'Amount']] = scaled
    df_final = df_scaled.drop(['Time'], axis=1, errors='ignore')
    
    prediction = model.predict(df_final)
    result = ["❌ **Fraude Detectada**" if p == -1 else "✅ Transação Normal" for p in prediction]
    
    st.success(result[0])