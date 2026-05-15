# 🔍 Detecção de Anomalias em Transações de Cartão de Crédito

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.0+-orange.svg)](https://pandas.pydata.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-green.svg)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Projeto de Detecção de Fraudes** usando técnicas de **Anomaly Detection** (Isolation Forest, LOF e Autoencoder) em um dataset real de transações de cartão de crédito.

## 🎯 Objetivo
Identificar transações fraudulentas em um conjunto de dados altamente desbalanceado (apenas 0,172% de fraudes).

## 📊 Dataset
- **Fonte**: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284.807 transações | 492 fraudes

## 🛠️ Tecnologias
- **Pandas**, NumPy, Scikit-learn
- Matplotlib, Seaborn, Plotly
- PyTorch (Autoencoder)
- Streamlit (Interface Web)

## 🚀 Como Executar

```bash
git clone https://github.com/SEU_USUARIO/credit-card-anomaly-detection.git
cd credit-card-anomaly-detection

pip install -r requirements.txt