import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models import train_isolation_forest, train_lof, evaluate_model

def main():
    print("🚀 Iniciando pipeline de Detecção de Anomalias...\n")
    
    # Criar pastas
    Path("models").mkdir(exist_ok=True)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    
    # 1. Carregar dados
    df = load_data("data/creditcard.csv")
    print(f"✅ Dataset carregado: {df.shape[0]:,} transações")
    
    # 2. Pré-processamento
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    # 3. Treinamento dos modelos
    print("\n🔨 Treinando Isolation Forest...")
    iso_model = train_isolation_forest(X_train)
    
    print("🔨 Treinando Local Outlier Factor...")
    lof_model = train_lof(X_train)
    
    # 4. Avaliação
    print("\n📊 Avaliando modelos...")
    y_pred_iso = iso_model.predict(X_test)
    y_pred_iso = np.where(y_pred_iso == -1, 1, 0)
    
    evaluate_model(y_test, y_pred_iso, "Isolation Forest")
    
    # 5. Salvar modelos
    joblib.dump(iso_model, "models/isolation_forest.pkl")
    joblib.dump(scaler, "models/robust_scaler.pkl")
    
    print("\n🎉 Pipeline concluído com sucesso!")
    print("📁 Modelos salvos na pasta 'models/'")
    print("🌐 Execute 'streamlit run streamlit_app.py' para usar a interface web.")

if __name__ == "__main__":
    main()