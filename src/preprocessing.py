import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

def preprocess_data(df: pd.DataFrame):
    X = df.drop(['Class'], axis=1)
    y = df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = RobustScaler()
    cols_to_scale = ['Time', 'Amount']
    
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    
    # Remover Time para modelagem (opcional)
    X_train_final = X_train_scaled.drop(['Time'], axis=1)
    X_test_final = X_test_scaled.drop(['Time'], axis=1)
    
    return X_train_final, X_test_final, y_train, y_test, scaler