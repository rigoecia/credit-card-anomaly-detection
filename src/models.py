from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report, roc_auc_score

def train_isolation_forest(X_train, contamination=0.00172):
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        max_samples='auto',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train)
    return model

def train_lof(X_train, contamination=0.00172):
    model = LocalOutlierFactor(
        n_neighbors=20,
        contamination=contamination,
        novelty=True
    )
    model.fit(X_train)
    return model

def evaluate_model(y_true, y_pred, model_name="Model"):
    print(f"\n=== {model_name} ===")
    print(classification_report(y_true, y_pred, digits=4))
    print(f"AUROC (aproximado): {roc_auc_score(y_true, y_pred):.4f}")