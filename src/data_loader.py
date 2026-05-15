import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset não encontrado em {path}. Baixe em: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    return pd.read_csv(path)