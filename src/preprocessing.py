import os
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Domínio público fixado a priori (sem inspecionar os dados privados)
PUBLIC_BINS = {
    "age": [0, 25, 35, 45, 55, 65, 120],
    "fnlwgt": [0, 100000, 200000, 300000, 500000, 2000000],
    "education-num": [0, 8, 10, 12, 14, 20],
    "capital-gain": [-1, 0, 5000, 15000, 100000],
    "capital-loss": [-1, 0, 1500, 2500, 10000],
    "hours-per-week": [0, 20, 35, 40, 50, 100],
}

CATEGORICAL_COLS = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def load_adult_dataset(data_dir: str = "data") -> pd.DataFrame:
    """Baixa o dataset Adult (se ainda não existir localmente) e retorna um DataFrame."""
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "adult.csv")

    if os.path.exists(csv_path):
        print(f"Carregando dataset local de {csv_path}...")
        return pd.read_csv(csv_path)

    print("Baixando dataset Adult via OpenML (isso ocorre apenas na 1ª vez)...")
    adult = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
    df = adult.frame
    df.to_csv(csv_path, index=False)
    print(f"Dataset salvo com sucesso em {csv_path}!")
    return df


def preprocess_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Trata valores ausentes, discretiza atributos contínuos com limites públicos
    e separa em treino e teste.
    """
    df = df.copy()

    # Trata valores faltantes ('?' ou NaN) como uma categoria explícita 'Unknown'
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).replace({"?": "Unknown", "nan": "Unknown"}).str.strip()

    # Discretiza variáveis numéricas usando APENAS os intervalos públicos definidos
    for col, bins in PUBLIC_BINS.items():
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        # Faz clipping preventivo para garantir que nenhum valor fique fora dos bins públicos
        df[col] = df[col].clip(lower=bins[0] + 1e-5, upper=bins[-1])
        df[col] = pd.cut(df[col], bins=bins, labels=False, include_lowest=True)

    # Converte tudo para representação categórica inteira (0, 1, 2, ...)
    feature_cols = list(PUBLIC_BINS.keys()) + CATEGORICAL_COLS
    X = pd.DataFrame()
    categories_per_feature = {}

    for col in feature_cols:
        if col in PUBLIC_BINS:
            X[col] = df[col].astype(int)
            # Número de faixas definidas publicamente
            categories_per_feature[col] = list(range(len(PUBLIC_BINS[col]) - 1))
        else:
            cat = pd.Categorical(df[col])
            X[col] = cat.codes
            categories_per_feature[col] = list(range(len(cat.categories)))

    # Rótulo binário: 1 se renda >50K, 0 caso contrário
    y = (df["class"].astype(str).str.strip() == ">50K").astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, feature_cols, categories_per_feature