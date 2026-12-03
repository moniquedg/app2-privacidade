from src.preprocessing import load_adult_dataset, preprocess_data

if __name__ == "__main__":
    df = load_adult_dataset()
    X_train, X_test, y_train, y_test, cols, cats = preprocess_data(df)
    print(f"Treino: {X_train.shape} | Teste: {X_test.shape}")