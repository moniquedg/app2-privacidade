from src.preprocessing import load_adult_dataset, preprocess_data
from src.experiments import run_experiments


def main():
    print("=== APP2: Naive Bayes Diferencialmente Privado (Mecanismo de Laplace) ===")
    df = load_adult_dataset(data_dir="data")

    X_train, X_test, y_train, y_test, feature_cols, categories_per_feature = preprocess_data(
        df, test_size=0.2, random_state=42
    )
    print(f"Conjunto de treino: {X_train.shape[0]} registros | Teste: {X_test.shape[0]} registros")
    print(f"Total de atributos: {len(feature_cols)} (15 tabelas de contagem no total)")

    epsilons = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    run_experiments(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_cols=feature_cols,
        categories_per_feature=categories_per_feature,
        epsilons=epsilons,
        n_runs=30,
        results_dir="results",
    )


if __name__ == "__main__":
    main()