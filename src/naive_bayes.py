import numpy as np


class CategoricalNaiveBayes:
    """
    Classificador Naive Bayes Categórico (Baseline sem privacidade)
    implementado explicitamente com suavização de Laplace (alpha).
    """

    def __init__(self, categories_per_feature: dict, feature_cols: list, alpha: float = 1.0):
        self.categories_per_feature = categories_per_feature
        self.feature_cols = feature_cols
        self.alpha = alpha
        self.classes = [0, 1]
        self.class_log_prior_ = None
        self.feature_log_prob_ = {}

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples = len(y)
        n_classes = len(self.classes)

        # contagem exata das classes
        class_counts = np.array([np.sum(y == c) for c in self.classes], dtype=float)
        self.class_log_prior_ = np.log((class_counts + self.alpha) / (n_samples + n_classes * self.alpha))

        # contagens conjuntas exatas (atributo, valor, classe)
        for idx, col in enumerate(self.feature_cols):
            n_vals = len(self.categories_per_feature[col])
            counts = np.zeros((n_classes, n_vals), dtype=float)

            for c_idx, c in enumerate(self.classes):
                X_c = X[y == c, idx]
                for v in range(n_vals):
                    counts[c_idx, v] = np.sum(X_c == v)

            # Probabilidades condicionais logarítmicas com suavização
            denom = counts.sum(axis=1, keepdims=True) + n_vals * self.alpha
            self.feature_log_prob_[idx] = np.log((counts + self.alpha) / denom)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        log_probs = np.zeros((n_samples, len(self.classes)), dtype=float)

        for c_idx in range(len(self.classes)):
            log_probs[:, c_idx] = self.class_log_prior_[c_idx]
            for idx in range(len(self.feature_cols)):
                feature_vals = X[:, idx]
                log_probs[:, c_idx] += self.feature_log_prob_[idx][c_idx, feature_vals]

        return np.argmax(log_probs, axis=1)


class DPNaiveBayes(CategoricalNaiveBayes):
    """
    Classificador Naive Bayes Categórico com epsilon-Privacidade Diferencial
    usando o Mecanismo de Laplace no modelo centralizado.
    """

    def __init__(
        self,
        categories_per_feature: dict,
        feature_cols: list,
        epsilon: float = 1.0,
        alpha: float = 1.0,
        random_state: int = None,
    ):
        super().__init__(categories_per_feature, feature_cols, alpha)
        self.epsilon = epsilon
        self.rng = np.random.default_rng(random_state)

    def _add_laplace_noise(self, counts: np.ndarray, sensitivity: float, eps_budget: float) -> np.ndarray:
        """Adiciona ruído Lap(sensitivity / eps_budget) e aplica pós-processamento de não-negatividade."""
        scale = sensitivity / eps_budget
        noise = self.rng.laplace(loc=0.0, scale=scale, size=counts.shape)
        noisy_counts = counts + noise
        # pós-processamento: garante contagens não-negativas sem gastar orçamento extra
        return np.maximum(0.0, noisy_counts)

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_classes = len(self.classes)
        n_features = len(self.feature_cols)

        # composição Sequencial: divide o orçamento total entre a tabela de classes
        # e as d tabelas de atributos (total = 1 + d consultas)
        total_queries = 1 + n_features
        eps_per_query = self.epsilon / total_queries
        sensitivity = 1.0  # Delta f = 1 por tabela de contingência

        # 1. contagem privada das classes (composição paralela entre as classes)
        raw_class_counts = np.array([np.sum(y == c) for c in self.classes], dtype=float)
        noisy_class_counts = self._add_laplace_noise(raw_class_counts, sensitivity, eps_per_query)

        noisy_total = noisy_class_counts.sum()
        self.class_log_prior_ = np.log(
            (noisy_class_counts + self.alpha) / (noisy_total + n_classes * self.alpha)
        )

        # 2. contagens conjuntas privadas para cada atributo (composição paralela dentro da tabela)
        for idx, col in enumerate(self.feature_cols):
            n_vals = len(self.categories_per_feature[col])
            raw_counts = np.zeros((n_classes, n_vals), dtype=float)

            for c_idx, c in enumerate(self.classes):
                X_c = X[y == c, idx]
                for v in range(n_vals):
                    raw_counts[c_idx, v] = np.sum(X_c == v)

            noisy_counts = self._add_laplace_noise(raw_counts, sensitivity, eps_per_query)

            denom = noisy_counts.sum(axis=1, keepdims=True) + n_vals * self.alpha
            self.feature_log_prob_[idx] = np.log((noisy_counts + self.alpha) / denom)

        return self