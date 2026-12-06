# Trabalho Final — Privacidade de Dados (2026.2)

**Aplicação:** APP2 — Classificação com Naive Bayes Diferencialmente Privado (Mecanismo de Laplace)  
**Dataset:** Adult / Census Income (UCI Machine Learning Repository / OpenML)  
**Disciplina:** Privacidade de Dados — Prof. Javam Machado  

---

## 1. Visão Geral do Projeto

Este projeto implementa e avalia experimentalmente uma versão diferencialmente privada do classificador **Naive Bayes Categórico** aplicada ao problema de predição de faixa salarial (`<=50K` vs. `>50K`) sobre o conjunto de dados censitários *Adult* ($\approx 48.842$ registros).

Para garantir transparência e rigor metodológico, tanto o modelo **Baseline** (sem privacidade) quanto o **DP-Naive Bayes** (com Mecanismo de Laplace) foram implementados explicitamente utilizando apenas operações numéricas em `NumPy`, sem o uso de bibliotecas externas de privacidade diferencial.

---

## 2. Modelagem Formal de Privacidade Diferencial

* **Modelo de Privacidade:** Centralizado ($\epsilon$-Privacidade Diferencial).
* **Unidade de Privacidade:** Um registro individual (um cidadão no censo). Dois bancos de dados $D$ e $D'$ são considerados vizinhos ($d(D, D') = 1$) se diferem pela adição ou remoção de exatamente um indivíduo.
* **Limites Públicos (Prevenção de Vazamento):** Para evitar qualquer vazamento implícito de informação privada, nenhum parâmetro de pré-processamento (como mínimo, máximo ou quantis) foi extraído do dataset. As 6 variáveis contínuas (`age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`) foram discretizadas em faixas fixas definidas *a priori* com base em conhecimento de domínio público, aplicando *clipping* preventivo aos limites estabelecidos.
* **Sensibilidade Global ($L_1$):** O treinamento do Naive Bayes Categórico depende exclusivamente de:
  1. Uma tabela de contagem marginal das classes $N_y$ ($2$ células);
  2. $d = 14$ tabelas de contingência conjuntas $N_{j, v, y}$ (atributo $\times$ valor $\times$ classe).
  
  A inclusão ou exclusão de um indivíduo altera a contagem de **no máximo uma célula** por tabela em $1$ unidade. Portanto, a sensibilidade $L_1$ de cada consulta de tabela é exatamente $\Delta f = 1$.
* **Composição do Orçamento ($\epsilon$):**
  * **Composição Paralela:** Dentro de uma mesma tabela de contingência, as células representam partições disjuntas dos dados. Assim, o ruído $\text{Lap}(\Delta f / \epsilon_{\text{tabela}})$ é adicionado independentemente a cada célula sem necessidade de subdividir o orçamento intra-tabela.
  * **Composição Sequencial:** Como o algoritmo realiza $1 + d = 15$ consultas de contagem sobre o mesmo conjunto de treino (1 tabela de classes + 14 tabelas de atributos), o orçamento total $\epsilon$ é dividido igualmente entre elas:
    $$\epsilon_{\text{tabela}} = \frac{\epsilon}{1 + d} = \frac{\epsilon}{15}$$
  * **Pós-processamento:** Contagens ruidosas negativas decorrentes do ruído aditivo de Laplace são truncadas em zero ($\max(0, \tilde{N})$) antes da aplicação da suavização de Laplace ($\alpha = 1.0$). Pela propriedade de invariância ao pós-processamento, essa etapa preserva integralmente a garantia de $\epsilon$-DP.

---

## 3. Estrutura do Repositório

```text
privacidade-dados-app2/
├── data/                   # Diretório local onde o adult.csv é salvo automaticamente
├── results/                # Saídas dos experimentos (tabela CSV e gráficos PNG)
│   ├── metrics_summary.csv
│   └── privacy_utility_tradeoff.png
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # Download automático e discretização com limites públicos
│   ├── naive_bayes.py      # Implementação explícita do Baseline e do DP-Naive Bayes
│   └── experiments.py      # Execução das 30 rodadas por epsilon e plotagem
├── main.py                 # Ponto de entrada principal do pipeline
├── requirements.txt        # Dependências do projeto
└── README.md               # Documentação técnica e resumo dos resultados