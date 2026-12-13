# Detecção de Fraudes em Cartões de Crédito

## Sobre o projeto

Este projeto utiliza técnicas de Machine Learning para identificar transações potencialmente fraudulentas em cartões de crédito.

O principal desafio é o desbalanceamento da base de dados: apenas 0,17% das transações são fraudulentas. Nesse cenário, a acurácia isoladamente não é suficiente para avaliar um modelo. Por isso, a análise prioriza as métricas Precision, Recall e F1-score da classe fraude.

O desenvolvimento contempla exploração dos dados, preparação, treinamento e comparação de algoritmos, otimização de hiperparâmetros e interpretação das previsões com SHAP.

## Base de dados

Dataset: [Credit Card Fraud Detection](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

A base contém 284.807 transações, distribuídas da seguinte forma:

- Transações legítimas: 284.315 (99,83%).
- Transações fraudulentas: 492 (0,17%).

As variáveis incluem:

- `Time`: tempo decorrido desde a primeira transação.
- `Amount`: valor da transação.
- `V1` a `V28`: variáveis transformadas por PCA para proteção de informações sensíveis.
- `Class`: variável-alvo, sendo 0 para transações legítimas e 1 para fraudulentas.

O dataset é carregado diretamente pelo endereço de origem, sem necessidade de armazenar o arquivo no repositório.

## Tecnologias utilizadas

- Python
- Pandas e NumPy
- Matplotlib e Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Google Colab

## Desenvolvimento

### 1. Exploração e preparação dos dados

Inicialmente, foi realizada a análise exploratória para compreender a distribuição das classes e identificar o desbalanceamento.

Na preparação dos dados foram aplicadas:

- Transformação logarítmica na variável `Amount`, utilizando `np.log1p`.
- Padronização das variáveis para a Regressão Logística.
- Separação entre treinamento e teste, utilizando `train_test_split` com estratificação (`stratify`).
- Divisão de 80% para treinamento e 20% para teste.

A estratificação preservou a proporção de fraudes nos dois conjuntos.

### 2. Treinamento e comparação dos modelos

Foram implementados três algoritmos:

- Regressão Logística.
- Random Forest com ponderação das classes (`class_weight='balanced'`).
- XGBoost com ajuste do parâmetro `scale_pos_weight`.

A comparação considerou principalmente as métricas da classe fraude.

| Modelo | Precisão | Recall | F1-score |
|---|---:|---:|---:|
| Regressão Logística | 0,83 | 0,65 | 0,73 |
| Random Forest | 0,96 | 0,74 | 0,84 |
| XGBoost | 0,55 | 0,88 | 0,68 |
| Random Forest otimizado | 0,83 | 0,81 | 0,82 |

Os resultados mostram diferentes comportamentos entre os algoritmos. O Random Forest original apresentou o maior F1-score, enquanto o XGBoost alcançou o maior recall entre os modelos iniciais.

#### Matriz de confusão

A matriz de confusão permite visualizar os acertos e erros do modelo na classificação das transações, incluindo fraudes identificadas, fraudes não detectadas e falsos positivos.

![Matriz de confusão](images/matriz_confusao.png)

### 3. Ajuste do limiar de decisão

Foi realizado um experimento com o XGBoost para avaliar o impacto da alteração do limiar de decisão.

| Métrica | Limiar 0,5 | Limiar 0,3 |
|---|---:|---:|
| Precisão | 0,5548 | 0,4074 |
| Recall | 0,8776 | 0,8980 |
| F1-score | 0,6798 | 0,5605 |
| Falsos positivos | 69 | 128 |
| Fraudes não identificadas | 12 | 10 |

A redução do limiar aumentou a identificação de fraudes, mas também elevou a quantidade de falsos positivos.

O experimento demonstrou a importância de equilibrar a detecção de fraudes e os alertas indevidos.


### 4. Avaliação do XGBoost

Foram utilizadas as curvas ROC e Precision-Recall para avaliar a capacidade de classificação do modelo.

Resultados obtidos:

- ROC AUC: 0,9810.
- Average Precision: 0,8492.

A curva Precision-Recall é especialmente relevante devido ao forte desbalanceamento da base de dados.

#### Curva ROC

A curva ROC permite avaliar a capacidade do modelo de distinguir transações legítimas de fraudulentas, considerando diferentes limiares de decisão.

![Curva ROC](images/curva_roc.png)

#### Curva Precision-Recall

A curva Precision-Recall demonstra a relação entre precisão e recall em diferentes limiares de classificação. É particularmente importante em problemas com classes desbalanceadas.

![Curva Precision-Recall](images/curva_precision_recall.png)

### 5. Otimização com GridSearchCV

Foi utilizado Pipeline associado ao GridSearchCV para otimizar o Random Forest.

A busca considerou:

- `n_estimators`: 100.
- `max_depth`: None ou 12.
- `min_samples_leaf`: 1 ou 2.

Foi utilizada validação cruzada estratificada com três divisões (`StratifiedKFold`), selecionando a configuração com maior recall.

Melhores parâmetros encontrados:

- `n_estimators`: 100.
- `max_depth`: 12.
- `min_samples_leaf`: 1.

Recall médio na validação cruzada: 0,7792.

No conjunto de teste, o modelo otimizado apresentou:

- Precisão: 0,83.
- Recall: 0,81.
- F1-score: 0,82.

### 6. Interpretabilidade com SHAP

A biblioteca SHAP foi utilizada para investigar a influência das variáveis nas previsões do Random Forest otimizado.

A análise considerou uma amostra de 1.000 transações e permitiu identificar as variáveis com maior influência média:

1. V12.
2. V14.
3. V4.
4. V10.
5. V3.

#### SHAP Bar Plot — Importância das variáveis

O gráfico apresenta a importância média absoluta de cada variável nas previsões do modelo, permitindo identificar quais tiveram maior influência.

![SHAP Bar Plot - Importância das variáveis](images/shap_importancia.png)

#### SHAP Beeswarm — Impacto das variáveis

O gráfico apresenta a distribuição e a direção das contribuições das variáveis nas previsões, permitindo observar como seus valores influenciam a classificação do modelo.

![SHAP Beeswarm - Impacto das variáveis](images/shap_beeswarm.png)

Como as variáveis V1 a V28 passaram por transformação PCA, não é possível associá-las diretamente às características financeiras originais das transações.

## Considerações e limitações

Os experimentos demonstraram que diferentes algoritmos apresentam diferentes equilíbrios entre precisão e recall.

O trabalho também evidenciou que a acurácia pode ser enganosa em problemas altamente desbalanceados.

Uma limitação metodológica desta versão é que o conjunto de teste foi utilizado durante a comparação dos modelos e os experimentos de limiar. Portanto, os resultados devem ser interpretados como exploratórios, e uma avaliação final independente exige uma etapa de validação para seleção do modelo e do limiar, preservando um conjunto de teste intocado.

Outras possibilidades de evolução incluem:

- Comparação entre técnicas de undersampling e oversampling.
- Engenharia de variáveis temporais.
- Ampliação da busca de hiperparâmetros.
- Avaliação de outros algoritmos de classificação.
- Otimização do limiar utilizando custos operacionais de falsos positivos e falsos negativos.

## Como executar

1. Acesse o notebook disponibilizado neste repositório.
2. Abra-o no Google Colab.
3. Execute as células em sequência.
4. O dataset será carregado automaticamente pelo endereço de origem.

## Autor

Projeto desenvolvido em Python, com foco em análise de dados, Machine Learning, detecção de fraudes e interpretabilidade de modelos.
