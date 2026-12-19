# 💳 Detecção de Fraude em Transações de Cartão de Crédito

> Projeto desenvolvido para o Desafio **"Detecção de Anomalias em Transações em Python"** do Bootcamp **Accenture - Python para Análise e Automação de Dados** da [DIO](https://dio.me).

## 🎯 1. O Problema e o Desbalanceamento

O objetivo é treinar e comparar modelos de Machine Learning para identificar transações fraudulentas em uma base real de cartão de crédito (`284.807` transações), lida diretamente do link oficial sem armazenar o CSV no repositório:

- **Fonte de dados:** `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
- **Colunas:** `Time` (tempo decorrido), `Amount` (valor da transação), `V1` a `V28` (componentes anonimizados por PCA) e `Class` (`0` = normal, `1` = fraude).
- **Desbalanceamento extremo:** `284.315` transações normais (**99,8273%**) contra apenas `492` fraudes (**0,1727%**).

### Por que a acurácia engana aqui?
Um modelo trivial que respondesse `"não é fraude"` (`0`) para todas as transações acertaria **99,83%** dos casos e ainda assim deixaria passar **100% das fraudes**. Por isso, a avaliação sai da acurácia e foca nas métricas da **classe de fraude (`1`)**:

- **Recall (Sensibilidade):** entre todas as fraudes reais, quantas o modelo conseguiu capturar (métrica prioritária).
- **Precisão:** entre as transações marcadas como fraude, quantas eram realmente fraude (controla o volume de falsos alarmes).
- **F1-Score:** equilíbrio harmônico entre Precisão e Recall.
- **PR-AUC (Área sob a curva Precisão-Recall):** mais informativa que a curva ROC em bases altamente desbalanceadas.

---

## 🛠️ 2. Preparação dos Dados

1. **Verificação de integridade:** confirmada a ausência de valores nulos (`0` nulos).
2. **Transformação logarítmica:** criação de `Amount_log = np.log1p(Amount)` para reduzir a assimetria de valores extremos de compra, substituindo `Amount`.
3. **Divisão estratificada (`train_test_split` com `stratify=y`):** `80%` treino (`227.845` linhas, `394` fraudes) e `20%` teste (`56.962` linhas, `98` fraudes), preservando exatamente a proporção de `0,17%` nos dois conjuntos.
4. **Padronização (`StandardScaler`):** ajustada apenas no treino (`fit_transform`) e aplicada ao teste (`transform`) para evitar vazamento de dados (*data leakage*).

---

## 📊 3. Comparação dos Modelos (Classe `1` — Fraude)

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1 (Fraude) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (Baseline) | 0,6531 | **0,8312** | 0,7314 | 0,9595 | 0,7386 |
| Random Forest (`class_weight='balanced'`) | 0,8265 | 0,7168 | 0,7678 | **0,9790** | 0,8236 |
| **XGBoost (`scale_pos_weight`)** | **0,8367** | 0,7387 | **0,7847** | 0,9771 | **0,8553** |

- A **Regressão Logística** sem balanceamento deixou passar quase **35%** das fraudes (`Recall = 65,31%`).
- Com peso para a classe rara, o **Random Forest** saltou para `82,65%` de Recall e o **XGBoost** obteve o melhor equilíbrio geral (**83,67% de Recall**, **78,47% de F1** e **0,8553 de PR-AUC**).

---

## ⚙️ 4. Pipeline, GridSearchCV e Ajuste de Limiar

Unimos `StandardScaler` e `XGBClassifier` em um **`Pipeline`** e executamos **`GridSearchCV`** (3 folds, `scoring='recall'`), obtendo:
- **Melhores hiperparâmetros:** `learning_rate=0.05`, `max_depth=3`, `n_estimators=150` (`Recall CV = 0,8782`).

### Comparação de Limiares de Decisão no Conjunto de Teste (`98` fraudes reais)

| Limiar | Recall | Precisão | F1 | Fraudes Detectadas (VP) | Falsos Alarmes (FP) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0,5** | 0,8980 | 0,1317 | 0,2298 | **88 de 98** | **580** |
| **0,3** | **0,9184** | 0,0578 | 0,1088 | **90 de 98** | 1.467 |

**Decisão de limiar:** baixar de `0,5` para `0,3` captura **2 fraudes adicionais** (`90` contra `88`), mas aumenta os falsos alarmes em mais de 2,5× (`1.467` contra `580`).
- Em cenários onde o custo de deixar passar uma fraude é muito superior ao custo de uma verificação automática (SMS/push), o **limiar `0,3`** maximiza a proteção (**91,84% de Recall**).
- Para operações com equipe limitada de revisão manual, o **limiar `0,5`** mantém quase **90% de Recall** com menos da metade dos falsos alarmes.

---

## 🔍 5. Explicabilidade (Importância das Variáveis e SHAP)

Tanto a importância nativa do XGBoost quanto o gráfico **SHAP Beeswarm** convergiram nos principais sinais de fraude:
- **`V14`, `V4` e `V10`** foram as 3 variáveis mais decisivas no modelo (seguidas por `V12`, `V26`, `V8` e `V11`).
- **Direção do impacto no SHAP:**
  - Valores **baixos** (em azul) de **`V14`** e **`V10`** aumentam fortemente a probabilidade de fraude.
  - Valores **altos** (em rosa/vermelho) de **`V4`** empurram a previsão fortemente para fraude.
  - **`Amount_log`** figurou entre as 10 variáveis mais influentes no SHAP, confirmando o ganho da transformação logarítmica.

---

## 🚀 6. O que Evoluí em Relação ao Fluxo Base

- Consolidada tabela comparativa com **5 métricas** (`Recall`, `Precisão`, `F1`, `ROC-AUC` e `PR-AUC`) e curvas ROC + Precisão-Recall lado a lado para os 3 modelos.
- Aplicado `Pipeline` + `GridSearchCV` diretamente no **XGBoost balanceado** (`scale_pos_weight`), elevando o Recall de `83,67%` para `91,84%` (limiar `0,3`).
- Incluída análise explícita de **Verdadeiros Positivos vs. Falsos Alarmes** na matriz de confusão para justificar a escolha do limiar sob a ótica de negócio.

---

## 📂 Estrutura do Repositório

```text
deteccao-fraude-cartao-credito/
├── README.md                 # Documentação completa dos resultados e decisões
├── deteccao_fraude.ipynb     # Notebook executável com todas as saídas e gráficos salvos
└── .gitignore                # Impede o envio de arquivos .csv (>100 MB) para o GitHub
```

## ▶️ Como Executar

1. Instale as dependências:
   ```bash
   pip install pandas numpy scikit-learn xgboost shap matplotlib
   ```
2. Abra e execute [deteccao_fraude.ipynb](./deteccao_fraude.ipynb) do início ao fim (os dados são carregados automaticamente pela URL oficial).
