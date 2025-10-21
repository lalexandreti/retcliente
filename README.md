---
title: Retcliente
emoji: 🏆
colorFrom: gray
colorTo: pink
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---


# PPCA — Churn (Regressão Logística)

App em **Gradio** no padrão (Blocos 1/5 → 5/5).

## Estrutura
.
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── Churn_Modelling.csv

## Como usar
1) Na aba **📥 Dados & EDA**, carregue um CSV **ou** clique em **Carregar dataset de exemplo** (usa `data/Churn_Modelling.csv`).
2) Se for o *Churn_Modelling.csv*, o app detecta automaticamente o alvo `Exited` e as features.
3) Clique em **🔄 Atualizar Todos os Gráficos** para rodar EDA + Treino.
4) Na aba **⚙️ Treino & Avaliação**, ajuste penalidade (L1/L2), C, test_size, SMOTE e rode o **Treinar Modelo**.

## Saídas
- ROC/AUC, acurácia, precisão, sensibilidade, especificidade, F1
- Matriz de confusão (HTML)
- VIF (numéricas)
- Coeficientes & Odds Ratio
- Resumo para relatório (copiar/colar)
