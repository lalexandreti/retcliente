# -*- coding: utf-8 -*-
"""
App: Retenção de Clientes (Churn) — Regressão Logística
PPCA/UnB — AEDI — Tarefa 5

Padrão do usuário (Blocos 1/5 a 5/5)

• carrega um CSV de clientes, realiza EDA, valida pressupostos básicos da Regressão Logística, permite balanceamento de classes (SMOTE) e regularização (L1/L2) e, por fim,
  treina e avalia o modelo com métricas (AUC/ROC, acurácia, precisão, sensibilidade, especificidade) e interpreta os coeficientes/odds ratio e importância de variáveis.

• Compatibilidade: qualquer base tabular com uma coluna-alvo binária (e.g., churn: 0/1, stay/leave).
  O app permite selecionar a coluna alvo e as features. 
  Tem preset automático para o dataset Churn_Modelling.csv (alvo: `Exited`).

"""

# ================================================================
# Bloco 1/5 — Imports, Configurações, Seed e Funções Utilitárias
# ================================================================
import os, warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # ambiente headless
import matplotlib.pyplot as plt

import gradio as gr

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ---- Helpers Gráficos ----
def _plot_roc(y_true: np.ndarray, y_proba: np.ndarray) -> plt.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig = plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR (1 - Especificidade)")
    plt.ylabel("TPR (Sensibilidade)")
    plt.title("Curva ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    return fig


def _plot_target_balance(y: pd.Series, target_name: str) -> plt.Figure:
    vc = y.value_counts().sort_index()
    fig = plt.figure(figsize=(5, 4))
    vc.plot(kind="bar")
    plt.title(f"Distribuição da variável alvo: {target_name}")
    plt.xlabel("Classe")
    plt.ylabel("Contagem")
    plt.tight_layout()
    return fig


def _confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return {
        "acuracia": acc,
        "precisao": prec,
        "sensibilidade": rec,
        "especificidade": spec,
        "f1": f1,
    }


def _odds_ratio_df(feature_names: List[str], coefs: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"variavel": feature_names, "coef": coefs})
    df["odds_ratio"] = np.exp(df["coef"])  # exp(beta)
    df["importancia_abs"] = df["coef"].abs()
    df = df.sort_values("importancia_abs", ascending=False).reset_index(drop=True)
    return df[["variavel", "coef", "odds_ratio"]]


def _numeric_categorical_cols(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str]]:
    num_cols, cat_cols = [], []
    for c in df.columns:
        if c == target:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)
    return num_cols, cat_cols


def _compute_vif(df_num: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Computa VIF apenas para variáveis numéricas (pré-encoding)."""
    if df_num.empty or df_num.shape[1] < 2:
        return None
    X = sm.add_constant(df_num)
    vif_data = []
    for i in range(1, X.shape[1]):  # pula a constante
        vif = variance_inflation_factor(X.values, i)
        vif_data.append({"variavel": X.columns[i], "VIF": float(vif)})
    return pd.DataFrame(vif_data).sort_values("VIF", ascending=False)


# ---- Preset para Churn_Modelling.csv ----
KNOWN_ID_COLS = {"rownumber", "customerid", "surname"}

def detect_churn_preset(df: pd.DataFrame) -> Optional[Tuple[str, List[str]]]:
    cols_lower = {c.lower() for c in df.columns}
    if "exited" in cols_lower:
        target = [c for c in df.columns if c.lower() == "exited"][0]
        feats = [c for c in df.columns if c.lower() not in KNOWN_ID_COLS and c.lower() != "exited"]
        return target, feats
    return None


# ================================================================
# Bloco 2/5 — Carga de Dados + EDA
# ================================================================
@dataclass
class EDAResult:
    info: str
    target_plot: Optional[plt.Figure]
    head_html: str


def run_eda(df: pd.DataFrame, target_col: str) -> EDAResult:
    assert target_col in df.columns, "Coluna alvo não encontrada no dataset."
    y = df[target_col]
    info_lines = []
    info_lines.append(f"Linhas: {df.shape[0]} | Colunas: {df.shape[1]}")
    info_lines.append(f"Tipos:\n{df.dtypes.to_string()}")
    vc = y.value_counts(dropna=False)
    info_lines.append("\nDistribuição do alvo:\n" + vc.to_string())
    bal = (vc.min() / vc.max()) if vc.max() > 0 else np.nan
    info_lines.append(f"Balanceamento (min/max): {bal:.3f}")
    target_plot = _plot_target_balance(y, target_col)
    head_html = df.head(10).to_html(index=False)
    return EDAResult(info="\n".join(info_lines), target_plot=target_plot, head_html=head_html)


# ================================================================
# Bloco 3/5 — Modelagem (Treino e Avaliação)
# ================================================================
@dataclass
class TrainConfig:
    target: str
    features: List[str]
    test_size: float = 0.25
    penalty: str = "l2"
    C: float = 1.0
    use_smote: bool = False
    max_iter: int = 2000


@dataclass
class TrainResult:
    metrics: Dict[str, float]
    odds_table_html: str
    vif_html: Optional[str]
    roc_fig: plt.Figure
    cmatrix_html: str
    feature_names: List[str]


def train_and_evaluate(df: pd.DataFrame, cfg: TrainConfig) -> TrainResult:
    drop_cols = [c for c in df.columns if c.lower() in KNOWN_ID_COLS]
    df = df.drop(columns=drop_cols)
    cols = list(set(cfg.features + [cfg.target]))
    data = df[cols].dropna()
    y = data[cfg.target]
    X = data.drop(columns=[cfg.target])
    num_cols, cat_cols = _numeric_categorical_cols(data, cfg.target)
    vif_html = None
    if num_cols:
        vif_df = _compute_vif(data[num_cols])
        if vif_df is not None:
            vif_html = vif_df.to_html(index=False)
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ])
    logreg = LogisticRegression(
        penalty=cfg.penalty, C=cfg.C, max_iter=cfg.max_iter,
        solver="saga", random_state=RANDOM_SEED
    )
    steps = [("pre", preprocessor)]
    if cfg.use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_SEED)))
    steps.append(("clf", logreg))
    pipe = ImbPipeline(steps=steps)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=RANDOM_SEED, stratify=y
    )
    pipe.fit(X_train, y_train)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = _confusion_metrics(y_test.values, y_pred)
    metrics["auc"] = roc_auc_score(y_test, y_proba)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    cm_df = pd.DataFrame([[tn, fp], [fn, tp]],
                         columns=["Pred 0", "Pred 1"],
                         index=["Real 0", "Real 1"])
    cmatrix_html = cm_df.to_html()
    roc_fig = _plot_roc(y_test.values, y_proba)
    feature_names = []
    if num_cols:
        feature_names += [f"num__{c}" for c in num_cols]
    if cat_cols:
        ohe: OneHotEncoder = pipe.named_steps["pre"].named_transformers_["cat"]
        onames = list(ohe.get_feature_names_out(cat_cols))
        feature_names += [f"cat__{name}" for name in onames]
    coefs = pipe.named_steps["clf"].coef_.ravel()
    odds_df = _odds_ratio_df(feature_names, coefs)
    odds_table_html = odds_df.to_html(index=False)
    return TrainResult(metrics, odds_table_html, vif_html, roc_fig, cmatrix_html, feature_names)


# ================================================================
# Bloco 4/5 — Saídas e Relatório
# ================================================================
def format_metrics(metrics: Dict[str, float]) -> str:
    return "\n".join([
        f"AUC: {metrics.get('auc', 0):.4f}",
        f"Acurácia: {metrics.get('acuracia', 0):.4f}",
        f"Precisão: {metrics.get('precisao', 0):.4f}",
        f"Sensibilidade: {metrics.get('sensibilidade', 0):.4f}",
        f"Especificidade: {metrics.get('especificidade', 0):.4f}",
        f"F1-score: {metrics.get('f1', 0):.4f}",
    ])


def make_report_summary(cfg: TrainConfig, tr: TrainResult) -> str:
    lines = [f"# Sumário do Modelo — Regressão Logística (Churn)\n",
             f"Alvo: {cfg.target}",
             f"Features ({len(cfg.features)}): {', '.join(cfg.features)}",
             f"Penalidade: {cfg.penalty} | C: {cfg.C} | SMOTE: {cfg.use_smote}",
             f"\n## Métricas\n{format_metrics(tr.metrics)}",
             "\n## Principais variáveis:"]
    try:
        odds_df = pd.read_html(tr.odds_table_html)[0].head(10)
        for _, r in odds_df.iterrows():
            lines.append(f"- {r['variavel']}: coef={r['coef']:.3f}, OR={r['odds_ratio']:.3f}")
    except Exception:
        lines.append("(Falha ao ler tabela de odds.)")
    return "\n".join(lines)


# ================================================================
# Bloco 5/5 — Interface (Gradio)
# ================================================================
CSS = ":root { --block-label-padding: 6px 8px; }"

with gr.Blocks(css=CSS, title="PPCA Tarefa 5 — Churn (Logística)") as demo:
    gr.Markdown("""
    # 🧩 PPCA — Tarefa 5 | Retenção de Clientes — Regressão Logística (Churn)
    **Padrão do projeto (Blocos 1/5 → 5/5)**  
    Use o preset automático para **data/Churn_Modelling.csv** ou carregue outro CSV.
    """)

    with gr.Tab("📥 Dados & EDA"):
        with gr.Row():
            in_file = gr.File(label="CSV de entrada", file_types=[".csv"], file_count="single")
        with gr.Row():
            load_btn = gr.Button("Carregar & Detectar Colunas")
            load_sample_btn = gr.Button("Carregar dataset de exemplo")
            update_all_btn = gr.Button("🔄 Atualizar Todos os Gráficos")
            clear_btn = gr.Button("🧹 Limpar")
        with gr.Row():
            cols_out = gr.JSON(label="Colunas Detectadas (tipo)")
        with gr.Row():
            target_dd = gr.Dropdown(label="Coluna Alvo (binária)", choices=[], multiselect=False)
        with gr.Row():
            feats_dd = gr.Dropdown(label="Features (X)", choices=[], multiselect=True)
        with gr.Row():
            eda_info = gr.Textbox(label="Resumo EDA", lines=12)
        with gr.Row():
            eda_plot = gr.Plot(label="Distribuição do Alvo")
        with gr.Row():
            head_html = gr.HTML(label="Prévia do Dataset (head)")

    with gr.Tab("⚙️ Treino & Avaliação"):
        with gr.Row():
            penalty = gr.Radio(["l1", "l2"], value="l2", label="Penalidade")
            C = gr.Slider(0.01, 5.0, 1.0, step=0.01, label="C")
            test_size = gr.Slider(0.1, 0.4, 0.25, step=0.05, label="Proporção de teste")
            smote_chk = gr.Checkbox(False, label="Aplicar SMOTE")
        with gr.Row():
            train_btn = gr.Button("Treinar Modelo")
            refresh_btn = gr.Button("🔄 Atualizar Métricas & Gráficos")
        with gr.Row():
            metrics_box = gr.Textbox(label="Métricas", lines=10)
        with gr.Row():
            roc_plot = gr.Plot(label="Curva ROC")
        with gr.Row():
            cm_html = gr.HTML(label="Matriz de Confusão")
        with gr.Row():
            vif_html = gr.HTML(label="VIF (multicolinearidade)")
        with gr.Row():
            odds_html = gr.HTML(label="Coeficientes & Odds Ratio")
        with gr.Row():
            report_box = gr.Textbox(label="Resumo para Relatório", lines=14)

    state_df = gr.State(None)

    def cb_load(file_obj):
        if file_obj is None:
            raise gr.Error("Envie um CSV.")
        df = pd.read_csv(file_obj.name)
        dtypes = df.dtypes
        cols_info = {c: str(dtypes[c]) for c in df.columns}
        preset = detect_churn_preset(df)
        if preset:
            target, feats = preset
            tgt = gr.update(choices=list(df.columns), value=target)
            feat = gr.update(choices=[c for c in df.columns if c != target], value=feats)
        else:
            tgt = gr.update(choices=list(df.columns))
            feat = gr.update(choices=list(df.columns))
        return df, cols_info, tgt, feat

    def cb_load_sample():
        path = "data/Churn_Modelling.csv"
        if not os.path.exists(path):
            raise gr.Error("Arquivo data/Churn_Modelling.csv não encontrado.")
        df = pd.read_csv(path)
        dtypes = df.dtypes
        cols_info = {c: str(dtypes[c]) for c in df.columns}
        preset = detect_churn_preset(df)
        if preset:
            target, feats = preset
            tgt = gr.update(choices=list(df.columns), value=target)
            feat = gr.update(choices=[c for c in df.columns if c != target], value=feats)
        else:
            tgt = gr.update(choices=list(df.columns))
            feat = gr.update(choices=list(df.columns))
        return df, cols_info, tgt, feat

    load_btn.click(cb_load, [in_file], [state_df, cols_out, target_dd, feats_dd])
    load_sample_btn.click(cb_load_sample, [], [state_df, cols_out, target_dd, feats_dd])

    def cb_eda(df, target):
        if df is None or not target:
            raise gr.Error("Carregue dataset e selecione a coluna alvo.")
        res = run_eda(df, target)
        return res.info, res.target_plot, res.head_html

    def cb_train(df, target, feats, penalty, C, test_size, use_smote):
        if df is None or not target or not feats:
            raise
