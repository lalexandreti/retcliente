# -*- coding: utf-8 -*-
"""
App: Retenção de Clientes (Churn) — Regressão Logística
PPCA/UnB — AEDI — Tarefa 5

Padrão do usuário (Blocos 1/5 a 5/5).
- Auto-carrega data/Churn_Modelling.csv na inicialização (se existir) e já roda EDA + Treino.
- Treino & Avaliação aprimorados: grade de métricas, Curva PR e gráfico Top 10 variáveis (|coef|).
"""

# ================================================================
# Bloco 1/5 — Imports, Configurações, Seed e Helpers
# ================================================================
import os, warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

import gradio as gr

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ===== Cabeçalho/rodapé no padrão anovaimob =====
AUTHOR_NAME = "Luiz Alexandre Rodrigues Silva"

ASSETS = {
    "top_logo": "assets/MARCADOR.png",
    "ppca_logo": "assets/logo_ppca.png",
}

HEADER_MD = f"""
# 🏦📉 Retenção de Clientes (Churn) — Regressão Logística (UnB/PPCA)

- **Mestrando:** {AUTHOR_NAME}  
- **Análise Estatística de Dados e Informações – PPCA/UnB**  
- **Outubro de 2025**

Use o dataset de exemplo **Churn_Modelling.csv** ou carregue o seu.  
Escolha a coluna **alvo** e as **features**, rode a **EDA** e **treine** o modelo (Logística com L1/L2, SMOTE opcional).
"""

FOOTER_MD = """
Compatível com bases tabulares (alvo binário 0/1).
Programa de Pós-Graduação em Computação Aplicada (PPCA) — Universidade de Brasília (UnB).
"""

CUSTOM_CSS = """
/* Centraliza imagens e melhora legibilidade */
.svelte-1ipelgc img, .gr-image img { margin-left: auto; margin-right: auto; display: block; }
.markdown-body table { border-collapse: collapse; }
.markdown-body table td, .markdown-body table th { border: 1px solid var(--border-color-primary); padding: 6px 10px; }
/* grade de métricas */
.metrics-grid { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:8px; margin:6px 0;}
.metric-card { padding:10px; border:1px solid var(--border-color-primary); border-radius:10px; text-align:center;}
.metric-card .big { font-size:22px; font-weight:700; line-height:1.1; }
.metric-card .lbl { font-size:12px; opacity:.9; }
"""

# ---- Helpers gráficos e métricas ----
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

def _plot_pr(y_true: np.ndarray, y_proba: np.ndarray) -> plt.Figure:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    fig = plt.figure(figsize=(5, 4))
    plt.plot(recall, precision, label="Curva PR")
    plt.xlabel("Recall")
    plt.ylabel("Precisão")
    plt.title("Curva Precisão × Recall (PR)")
    plt.legend(loc="lower left")
    plt.tight_layout()
    return fig

def _plot_target_balance(y: pd.Series, target_name: str) -> plt.Figure:
    vc = y.value_counts().sort_index()
    fig = plt.figure(figsize=(5, 4))
    vc.plot(kind="bar")
    plt.title(f"Distribuição do alvo: {target_name}")
    plt.xlabel("Classe")
    plt.ylabel("Contagem")
    plt.tight_layout()
    return fig

def _plot_top_features_bar(odds_df: pd.DataFrame, topn: int = 10) -> plt.Figure:
    top = odds_df.copy()
    top["|coef|"] = top["coef"].abs()
    top = top.sort_values("|coef|", ascending=False).head(topn).iloc[::-1]  # para barh ascendente
    fig = plt.figure(figsize=(6, 4.5))
    plt.barh(top["variavel"], top["|coef|"])
    plt.xlabel("|coeficiente|")
    plt.ylabel("variável (pós-encoding)")
    plt.title(f"Top {topn} variáveis por |coef|")
    plt.tight_layout()
    return fig

def _confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return {"acuracia": acc, "precisao": prec, "sensibilidade": rec, "especificidade": spec, "f1": f1}

def _odds_ratio_df(feature_names: List[str], coefs: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"variavel": feature_names, "coef": coefs})
    df["odds_ratio"] = np.exp(df["coef"])
    df["importancia_abs"] = df["coef"].abs()
    df = df.sort_values("importancia_abs", ascending=False).reset_index(drop=True)
    return df[["variavel", "coef", "odds_ratio"]]

def _numeric_categorical_cols(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str]]:
    num_cols, cat_cols = [], []
    for c in df.columns:
        if c == target:
            continue
        (num_cols if pd.api.types.is_numeric_dtype(df[c]) else cat_cols).append(c)
    return num_cols, cat_cols

def _compute_vif(df_num: pd.DataFrame) -> Optional[pd.DataFrame]:
    """VIF apenas para numéricas (pré-encoding)."""
    if df_num.empty or df_num.shape[1] < 2:
        return None
    X = sm.add_constant(df_num)
    out = []
    for i in range(1, X.shape[1]):  # pula a constante
        out.append({"variavel": X.columns[i], "VIF": float(variance_inflation_factor(X.values, i))})
    return pd.DataFrame(out).sort_values("VIF", ascending=False)

# IDs comuns do dataset de exemplo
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
    lines = [
        f"Linhas: {df.shape[0]} | Colunas: {df.shape[1]}",
        f"Tipos:\n{df.dtypes.to_string()}",
        "\nDistribuição do alvo:\n" + y.value_counts(dropna=False).to_string(),
    ]
    vc = y.value_counts()
    bal = (vc.min() / vc.max()) if not vc.empty else np.nan
    lines.append(f"Balanceamento (min/max): {bal:.3f}")
    return EDAResult("\n".join(lines), _plot_target_balance(y, target_col), df.head(10).to_html(index=False))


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
    metrics_grid_html: str
    odds_table_html: str
    vif_html: Optional[str]
    roc_fig: plt.Figure
    pr_fig: plt.Figure
    topfeat_fig: plt.Figure
    cmatrix_html: str
    feature_names: List[str]

def _metrics_grid_html(m: Dict[str, float]) -> str:
    return f"""
<div class="metrics-grid">
  <div class="metric-card"><div class="big">{m.get('auc', float('nan')):.3f}</div><div class="lbl">AUC</div></div>
  <div class="metric-card"><div class="big">{m.get('acuracia', float('nan')):.3f}</div><div class="lbl">Acurácia</div></div>
  <div class="metric-card"><div class="big">{m.get('precisao', float('nan')):.3f}</div><div class="lbl">Precisão</div></div>
  <div class="metric-card"><div class="big">{m.get('sensibilidade', float('nan')):.3f}</div><div class="lbl">Recall</div></div>
  <div class="metric-card"><div class="big">{m.get('especificidade', float('nan')):.3f}</div><div class="lbl">Especificidade</div></div>
  <div class="metric-card"><div class="big">{m.get('f1', float('nan')):.3f}</div><div class="lbl">F1-score</div></div>
</div>
"""

def train_and_evaluate(df: pd.DataFrame, cfg: TrainConfig) -> TrainResult:
    # Remove identificadores comuns
    drop_cols = [c for c in df.columns if c.lower() in KNOWN_ID_COLS]
    df = df.drop(columns=drop_cols)

    assert cfg.target in df.columns, "Coluna alvo inválida."
    cols = list(set(cfg.features + [cfg.target]))
    data = df[cols].dropna()

    y = data[cfg.target]
    X = data.drop(columns=[cfg.target])

    # Tipos
    num_cols, cat_cols = _numeric_categorical_cols(data, cfg.target)

    # VIF (numéricas)
    vif_html = None
    if num_cols:
        vif_df = _compute_vif(data[num_cols])
        if vif_df is not None:
            vif_html = vif_df.to_html(index=False)

    # Pré-processamento
    numeric_transformer = Pipeline([("scaler", StandardScaler())])
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    pre = ColumnTransformer(
        [("num", numeric_transformer, num_cols),
         ("cat", categorical_transformer, cat_cols)],
        remainder="drop"
    )

    # Modelo
    logreg = LogisticRegression(
        penalty=cfg.penalty, C=cfg.C, max_iter=cfg.max_iter,
        solver="saga", random_state=RANDOM_SEED
    )

    steps = [("pre", pre)]
    if cfg.use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_SEED)))
    steps.append(("clf", logreg))
    pipe = ImbPipeline(steps)

    # Split e treino
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=cfg.test_size, random_state=RANDOM_SEED, stratify=y
    )
    pipe.fit(Xtr, ytr)

    # Predições
    y_proba = pipe.predict_proba(Xte)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    # Métricas
    metrics = _confusion_metrics(yte.values, y_pred)
    metrics["auc"] = roc_auc_score(yte, y_proba)

    tn, fp, fn, tp = confusion_matrix(yte, y_pred).ravel()
    cm_df = pd.DataFrame([[tn, fp], [fn, tp]],
                         columns=["Pred 0", "Pred 1"], index=["Real 0", "Real 1"])
    cm_html = cm_df.to_html()

    roc_fig = _plot_roc(yte.values, y_proba)
    pr_fig  = _plot_pr(yte.values, y_proba)

    # Nomes pós-encoding e Odds Ratio
    feat_names = []
    if num_cols:
        feat_names += [f"num__{c}" for c in num_cols]
    if cat_cols:
        ohe: OneHotEncoder = pipe.named_steps["pre"].named_transformers_["cat"]
        feat_names += [f"cat__{n}" for n in ohe.get_feature_names_out(cat_cols)]
    coefs = pipe.named_steps["clf"].coef_.ravel()
    odds_df = _odds_ratio_df(feat_names, coefs)
    odds_html = odds_df.to_html(index=False)

    topfeat_fig = _plot_top_features_bar(odds_df, topn=10)

    return TrainResult(
        metrics=metrics,
        metrics_grid_html=_metrics_grid_html(metrics),
        odds_table_html=odds_html,
        vif_html=vif_html,
        roc_fig=roc_fig,
        pr_fig=pr_fig,
        topfeat_fig=topfeat_fig,
        cmatrix_html=cm_html,
        feature_names=feat_names,
    )


# ================================================================
# Bloco 4/5 — Saídas e Relatório
# ================================================================
def format_metrics(m: Dict[str, float]) -> str:
    return "\n".join([
        f"AUC: {m.get('auc', float('nan')):.4f}",
        f"Acurácia: {m.get('acuracia', float('nan')):.4f}",
        f"Precisão: {m.get('precisao', float('nan')):.4f}",
        f"Sensibilidade (Recall): {m.get('sensibilidade', float('nan')):.4f}",
        f"Especificidade: {m.get('especificidade', float('nan')):.4f}",
        f"F1-score: {m.get('f1', float('nan')):.4f}",
    ])

def make_report_summary(cfg: TrainConfig, tr: TrainResult) -> str:
    lines = [
        "# Sumário do Modelo — Regressão Logística (Churn)\n",
        f"Alvo: {cfg.target}",
        f"Features ({len(cfg.features)}): {', '.join(cfg.features)}",
        f"Penalidade: {cfg.penalty} | C: {cfg.C} | SMOTE: {cfg.use_smote} | Test size: {cfg.test_size}",
        "\n## Métricas",
        format_metrics(tr.metrics),
        "\n## Principais variáveis (por |coef|):"
    ]
    try:
        head = pd.read_html(tr.odds_table_html)[0].head(10)
        for _, r in head.iterrows():
            lines.append(f"- {r['variavel']}: coef={r['coef']:.3f}, OR={r['odds_ratio']:.3f}")
    except Exception:
        lines.append("(Falha ao ler a tabela de odds para sumarização.)")
    return "\n".join(lines)


# ================================================================
# Bloco 5/5 — Interface (Gradio)
# ================================================================
with gr.Blocks(css=CUSTOM_CSS, title="PPCA Tarefa 5 — Churn (Logística)") as demo:
    # Logos + Cabeçalho
    with gr.Column():
        if os.path.exists(ASSETS["top_logo"]):
            gr.Image(value=ASSETS["top_logo"], show_download_button=False, interactive=False, label="", height=140)
        if os.path.exists(ASSETS["ppca_logo"]):
            gr.Image(value=ASSETS["ppca_logo"], show_download_button=False, interactive=False, label="", height=60)
        gr.Markdown(HEADER_MD)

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
            C = gr.Slider(0.01, 5.0, value=1.0, step=0.01, label="C (inverso da regularização)")
            test_size = gr.Slider(0.1, 0.4, value=0.25, step=0.05, label="Proporção de teste")
            smote_chk = gr.Checkbox(value=False, label="Aplicar SMOTE (balancear classes)")
        with gr.Row():
            train_btn = gr.Button("Treinar Modelo")
            refresh_btn = gr.Button("🔄 Atualizar Métricas & Gráficos")

        # Nova apresentação:
        with gr.Row():
            metrics_grid_html = gr.HTML(label="Métricas (grade)")
        with gr.Row():
            roc_plot = gr.Plot(label="Curva ROC")
            pr_plot  = gr.Plot(label="Curva PR")
        with gr.Row():
            cm_html = gr.HTML(label="Matriz de Confusão")
            topfeat_plot = gr.Plot(label="Top 10 variáveis (|coef|)")
        with gr.Row():
            vif_html = gr.HTML(label="VIF (multicolinearidade) — variáveis numéricas")
            odds_html = gr.HTML(label="Coeficientes & Odds Ratio (ordenado por |coef|)")
        with gr.Row():
            metrics_box = gr.Textbox(label="Métricas (texto)", lines=10)
        with gr.Row():
            report_box = gr.Textbox(label="Resumo para Relatório (copiar/colar)", lines=14)

    # ---- Estado
    state_df = gr.State(None)

    # ---- Callbacks
    def cb_load(file_obj):
        if file_obj is None:
            raise gr.Error("Envie um CSV para continuar.")
        df = pd.read_csv(file_obj.name)
        dtypes = df.dtypes
        cols_info = {c: str(dtypes[c]) for c in df.columns}
        preset = detect_churn_preset(df)
        if preset is not None:
            target, feats = preset
            tgt_update = gr.update(choices=list(df.columns), value=target)
            feats_update = gr.update(choices=[c for c in df.columns if c != target], value=feats)
        else:
            tgt_update = gr.update(choices=list(df.columns))
            feats_update = gr.update(choices=[c for c in df.columns if c != list(df.columns)[0]])
        return df, cols_info, tgt_update, feats_update

    def cb_load_sample():
        path = "data/Churn_Modelling.csv"
        if not os.path.exists(path):
            raise gr.Error("Arquivo de exemplo não encontrado em data/Churn_Modelling.csv")
        df = pd.read_csv(path)
        dtypes = df.dtypes
        cols_info = {c: str(dtypes[c]) for c in df.columns}
        preset = detect_churn_preset(df)
        if preset is not None:
            target, feats = preset
            tgt_update = gr.update(choices=list(df.columns), value=target)
            feats_update = gr.update(choices=[c for c in df.columns if c != target], value=feats)
        else:
            tgt_update = gr.update(choices=list(df.columns))
            feats_update = gr.update(choices=[c for c in df.columns if c != list(df.columns)[0]])
        return df, cols_info, tgt_update, feats_update

    def cb_eda(df, target):
        if df is None:
            raise gr.Error("Carregue o dataset primeiro.")
        if not target:
            raise gr.Error("Selecione a coluna alvo.")
        res = run_eda(df.copy(), target)
        return res.info, res.target_plot, res.head_html

    def cb_train(df, target, feats, penalty, C, test_size, use_smote):
        if df is None:
            raise gr.Error("Carregue o dataset primeiro.")
        if not target or not feats:
            raise gr.Error("Selecione alvo e pelo menos uma feature.")
        cfg = TrainConfig(target=target, features=feats, penalty=penalty, C=float(C),
                          test_size=float(test_size), use_smote=bool(use_smote))
        tr = train_and_evaluate(df.copy(), cfg)
        return (
            tr.metrics_grid_html,
            tr.roc_fig,
            tr.pr_fig,
            tr.cmatrix_html,
            tr.topfeat_fig,
            tr.vif_html if tr.vif_html is not None else "<i>(Sem VIF — não há variáveis numéricas suficientes.)</i>",
            tr.odds_table_html,
            format_metrics(tr.metrics),
            make_report_summary(cfg, tr),
        )

    # Ações
    load_btn.click(cb_load, inputs=[in_file], outputs=[state_df, cols_out, target_dd, feats_dd])
    load_sample_btn.click(cb_load_sample, inputs=[], outputs=[state_df, cols_out, target_dd, feats_dd])

    def cb_update_all(df, target, feats, penalty, C, test_size, use_smote):
        info, plot, head = cb_eda(df, target)
        (mgrid, roc, pr, cm, topfeat, vif, odds, mtxt, rep) = cb_train(
            df, target, feats, penalty, C, test_size, use_smote
        )
        return info, plot, head, mgrid, roc, pr, cm, topfeat, vif, odds, mtxt, rep

    update_all_btn.click(
        cb_update_all,
        inputs=[state_df, target_dd, feats_dd, penalty, C, test_size, smote_chk],
        outputs=[eda_info, eda_plot, head_html, metrics_grid_html, roc_plot, pr_plot, cm_html,
                 topfeat_plot, vif_html, odds_html, metrics_box, report_box]
    )

    refresh_btn.click(
        cb_train,
        inputs=[state_df, target_dd, feats_dd, penalty, C, test_size, smote_chk],
        outputs=[metrics_grid_html, roc_plot, pr_plot, cm_html, topfeat_plot, vif_html, odds_html, metrics_box, report_box]
    )

    def cb_clear():
        return (
            None,  # state_df
            gr.update(value={}),  # cols_out
            gr.update(choices=[], value=None),  # target_dd
            gr.update(choices=[], value=[]),    # feats_dd
            "",  # eda_info
            None,  # eda_plot
            "",   # head_html
            "",   # metrics_grid_html
            None,  # roc_plot
            None,  # pr_plot
            "",    # cm_html
            None,  # topfeat_plot
            "",    # vif_html
            "",    # odds_html
            "",    # metrics_box
            ""     # report_box
        )

    clear_btn.click(
        cb_clear,
        inputs=[],
        outputs=[state_df, cols_out, target_dd, feats_dd, eda_info, eda_plot, head_html,
                 metrics_grid_html, roc_plot, pr_plot, cm_html, topfeat_plot, vif_html,
                 odds_html, metrics_box, report_box]
    )

    # Rodapé
    gr.Markdown(FOOTER_MD)

    # ---- Auto-load na abertura do Space (se data/Churn_Modelling.csv existir) ----
    def cb_autoload():
        path = "data/Churn_Modelling.csv"
        if not os.path.exists(path):
            # Não faz nada se não existir
            return (None, {}, gr.update(choices=[]), gr.update(choices=[]),
                    "", None, "", "", None, None, "", None, "", "", "")
        # carrega e prepara
        df = pd.read_csv(path)
        cols_info = {c: str(df.dtypes[c]) for c in df.columns}
        preset = detect_churn_preset(df)
        if preset is None:
            # sem preset, só preenche colunas
            return (df, cols_info, gr.update(choices=list(df.columns)),
                    gr.update(choices=list(df.columns)), "", None, "", "", None, None, "", None, "", "", "")
        target, feats = preset
        # roda EDA + Treino direto
        res = run_eda(df.copy(), target)
        cfg = TrainConfig(target=target, features=feats)
        tr  = train_and_evaluate(df.copy(), cfg)
        return (
            df, cols_info,
            gr.update(choices=list(df.columns), value=target),
            gr.update(choices=[c for c in df.columns if c != target], value=feats),
            res.info, res.target_plot, res.head_html,
            tr.metrics_grid_html, tr.roc_fig, tr.pr_fig, tr.cmatrix_html, tr.topfeat_fig,
            tr.vif_html if tr.vif_html is not None else "<i>(Sem VIF — não há variáveis numéricas suficientes.)</i>",
            tr.odds_table_html, format_metrics(tr.metrics), make_report_summary(cfg, tr)
        )

    demo.load(
        cb_autoload,
        inputs=None,
        outputs=[state_df, cols_out, target_dd, feats_dd, eda_info, eda_plot, head_html,
                 metrics_grid_html, roc_plot, pr_plot, cm_html, topfeat_plot, vif_html,
                 odds_html, metrics_box, report_box]
    )

# ---- Execução no HF Spaces ----
if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
