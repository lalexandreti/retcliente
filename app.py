# -*- coding: utf-8 -*-
"""
Retenção de Clientes (Churn) — Regressão Logística | PPCA/UnB

- DADOS & EDA enriquecidos (cartões, faltantes, correlação, prévia)
- Apelidos PT-BR para colunas na UI (treino usa nomes originais)
- Auto-carrega data/Churn_Modelling.csv e já roda EDA + Treino
- Relatório em HTML com botão de download
- Verificação de linearidade do logit: gráfico "log-odds por decis" (por variável numérica)
- Correção: nomes pós-OneHot usam colunas ORIGINAIS no get_feature_names_out
"""

# ================================================================
# Bloco 1/5 — Imports, Config, Seed, Cabeçalho e CSS
# ================================================================
import os, warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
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

# ===== Cabeçalho/rodapé =====
AUTHOR_NAME = "Luiz Alexandre Rodrigues Silva"
ASSETS = {"top_logo": "assets/MARCADOR.png", "ppca_logo": "assets/logo_ppca.png"}

HEADER_MD = f"""
# 🏦📉 Retenção de Clientes (Churn) — Regressão Logística (UnB/PPCA)

- **Mestrando:** {AUTHOR_NAME}  
- **Análise Estatística de Dados e Informações – PPCA/UnB**  
- **Outubro de 2025**

Use **Churn_Modelling.csv** (já carregado) ou envie seu CSV.  
Escolha **alvo** e **features**, rode a **EDA** e **treine** (Logística L1/L2; SMOTE opcional).
"""

FOOTER_MD = """
Compatível com bases tabulares (alvo binário 0/1).
Programa de Pós-Graduação em Computação Aplicada (PPCA) — Universidade de Brasília (UnB).
"""

CUSTOM_CSS = """
.svelte-1ipelgc img, .gr-image img { margin-left:auto; margin-right:auto; display:block; }
.markdown-body table { border-collapse: collapse; }
.markdown-body table td, .markdown-body table th { border: 1px solid var(--border-color-primary); padding: 6px 10px; }

/* cartões EDA */
.eda-cards { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:10px; margin:8px 0; }
.eda-card { padding:10px; border:1px solid var(--border-color-primary); border-radius:10px; text-align:center; }
.eda-card .big { font-size:22px; font-weight:700; line-height:1.1; }
.eda-card .lbl { font-size:12px; opacity:.9; }

/* grade métricas */
.metrics-grid { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:8px; margin:6px 0;}
.metric-card { padding:10px; border:1px solid var(--border-color-primary); border-radius:10px; text-align:center;}
.metric-card .big { font-size:22px; font-weight:700; line-height:1.1; }
.metric-card .lbl { font-size:12px; opacity:.9; }
"""

# ================================================================
# Bloco 2/5 — Aliases PT-BR, Helpers de EDA & Modelagem
# ================================================================
ALIASES_PT_ORIGLOW = {
    "rownumber": "Linha",
    "customerid": "ID do Cliente",
    "surname": "Sobrenome",
    "creditscore": "Score de Crédito",
    "geography": "País/Região",
    "gender": "Gênero",
    "age": "Idade",
    "tenure": "Tempo de Relacionamento (anos)",
    "balance": "Saldo",
    "numofproducts": "Qtd de Produtos",
    "hascrcard": "Possui Cartão de Crédito",
    "isactivemember": "Cliente Ativo",
    "estimatedsalary": "Salário Estimado",
    "exited": "Churn (Saiu)",
}

def _build_alias_maps(cols: List[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    o2a, a2o = {}, {}
    for c in cols:
        alias = ALIASES_PT_ORIGLOW.get(c.lower(), None)
        if alias is None:
            alias = c.strip().replace("_", " ").replace("-", " ").title()
        o2a[c] = alias
        a2o[alias] = c
    return o2a, a2o

def _apply_alias_list(lst: List[str], o2a: Dict[str, str]) -> List[str]:
    return [o2a.get(x, x) for x in lst]

def _alias_of(name: str, o2a: Dict[str, str]) -> str:
    return o2a.get(name, name)

def _orig_of(name: str, a2o: Dict[str, str]) -> str:
    return a2o.get(name, name)

KNOWN_ID_COLS = {"rownumber", "customerid", "surname"}

# ---- Plots auxiliares ----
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

def _plot_target_balance(y: pd.Series, target_alias: str) -> plt.Figure:
    vc = y.value_counts().sort_index()
    fig = plt.figure(figsize=(5, 4))
    vc.plot(kind="bar")
    plt.title(f"Distribuição do alvo: {target_alias}")
    plt.xlabel("Classe")
    plt.ylabel("Contagem")
    plt.tight_layout()
    return fig

def _plot_missing(df: pd.DataFrame, o2a: Dict[str, str]) -> plt.Figure:
    miss = df.isna().mean().sort_values(ascending=False)
    fig = plt.figure(figsize=(6, 3.5))
    plt.bar([_alias_of(c, o2a) for c in miss.index], miss.values * 100)
    plt.ylabel("% faltantes")
    plt.xticks(rotation=45, ha="right")
    plt.title("Faltantes por coluna")
    plt.tight_layout()
    return fig

def _plot_corr(df: pd.DataFrame, o2a: Dict[str, str]) -> plt.Figure:
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 2:
        fig = plt.figure(figsize=(4, 3))
        plt.text(0.5, 0.5, "Correlação indisponível\n(< 2 variáveis numéricas)",
                 ha="center", va="center")
        plt.axis("off")
        return fig
    corr = num.corr(numeric_only=True)
    fig = plt.figure(figsize=(6, 4.5))
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    ticks = range(len(corr.columns))
    plt.xticks(ticks, [_alias_of(c, o2a) for c in corr.columns], rotation=45, ha="right")
    plt.yticks(ticks, [_alias_of(c, o2a) for c in corr.columns])
    plt.title("Mapa de Correlação (numéricas)")
    plt.tight_layout()
    return fig

def _plot_top_features_bar(odds_df: pd.DataFrame, topn: int = 10) -> plt.Figure:
    top = odds_df.copy()
    top["|coef|"] = top["coef"].abs()
    top = top.sort_values("|coef|", ascending=False).head(topn).iloc[::-1]
    fig = plt.figure(figsize=(6, 4.5))
    plt.barh(top["variavel"], top["|coef|"])
    plt.xlabel("|coeficiente|")
    plt.ylabel("variável (pós-encoding)")
    plt.title(f"Top {topn} variáveis por |coef|")
    plt.tight_layout()
    return fig

# ---- Log-odds por decis (linearidade do logit) ----
def _plot_logodds_deciles(df: pd.DataFrame, feature: str, target: str, o2a: Dict[str, str]) -> plt.Figure:
    """Binna em decis, calcula p=mean(y==1) e logit=log(p/(1-p)) por faixa."""
    s = df[feature]
    y = df[target]
    # remover NaNs
    m = s.notna() & y.notna()
    s = s[m]; y = y[m]
    # precisa de variância
    if s.nunique(dropna=True) < 3:
        fig = plt.figure(figsize=(5.5, 3.5))
        plt.text(0.5, 0.5, f"'{_alias_of(feature, o2a)}' sem variação suficiente",
                 ha="center", va="center")
        plt.axis("off")
        return fig
    # decis (quantis)
    try:
        bins = pd.qcut(s, q=10, duplicates="drop")
    except Exception:
        bins = pd.qcut(s.rank(method="first"), q=10)  # fallback
    dfb = pd.DataFrame({"bin": bins, "y": y})
    g = dfb.groupby("bin")["y"].mean().reset_index()
    # corrige extremos 0/1
    eps = 1e-6
    p = g["y"].clip(eps, 1 - eps).values
    logit = np.log(p / (1 - p))
    # eixo x como centro do bin (média)
    centers = df.groupby(bins)["bin"].apply(lambda x: x) if False else None
    # usa a média do valor em cada bin para o eixo x
    x_cent = pd.DataFrame({"s": s, "bin": bins}).groupby("bin")["s"].mean().values

    fig = plt.figure(figsize=(6, 4))
    plt.plot(x_cent, logit, marker="o", linestyle="-", label="log-odds por decis")
    # tendência linear
    if len(x_cent) >= 2:
        coeffs = np.polyfit(x_cent, logit, deg=1)
        xr = np.linspace(np.min(x_cent), np.max(x_cent), 100)
        plt.plot(xr, coeffs[0] * xr + coeffs[1], linestyle="--", label="tendência linear")
    plt.xlabel(_alias_of(feature, o2a))
    plt.ylabel("log-odds")
    plt.title(f"Linearidade do logit — {_alias_of(feature, o2a)}")
    plt.legend()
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
    if df_num.empty or df_num.shape[1] < 2:
        return None
    X = sm.add_constant(df_num)
    out = []
    for i in range(1, X.shape[1]):
        out.append({"variavel": X.columns[i], "VIF": float(variance_inflation_factor(X.values, i))})
    return pd.DataFrame(out).sort_values("VIF", ascending=False)

def detect_churn_preset(df: pd.DataFrame) -> Optional[Tuple[str, List[str]]]:
    cols_lower = {c.lower() for c in df.columns}
    if "exited" in cols_lower:
        target = [c for c in df.columns if c.lower() == "exited"][0]
        feats = [c for c in df.columns if c.lower() not in KNOWN_ID_COLS and c.lower() != "exited"]
        return target, feats
    return None

# ================================================================
# Bloco 3/5 — EDA & Treino (com aliases)
# ================================================================
@dataclass
class EDAResult:
    info_html: str
    target_plot: Optional[plt.Figure]
    miss_plot: Optional[plt.Figure]
    corr_plot: Optional[plt.Figure]
    head_html: str

def run_eda(df: pd.DataFrame, target_col: str, o2a: Dict[str, str]) -> EDAResult:
    assert target_col in df.columns, "Coluna alvo não encontrada no dataset."
    y = df[target_col]
    n_rows, n_cols = df.shape
    miss_pct = 100 * df.isna().mean().mean()
    vc = y.value_counts()
    bal = (vc.min() / vc.max()) if not vc.empty else np.nan
    info_html = f"""
    <div class="eda-cards">
      <div class="eda-card"><div class="big">{n_rows:,}</div><div class="lbl">Linhas</div></div>
      <div class="eda-card"><div class="big">{n_cols}</div><div class="lbl">Colunas</div></div>
      <div class="eda-card"><div class="big">{bal:.3f}</div><div class="lbl">Balanceamento (min/max)</div></div>
    </div>
    <div class="eda-cards">
      <div class="eda-card"><div class="big">{miss_pct:.2f}%</div><div class="lbl">% faltantes (média)</div></div>
      <div class="eda-card"><div class="big">{_alias_of(target_col, o2a)}</div><div class="lbl">Alvo</div></div>
      <div class="eda-card"><div class="big">{y.nunique()}</div><div class="lbl">Classes do Alvo</div></div>
    </div>
    """
    target_plot = _plot_target_balance(y, _alias_of(target_col, o2a))
    miss_plot = _plot_missing(df, o2a)
    corr_plot = _plot_corr(df, o2a)
    head = df.head(10).rename(columns=o2a)
    return EDAResult(info_html, target_plot, miss_plot, corr_plot, head.to_html(index=False))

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

def train_and_evaluate(df: pd.DataFrame, cfg: TrainConfig, o2a: Dict[str, str]) -> TrainResult:
    drop_cols = [c for c in df.columns if c.lower() in KNOWN_ID_COLS]
    df = df.drop(columns=drop_cols)

    assert cfg.target in df.columns, "Coluna alvo inválida."
    cols = list(set([cfg.target] + cfg.features))
    data = df[cols].dropna()

    y = data[cfg.target]
    X = data.drop(columns=[cfg.target])

    num_cols, cat_cols = _numeric_categorical_cols(data, cfg.target)
    vif_html = None
    if num_cols:
        vif_df = _compute_vif(data[num_cols])
        if vif_df is not None:
            vif_df = vif_df.rename(columns={"variavel": "variável"})
            vif_df["variável"] = vif_df["variável"].map(lambda s: _alias_of(s, o2a))
            vif_html = vif_df.to_html(index=False)

    numeric_transformer = Pipeline([("scaler", StandardScaler())])
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    pre = ColumnTransformer(
        [("num", numeric_transformer, num_cols),
         ("cat", categorical_transformer, cat_cols)],
        remainder="drop"
    )

    logreg = LogisticRegression(
        penalty=cfg.penalty, C=cfg.C, max_iter=cfg.max_iter, solver="saga", random_state=RANDOM_SEED
    )

    steps = [("pre", pre)]
    if cfg.use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_SEED)))
    steps.append(("clf", logreg))
    pipe = ImbPipeline(steps)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.test_size, random_state=RANDOM_SEED, stratify=y)
    pipe.fit(Xtr, ytr)

    y_proba = pipe.predict_proba(Xte)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = _confusion_metrics(yte.values, y_pred)
    metrics["auc"] = roc_auc_score(yte, y_proba)

    tn, fp, fn, tp = confusion_matrix(yte, y_pred).ravel()
    cm_df = pd.DataFrame([[tn, fp], [fn, tp]], columns=["Pred 0", "Pred 1"], index=["Real 0", "Real 1"])
    cm_html = cm_df.to_html()

    roc_fig = _plot_roc(yte.values, y_proba)
    pr_fig  = _plot_pr(yte.values, y_proba)

    # ----- Nomes pós-encoding e Odds Ratio (usar originais no OHE) -----
    feat_names = []
    if num_cols:
        feat_names += [f"num__{_alias_of(c, o2a)}" for c in num_cols]
    if cat_cols:
        ohe: OneHotEncoder = pipe.named_steps["pre"].named_transformers_["cat"]
        onames = list(ohe.get_feature_names_out(cat_cols))  # usa nomes ORIGINAIS
        pretty = []
        for n in onames:
            base = n.split("_")[0]
            suffix = "_".join(n.split("_")[1:])
            pretty.append(f"cat__{_alias_of(base, o2a)}_{suffix}")
        feat_names += pretty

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

def format_metrics(m: Dict[str, float]) -> str:
    return "\n".join([
        f"AUC: {m.get('auc', float('nan')):.4f}",
        f"Acurácia: {m.get('acuracia', float('nan')):.4f}",
        f"Precisão: {m.get('precisao', float('nan')):.4f}",
        f"Sensibilidade (Recall): {m.get('sensibilidade', float('nan')):.4f}",
        f"Especificidade: {m.get('especificidade', float('nan')):.4f}",
        f"F1-score: {m.get('f1', float('nan')):.4f}",
    ])

# ---- Relatório HTML bonito ----
def make_report_summary_html(cfg: TrainConfig, tr: TrainResult, o2a: Dict[str, str]) -> str:
    # Top 10 da tabela de odds
    top_html = ""
    try:
        top = pd.read_html(tr.odds_table_html)[0].copy()
        top["|coef|"] = top["coef"].abs()
        top = top.sort_values("|coef|", ascending=False).head(10)
        top_html = top.to_html(index=False)
    except Exception:
        top_html = "<i>(Falha ao gerar tabela TOP 10.)</i>"

    feats_str = ", ".join([_alias_of(x, o2a) for x in cfg.features])

    return f"""
    <h2 style="margin-top:0">Relatório — Regressão Logística (Churn)</h2>
    <h3>Configuração</h3>
    <ul>
      <li><b>Alvo:</b> {_alias_of(cfg.target, o2a)}</li>
      <li><b>Features ({len(cfg.features)}):</b> {feats_str}</li>
      <li><b>Penalidade:</b> {cfg.penalty} | <b>C:</b> {cfg.C} | <b>SMOTE:</b> {cfg.use_smote} | <b>Test size:</b> {cfg.test_size}</li>
    </ul>

    <h3>Métricas</h3>
    <div class="metrics-grid">
      <div class="metric-card"><div class="big">{tr.metrics.get('auc', float('nan')):.3f}</div><div class="lbl">AUC</div></div>
      <div class="metric-card"><div class="big">{tr.metrics.get('acuracia', float('nan')):.3f}</div><div class="lbl">Acurácia</div></div>
      <div class="metric-card"><div class="big">{tr.metrics.get('precisao', float('nan')):.3f}</div><div class="lbl">Precisão</div></div>
      <div class="metric-card"><div class="big">{tr.metrics.get('sensibilidade', float('nan')):.3f}</div><div class="lbl">Recall</div></div>
      <div class="metric-card"><div class="big">{tr.metrics.get('especificidade', float('nan')):.3f}</div><div class="lbl">Especificidade</div></div>
      <div class="metric-card"><div class="big">{tr.metrics.get('f1', float('nan')):.3f}</div><div class="lbl">F1-score</div></div>
    </div>

    <h3>Interpretação (Coeficientes & Odds Ratio)</h3>
    <p>Coeficientes positivos aumentam o log-odds de churn (OR &gt; 1); negativos reduzem (OR &lt; 1).
    Abaixo, as 10 variáveis com maior |coef|:</p>
    {top_html}

    <h3>Checklist — Itens da Tarefa 5</h3>
    <ul>
      <li><b>(a) Regressão Logística + interpretação:</b> OK</li>
      <li><b>(b) Pressupostos:</b> desbalanceamento (gráfico + SMOTE), VIF (multicolinearidade) e <i>linearidade do logit</i> (gráfico de log-odds por decis na aba Dados & EDA).</li>
      <li><b>(c) Importância:</b> ranking por |coef| + tabela de OR (Top 10).</li>
      <li><b>(d) Avaliação:</b> AUC/ROC, Precisão, Recall, Especificidade, F1, Matriz de confusão e Curva PR.</li>
    </ul>

    <h4>Observação</h4>
    <p>Se a linearidade do logit em alguma contínua estiver pobre, considerar <b>splines</b>,
    <b>transformações</b> ou <b>binning supervisionado</b>.</p>
    """

# ================================================================
# Bloco 4/5 — Interface (Gradio)
# ================================================================
with gr.Blocks(css=CUSTOM_CSS, title="PPCA Tarefa 5 — Churn (Logística)") as demo:
    # Logos + Cabeçalho
    with gr.Column():
        if os.path.exists(ASSETS["top_logo"]):
            gr.Image(value=ASSETS["top_logo"], show_download_button=False, interactive=False, label="", height=140)
        if os.path.exists(ASSETS["ppca_logo"]):
            gr.Image(value=ASSETS["ppca_logo"], show_download_button=False, interactive=False, label="", height=60)
        gr.Markdown(HEADER_MD)

    # ------------ DADOS & EDA ------------
    with gr.Tab("📥 Dados & EDA"):
        with gr.Row():
            in_file = gr.File(label="CSV de entrada", file_types=[".csv"], file_count="single")
        with gr.Row():
            load_btn = gr.Button("Carregar & Detectar Colunas")
            load_sample_btn = gr.Button("Carregar dataset de exemplo")
            update_all_btn = gr.Button("🔄 Atualizar Tudo (EDA + Modelo)")
            clear_btn = gr.Button("🧹 Limpar")
        with gr.Row():
            cols_out = gr.JSON(label="Dicionário de Colunas (origem → apelido)")
        with gr.Row():
            target_dd = gr.Dropdown(label="Coluna Alvo (binária)", choices=[], multiselect=False)
        with gr.Row():
            feats_dd = gr.Dropdown(label="Features (X)", choices=[], multiselect=True)

        with gr.Row():
            eda_info_html = gr.HTML(label="Resumo EDA (cartões)")
        with gr.Row():
            eda_plot = gr.Plot(label="Distribuição do Alvo")
            miss_plot = gr.Plot(label="Faltantes (%) por coluna")
        with gr.Row():
            corr_plot = gr.Plot(label="Mapa de Correlação (numéricas)")

        with gr.Accordion("📈 Linearidade do logit (log-odds por decis)", open=False):
            with gr.Row():
                numvar_dd = gr.Dropdown(label="Variável numérica", choices=[], multiselect=False)
                gen_all_btn = gr.Button("Gerar todos (stack)")
            with gr.Row():
                logodds_plot = gr.Plot(label="Log-odds por decis (selecionada)")
            with gr.Row():
                logodds_all_plot = gr.Plot(label="Todas as numéricas (stack)")

        with gr.Row():
            head_html = gr.HTML(label="Prévia do Dataset (10 primeiras linhas)")

    # ------------ TREINO & AVALIAÇÃO ------------
    with gr.Tab("⚙️ Treino & Avaliação"):
        with gr.Row():
            penalty = gr.Radio(["l1", "l2"], value="l2", label="Penalidade")
            C = gr.Slider(0.01, 5.0, value=1.0, step=0.01, label="C (inverso da regularização)")
            test_size = gr.Slider(0.1, 0.4, value=0.25, step=0.05, label="Proporção de teste")
            smote_chk = gr.Checkbox(value=False, label="Aplicar SMOTE (balancear classes)")
        with gr.Row():
            train_btn = gr.Button("Treinar Modelo")
            refresh_btn = gr.Button("🔄 Atualizar Métricas & Gráficos")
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
            report_html = gr.HTML(label="Relatório (HTML)")
        with gr.Row():
            download_btn = gr.Button("⬇️ Baixar Relatório (HTML)")
            download_file = gr.File(label="Arquivo", visible=False)

    # ---- Estado ----
    state_df = gr.State(None)
    state_o2a = gr.State({})
    state_a2o = gr.State({})

    # ---- Callbacks ----
    def _num_choices(df, target, o2a):
        """lista de aliases para variáveis numéricas (exceto alvo)"""
        if df is None or target not in df.columns:
            return []
        cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target]
        return [_alias_of(c, o2a) for c in cols]

    def cb_load(file_obj):
        if file_obj is None:
            raise gr.Error("Envie um CSV.")
        df = pd.read_csv(file_obj.name)
        o2a, a2o = _build_alias_maps(list(df.columns))
        preset = detect_churn_preset(df)
        if preset:
            target, feats = preset
            tgt = gr.update(choices=_apply_alias_list(list(df.columns), o2a), value=_alias_of(target, o2a))
            feat = gr.update(choices=_apply_alias_list([c for c in df.columns if c != target], o2a),
                             value=_apply_alias_list(feats, o2a))
        else:
            target = list(df.columns)[-1]
            tgt = gr.update(choices=_apply_alias_list(list(df.columns), o2a), value=_alias_of(target, o2a))
            feat = gr.update(choices=_apply_alias_list([c for c in df.columns if c != target], o2a))
        dic = {c: o2a[c] for c in df.columns}
        # atualiza dropdown de linearidade
        num_choices = _num_choices(df, target, o2a)
        first_num = num_choices[0] if num_choices else None
        return df, o2a, a2o, dic, tgt, feat, gr.update(choices=num_choices, value=first_num)

    def cb_load_sample():
        path = "data/Churn_Modelling.csv"
        if not os.path.exists(path):
            raise gr.Error("Arquivo de exemplo não encontrado em data/Churn_Modelling.csv")
        df = pd.read_csv(path)
        o2a, a2o = _build_alias_maps(list(df.columns))
        preset = detect_churn_preset(df)
        if preset:
            target, feats = preset
            tgt = gr.update(choices=_apply_alias_list(list(df.columns), o2a), value=_alias_of(target, o2a))
            feat = gr.update(choices=_apply_alias_list([c for c in df.columns if c != target], o2a),
                             value=_apply_alias_list(feats, o2a))
        else:
            target = list(df.columns)[-1]
            tgt = gr.update(choices=_apply_alias_list(list(df.columns), o2a), value=_alias_of(target, o2a))
            feat = gr.update(choices=_apply_alias_list([c for c in df.columns if c != target], o2a))
        dic = {c: o2a[c] for c in df.columns}
        num_choices = _num_choices(df, target, o2a)
        first_num = num_choices[0] if num_choices else None
        return df, o2a, a2o, dic, tgt, feat, gr.update(choices=num_choices, value=first_num)

    def cb_eda(df, o2a, a2o, target_alias):
        if df is None:
            raise gr.Error("Carregue o dataset primeiro.")
        if not target_alias:
            raise gr.Error("Selecione a coluna alvo.")
        target = _orig_of(target_alias, a2o)
        res = run_eda(df.copy(), target, o2a)
        return res.info_html, res.target_plot, res.miss_plot, res.corr_plot, res.head_html

    def cb_logodds_single(df, o2a, a2o, target_alias, var_alias):
        if df is None or not target_alias or not var_alias:
            return None
        target = _orig_of(target_alias, a2o)
        var = _orig_of(var_alias, a2o)
        return _plot_logodds_deciles(df, var, target, o2a)

    def cb_logodds_all(df, o2a, a2o, target_alias):
        if df is None or not target_alias:
            return None
        target = _orig_of(target_alias, a2o)
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target]
        if not num_cols:
            return None
        # figura alta com subplots empilhados
        n = len(num_cols)
        fig = plt.figure(figsize=(7, max(2.5 * n, 3)))
        for i, c in enumerate(num_cols, 1):
            ax = fig.add_subplot(n, 1, i)
            # monta dados de log-odds por decis
            s = df[c]; y = df[target]
            m = s.notna() & y.notna()
            s = s[m]; y = y[m]
            if s.nunique(dropna=True) < 3:
                ax.text(0.5, 0.5, f"'{_alias_of(c, o2a)}' sem variação",
                        ha="center", va="center")
                ax.axis("off"); continue
            try:
                bins = pd.qcut(s, q=10, duplicates="drop")
            except Exception:
                bins = pd.qcut(s.rank(method="first"), q=10)
            g = pd.DataFrame({"bin": bins, "y": y}).groupby("bin")["y"].mean().reset_index()
            eps = 1e-6
            p = g["y"].clip(eps, 1 - eps).values
            logit = np.log(p / (1 - p))
            x_cent = pd.DataFrame({"s": s, "bin": bins}).groupby("bin")["s"].mean().values
            ax.plot(x_cent, logit, marker="o", linestyle="-")
            if len(x_cent) >= 2:
                coeffs = np.polyfit(x_cent, logit, deg=1)
                xr = np.linspace(np.min(x_cent), np.max(x_cent), 100)
                ax.plot(xr, coeffs[0] * xr + coeffs[1], linestyle="--")
            ax.set_ylabel("log-odds")
            ax.set_xlabel(_alias_of(c, o2a))
            ax.set_title(f"Log-odds por decis — {_alias_of(c, o2a)}")
        fig.tight_layout()
        return fig

    def cb_train(df, o2a, a2o, target_alias, feats_alias, penalty, C, test_size, use_smote):
        if df is None:
            raise gr.Error("Carregue o dataset primeiro.")
        if not target_alias or not feats_alias:
            raise gr.Error("Selecione alvo e pelo menos uma feature.")
        target = _orig_of(target_alias, a2o)
        feats = [_orig_of(f, a2o) for f in feats_alias]
        cfg = TrainConfig(target=target, features=feats, penalty=penalty, C=float(C),
                          test_size=float(test_size), use_smote=bool(use_smote))
        tr = train_and_evaluate(df.copy(), cfg, o2a)
        return (
            tr.metrics_grid_html, tr.roc_fig, tr.pr_fig, tr.cmatrix_html, tr.topfeat_fig,
            tr.vif_html if tr.vif_html is not None else "<i>(Sem VIF — não há variáveis numéricas suficientes.)</i>",
            tr.odds_table_html, format_metrics(tr.metrics), make_report_summary_html(cfg, tr, o2a),
        )

    # Bind
    load_btn.click(cb_load, inputs=[in_file],
                   outputs=[state_df, state_o2a, state_a2o, cols_out, target_dd, feats_dd, numvar_dd])
    load_sample_btn.click(cb_load_sample, inputs=[],
                          outputs=[state_df, state_o2a, state_a2o, cols_out, target_dd, feats_dd, numvar_dd])

    # EDA
    def cb_update_all(df, o2a, a2o, target_alias, feats_alias, penalty, C, test_size, use_smote, var_alias):
        # EDA
        info, tplot, mplot, cplot, head = cb_eda(df, o2a, a2o, target_alias)
        # Log-odds single (se houver)
        single_fig = cb_logodds_single(df, o2a, a2o, target_alias, var_alias)
        # Treino
        (mgrid, roc, pr, cm, topfeat, vif, odds, mtxt, rep) = cb_train(
            df, o2a, a2o, target_alias, feats_alias, penalty, C, test_size, use_smote
        )
        return info, tplot, mplot, cplot, single_fig, head, mgrid, roc, pr, cm, topfeat, vif, odds, mtxt, rep

    update_all_btn.click(
        cb_update_all,
        inputs=[state_df, state_o2a, state_a2o, target_dd, feats_dd, penalty, C, test_size, smote_chk, numvar_dd],
        outputs=[eda_info_html, eda_plot, miss_plot, corr_plot, logodds_plot, head_html,
                 metrics_grid_html, roc_plot, pr_plot, cm_html, topfeat_plot, vif_html, odds_html, metrics_box, report_html]
    )

    # Log-odds (single e all)
    numvar_dd.change(cb_logodds_single,
        inputs=[state_df, state_o2a, state_a2o, target_dd, numvar_dd],
        outputs=[logodds_plot]
    )
    gen_all_btn.click(cb_logodds_all,
        inputs=[state_df, state_o2a, state_a2o, target_dd],
        outputs=[logodds_all_plot]
    )

    # Treino
    train_btn.click(cb_train,
        inputs=[state_df, state_o2a, state_a2o, target_dd, feats_dd, penalty, C, test_size, smote_chk],
        outputs=[metrics_grid_html, roc_plot, pr_plot, cm_html, topfeat_plot, vif_html, odds_html, metrics_box, report_html]
    )

    refresh_btn.click(cb_train,
        inputs=[state_df, state_o2a, state_a2o, target_dd, feats_dd, penalty, C, test_size, smote_chk],
        outputs=[metrics_grid_html, roc_plot, pr_plot, cm_html, topfeat_plot, vif_html, odds_html, metrics_box, report_html]
    )

    # Download do relatório (HTML)
    def cb_export_report(html_str):
        path = "relatorio_churn.html"
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Relatório Churn</title></head><body>{html_str}</body></html>")
        return gr.update(visible=True), path

    download_btn.click(cb_export_report, inputs=[report_html], outputs=[download_file, download_file])

    def cb_clear():
        return (None, {}, {}, {},  # states e cols_out
                gr.update(choices=[], value=None), gr.update(choices=[], value=[]), gr.update(choices=[], value=None),
                "", None, None, None, None,  # EDA resumos + logodds single
                "",  # head
                "", None, None, "", None, "", "", ""  # Train/Report
                )
    clear_btn.click(cb_clear, inputs=[], outputs=[
        state_df, state_o2a, state_a2o, cols_out, target_dd, feats_dd, numvar_dd,
        eda_info_html, eda_plot, miss_plot, corr_plot, logodds_plot,
        head_html, metrics_grid_html, roc_plot, pr_plot, cm_html, topfeat_plot,
        vif_html, odds_html, metrics_box, report_html
    ])

    # Rodapé
    gr.Markdown(FOOTER_MD)

    # ---- Auto-load ao iniciar (protegido) ----
    def cb_autoload():
        path = "data/Churn_Modelling.csv"
        if not os.path.exists(path):
            return (None, {}, {}, {}, gr.update(choices=[]), gr.update(choices=[]), gr.update(choices=[], value=None),
                    "", None, None, None, None, "",
                    "", None, None, "", None, "", "", "")
        df = pd.read_csv(path)
        o2a, a2o = _build_alias_maps(list(df.columns))
        dic = {c: o2a[c] for c in df.columns}
        preset = detect_churn_preset(df)
        if preset is None:
            return (df, o2a, a2o, dic,
                    gr.update(choices=_apply_alias_list(list(df.columns), o2a)),
                    gr.update(choices=_apply_alias_list(list(df.columns), o2a)),
                    gr.update(choices=_num_choices(df, list(df.columns)[-1], o2a)),
                    "", None, None, None, None, "",
                    "", None, None, "", None, "", "", "")
        target, feats = preset
        eda = run_eda(df.copy(), target, o2a)
        # Dropdown de numéricas
        num_choices = _num_choices(df, target, o2a)
        first_num = num_choices[0] if num_choices else None
        # Log-odds single inicial
        single_fig = _plot_logodds_deciles(df, _orig_of(first_num, {v:k for k,v in o2a.items()}) if first_num else target, target, o2a) if first_num else None
        try:
            cfg = TrainConfig(target=target, features=feats)
            tr  = train_and_evaluate(df.copy(), cfg, o2a)
            met_grid, roc_fig, pr_fig, cm_html, top_fig = tr.metrics_grid_html, tr.roc_fig, tr.pr_fig, tr.cmatrix_html, tr.topfeat_fig
            vif_html = tr.vif_html if tr.vif_html is not None else "<i>(Sem VIF — não há variáveis numéricas suficientes.)</i>"
            odds_html = tr.odds_table_html
            met_text  = format_metrics(tr.metrics)
            report    = make_report_summary_html(cfg, tr, o2a)
        except Exception:
            met_grid, roc_fig, pr_fig, cm_html, top_fig = "", None, None, "", None
            vif_html, odds_html, met_text, report = "", "", "", ""
        return (
            df, o2a, a2o, dic,
            gr.update(choices=_apply_alias_list(list(df.columns), o2a), value=_alias_of(target, o2a)),
            gr.update(choices=_apply_alias_list([c for c in df.columns if c != target], o2a),
                      value=_apply_alias_list(feats, o2a)),
            gr.update(choices=num_choices, value=first_num),
            eda.info_html, eda.target_plot, eda.miss_plot, eda.corr_plot, single_fig, eda.head_html,
            met_grid, roc_fig, pr_fig, cm_html, top_fig, vif_html, odds_html, met_text, report
        )

    demo.load(
        cb_autoload,
        inputs=None,
        outputs=[state_df, state_o2a, state_a2o, cols_out, target_dd, feats_dd, numvar_dd,
                 eda_info_html, eda_plot, miss_plot, corr_plot, logodds_plot, head_html,
                 metrics_grid_html, roc_plot, pr_plot, cm_html, topfeat_plot,
                 vif_html, odds_html, metrics_box, report_html]
    )

# ================================================================
# Bloco 5/5 — Execução no HF Spaces
# ================================================================
if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
