"""Interfaz Streamlit: clasificación de prendas, similitud textual y analítica del notebook."""
from pathlib import Path
import json
import re
import unicodedata

import altair as alt
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from src.pipeline import transform_text

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# Paleta editorial clara (sincronizada con ACA1_HM_Modelado_Comparativo.ipynb)
HM_RED = "#C8102E"
ACCENT_BLUE = "#2563EB"
ACCENT_TEAL = "#0D9488"
ACCENT_AMBER = "#D97706"
ACCENT_VIOLET = "#7C3AED"
PALETTE = [HM_RED, ACCENT_BLUE, ACCENT_TEAL, ACCENT_AMBER, ACCENT_VIOLET, "#64748B", "#DB2777", "#059669"]

st.set_page_config(
    page_title="H&M | Inteligencia de Catálogo",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- ESTILOS PERSONALIZADOS (TEMA CLARO / EDITORIAL) ---
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8F9FB;
            color: #1F2937;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E5E7EB;
        }
        .hero-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #FDF2F4 100%);
            border: 1px solid #F3DCE0;
            border-radius: 16px;
            padding: 1.5rem 2rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03);
        }
        .hero-badge {
            display: inline-block;
            background-color: #FCE7EA;
            color: #A61C3C;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
            letter-spacing: 0.04em;
        }
        .hero-title {
            font-size: 1.95rem;
            font-weight: 700;
            color: #111827;
            margin: 0;
        }
        .hero-subtitle {
            color: #4B5563;
            font-size: 0.96rem;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-top: 3px solid #C8102E;
            border-radius: 12px;
            padding: 0.95rem 1.2rem;
            box-shadow: 0 1px 6px rgba(0, 0, 0, 0.025);
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #6B7280;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.18rem;
        }
        .kpi-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #111827;
            margin: 0;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #6B7280;
            margin-top: 0.15rem;
        }
        .result-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-left: 5px solid #C8102E;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-top: 0.85rem;
            margin-bottom: 0.95rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
        }
        .result-label {
            font-size: 0.8rem;
            color: #6B7280;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.18rem;
        }
        .result-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #111827;
            margin: 0;
        }
        .status-pill-ok {
            display: inline-block;
            background-color: #E6F7F5;
            color: #0F766E;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin: 0.12rem 0.15rem 0.12rem 0;
        }
        .status-pill-warn {
            display: inline-block;
            background-color: #FEF3C7;
            color: #92400E;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin: 0.12rem 0.15rem 0.12rem 0;
        }
        div.stFormSubmitButton > button[kind="primary"] {
            background-color: #C8102E;
            border-color: #C8102E;
            color: #FFFFFF;
            border-radius: 10px;
            padding: 0.58rem 1.4rem;
            font-weight: 600;
        }
        div.stFormSubmitButton > button[kind="primary"]:hover {
            background-color: #A00D25;
            border-color: #A00D25;
        }
        [data-testid="stForm"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 14px;
            padding: 1.4rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
        }
        button[data-baseweb="tab"] {
            font-weight: 600;
            color: #4B5563;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #C8102E;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- FUNCIONES AUXILIARES Y CACHÉ ---
def style_altair(chart):
    return (
        chart.configure(background="#FFFFFF", font="sans-serif")
        .configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure_axis(
            labelColor="#374151",
            titleColor="#111827",
            gridColor="#E5E7EB",
            domainColor="#D1D5DB",
            tickColor="#D1D5DB",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor="#374151",
            titleColor="#111827",
            labelFontSize=11,
        )
        .configure_title(
            color="#111827",
            fontSize=14,
            anchor="start",
        )
    )


def safe_slug(text):
    norm = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9]+", "_", norm).strip("_").lower() or "modelo"


def fmt_mean(val):
    return f"{float(val):.2f}" if val is not None else "N/D"


def render_kpi(label, value, sub="", color="#C8102E"):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {color};">
            <div class="kpi-label">{label}</div>
            <p class="kpi-value">{value}</p>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_bundle():
    return joblib.load(ARTIFACTS_DIR / "models.joblib")


@st.cache_resource
def get_projector_2d():
    p = ARTIFACTS_DIR / "projector_2d.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_data
def get_catalog():
    return pd.read_csv(
        ARTIFACTS_DIR / "catalogo_demo.csv",
        dtype={"article_id": str},
        encoding="utf-8-sig",
    ).fillna("")


@st.cache_data
def get_class_embeddings(garment_group, _vectorizer, _reducer):
    cat = get_catalog()
    cands = cat[cat["garment_group_name"] == garment_group].head(3000).copy().reset_index(drop=True)
    if cands.empty:
        return cands, None
    if "text" in cands.columns and cands["text"].astype(str).str.strip().any():
        texts = cands["text"].astype(str).tolist()
    else:
        texts = (
            cands["prod_name"].astype(str)
            + " "
            + cands.get("colour_group_name", pd.Series("", index=cands.index)).astype(str)
            + " "
            + cands.get("graphical_appearance_name", pd.Series("", index=cands.index)).astype(str)
        ).tolist()
    emb = transform_text(texts, _vectorizer, _reducer)
    return cands, emb


@st.cache_data
def load_json_opt(path_str):
    p = Path(path_str)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_csv_opt(path_str):
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_csv(p, encoding="utf-8-sig")


@st.cache_data
def load_class_reports_fallback():
    resumen_path = REPORTS_DIR / "resumen_clases.csv"
    if resumen_path.exists():
        return pd.read_csv(resumen_path, encoding="utf-8-sig")

    rows = []
    for path in sorted(REPORTS_DIR.glob("clases_*.csv")):
        raw = pd.read_csv(path, encoding="utf-8-sig")
        raw.columns = [str(c).strip() for c in raw.columns]
        lower_map = {c.lower(): c for c in raw.columns}
        cls_col = next(
            (lower_map[c] for c in ["clase", "garment_group_name", "categoria", "label", "index", "unnamed: 0"] if c in lower_map),
            raw.columns[0],
        )
        c_f1 = next((lower_map[c] for c in ["f1-score", "f1_score", "f1", "f1_macro"] if c in lower_map), None)
        c_prec = next((lower_map[c] for c in ["precision", "precision_macro"] if c in lower_map), None)
        c_rec = next((lower_map[c] for c in ["recall", "recall_macro"] if c in lower_map), None)
        c_sup = next((lower_map[c] for c in ["support", "soporte", "n", "count"] if c in lower_map), None)
        if c_f1 is None:
            continue
        model_label = path.stem.replace("clases_", "", 1)
        for _, r in raw.iterrows():
            cls_name = str(r[cls_col]).strip()
            if cls_name.lower() in {"accuracy", "macro avg", "weighted avg", "micro avg", ""}:
                continue
            rows.append({
                "modelo": model_label,
                "clase": cls_name,
                "precision": float(r[c_prec]) if c_prec and pd.notna(r[c_prec]) else np.nan,
                "recall": float(r[c_rec]) if c_rec and pd.notna(r[c_rec]) else np.nan,
                "f1_score": float(r[c_f1]) if pd.notna(r[c_f1]) else np.nan,
                "support": int(round(float(r[c_sup]))) if c_sup and pd.notna(r[c_sup]) else 0,
                "fuente": path.name,
            })
    return pd.DataFrame(rows) if rows else None


def pick_split_label(unique_splits, candidates):
    for c in unique_splits:
        if str(c).strip().lower() in candidates:
            return c
    return None


def set_example(name, desc, color, appearance, colors_list, apps_list):
    st.session_state["inp_name"] = name
    st.session_state["inp_desc"] = desc
    if color in colors_list:
        st.session_state["inp_color"] = color
    if appearance in apps_list:
        st.session_state["inp_app"] = appearance


# --- VALIDACIÓN INICIAL ---
if not (ARTIFACTS_DIR / "models.joblib").exists():
    st.error("Faltan modelos entrenados. Ejecuta primero `ACA1_HM_Modelado_Comparativo.ipynb` o `python -m src.train --data data/articles.csv`.")
    st.stop()

bundle = get_bundle()
catalog = get_catalog()
projector_2d = get_projector_2d()

metrics_df = load_csv_opt(str(REPORTS_DIR / "metricas.csv"))
eda_resumen = load_json_opt(str(REPORTS_DIR / "eda_resumen.json"))
diag_json = load_json_opt(str(REPORTS_DIR / "diagnostico_modelos.json"))
top_errores_df = load_csv_opt(str(REPORTS_DIR / "top_errores.csv"))
mapa_2d_df = load_csv_opt(str(REPORTS_DIR / "mapa_semantico_2d.csv"))
clases_df = load_class_reports_fallback()
fig_paths = sorted(FIG_DIR.glob("*.png")) if FIG_DIR.exists() else []

colors_options = sorted(catalog["colour_group_name"].unique().tolist())
apps_options = sorted(catalog["graphical_appearance_name"].unique().tolist())

st.session_state.setdefault("inp_name", "Cotton T-shirt")
st.session_state.setdefault("inp_desc", "Soft cotton short-sleeved T-shirt with round neckline.")
st.session_state.setdefault("inp_color", colors_options[0] if colors_options else "")
st.session_state.setdefault("inp_app", apps_options[0] if apps_options else "")
st.session_state.setdefault("last_prediction", None)

# --- BARRA LATERAL ---
with st.sidebar:
    st.markdown("### Configuración")
    model_names = list(bundle["models"].keys())
    winner_name = bundle["winner"]
    winner_idx = model_names.index(winner_name)
    model_name = st.selectbox(
        "Modelo predictivo",
        model_names,
        index=winner_idx,
        help="El modelo predeterminado fue seleccionado por F1 macro en validación.",
    )
    k = st.slider("Número de productos similares (k)", 3, 12, 5)
    same_color = st.checkbox("Filtrar similares por el mismo color", value=False)

    st.divider()
    st.markdown("### Resumen del catálogo")
    total_cat_display = eda_resumen["total_articulos"] if eda_resumen else len(catalog)
    st.metric("Artículos en catálogo total" if eda_resumen else "Prendas indexadas (demo)", f"{total_cat_display:,}")
    st.metric("Prendas en buscador demo", f"{len(catalog):,}")
    st.metric("Categorías objetivo", f"{catalog['garment_group_name'].nunique()}")

    st.divider()
    st.markdown("### Artefactos del notebook")
    checks = [
        ("metricas.csv", metrics_df is not None),
        ("eda_resumen.json", eda_resumen is not None),
        ("resumen_clases.csv", clases_df is not None and not clases_df.empty),
        ("diagnostico_modelos.json", diag_json is not None),
        ("mapa_semantico_2d.csv", mapa_2d_df is not None),
        (f"figuras ({len(fig_paths)})", len(fig_paths) > 0),
    ]
    pills = "".join(
        f'<span class="{"status-pill-ok" if ok else "status-pill-warn"}">{"✓" if ok else "○"} {lbl}</span>'
        for lbl, ok in checks
    )
    st.markdown(pills, unsafe_allow_html=True)
    if not all(ok for _, ok in checks):
        st.caption("Ejecuta `ACA1_HM_Modelado_Comparativo.ipynb` para habilitar todas las gráficas extendidas.")

    st.divider()
    st.caption(
        "ACA N° 1 · Clasificación de prendas y búsqueda por similitud textual. "
        "No es recomendación personalizada por cliente."
    )

# --- ENCABEZADO PRINCIPAL + KPIs SUPERIORES ---
st.markdown(
    """
    <div class="hero-card">
        <span class="hero-badge">ACA N° 1 · INTELIGENCIA DE CATÁLOGO DE MODA</span>
        <h1 class="hero-title">H&amp;M | Clasificación y Analítica del Catálogo</h1>
        <p class="hero-subtitle">
            Clasificación automática de familias de prendas, recuperación por similitud coseno y tablero integrado de EDA, métricas y diagnóstico del notebook.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

winner_f1_prueba = "N/D"
winner_acc_prueba = "N/D"
if metrics_df is not None and "conjunto" in metrics_df.columns:
    sp_test = pick_split_label(metrics_df["conjunto"].unique(), {"prueba", "test"})
    if sp_test:
        row_w = metrics_df[(metrics_df["conjunto"] == sp_test) & (metrics_df["modelo"] == winner_name)]
        if not row_w.empty:
            if "f1_macro" in row_w.columns:
                winner_f1_prueba = f"{float(row_w['f1_macro'].iloc[0]):.3f}"
            if "accuracy" in row_w.columns:
                winner_acc_prueba = f"{float(row_w['accuracy'].iloc[0]) * 100:.1f}%"

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Modelo ganador (validación)", winner_name, "Seleccionado sin tocar prueba", HM_RED)
with k2:
    render_kpi("F1 Macro en prueba", winner_f1_prueba, "Pondera todas las clases igual", ACCENT_BLUE)
with k3:
    render_kpi("Accuracy en prueba", winner_acc_prueba, "Aciertos globales en catálogo", ACCENT_TEAL)
with k4:
    n_art = f"{eda_resumen['total_articulos']:,}" if eda_resumen else f"{len(catalog):,}"
    n_sub = f"{eda_resumen['product_codes_unicos']:,} product_codes únicos" if eda_resumen else f"{catalog['garment_group_name'].nunique()} categorías demo"
    render_kpi("Alcance del catálogo", n_art, n_sub, ACCENT_VIOLET)

# --- PESTAÑAS PRINCIPALES ---
tab_clf, tab_comp, tab_diag, tab_eda, tab_gal, tab_biz = st.tabs([
    "Clasificador y Similares",
    "Comparativa de Modelos",
    "Diagnóstico y Errores",
    "EDA del Catálogo",
    "Galería del Notebook",
    "Multi-fuente y Negocio",
])

# =====================================================================
# TAB 1: CLASIFICADOR Y SIMILARES
# =====================================================================
with tab_clf:
    st.markdown("#### Describe la prenda o prueba un ejemplo rápido")
    ex_cols = st.columns([1, 1, 1, 3])
    with ex_cols[0]:
        st.button(
            "Camiseta algodón",
            on_click=set_example,
            args=(
                "Cotton T-shirt",
                "Soft cotton short-sleeved T-shirt with round neckline.",
                next((c for c in colors_options if "white" in c.lower()), colors_options[0]),
                next((a for a in apps_options if "solid" in a.lower()), apps_options[0]),
                colors_options,
                apps_options,
            ),
            use_container_width=True,
        )
    with ex_cols[1]:
        st.button(
            "Jean denim",
            on_click=set_example,
            args=(
                "Slim Fit Jeans",
                "Five-pocket stretch denim jeans with zip fly and straight leg.",
                next((c for c in colors_options if "blue" in c.lower()), colors_options[0]),
                next((a for a in apps_options if "denim" in a.lower()), apps_options[0]),
                colors_options,
                apps_options,
            ),
            use_container_width=True,
        )
    with ex_cols[2]:
        st.button(
            "Vestido estampado",
            on_click=set_example,
            args=(
                "Patterned Dress",
                "Knee-length woven dress with V-neck and floral print pattern.",
                next((c for c in colors_options if "black" in c.lower() or "red" in c.lower()), colors_options[0]),
                next((a for a in apps_options if "print" in a.lower() or "floral" in a.lower()), apps_options[0]),
                colors_options,
                apps_options,
            ),
            use_container_width=True,
        )

    with st.form("predict"):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            name = st.text_input("Nombre de la prenda", key="inp_name")
            color = st.selectbox("Color", colors_options, key="inp_color")
        with c2:
            desc = st.text_area("Descripción", height=108, key="inp_desc")
            appearance = st.selectbox("Patrón / apariencia", apps_options, key="inp_app")

        submitted = st.form_submit_button(
            "Predecir y buscar similares",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not (name.strip() or desc.strip()):
            st.warning("Ingresa un nombre o una descripción para continuar.")
        else:
            with st.spinner("Clasificando prenda y calculando similitud coseno..."):
                text = f"{name} {desc} color {color} patron {appearance}"
                x_vec = transform_text([text], bundle["vectorizer"], bundle["reducer"])
                model = bundle["models"][model_name]
                predicted = str(model.predict(x_vec)[0])

                probs_top = None
                top_prob = None
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(x_vec)[0]
                    top_prob = float(np.max(probs))
                    top_idx = np.argsort(probs)[::-1][:6]
                    probs_top = [
                        {"Categoría": str(model.classes_[i]), "Probabilidad": float(probs[i])}
                        for i in top_idx
                    ]

                query_xy = None
                if projector_2d is not None:
                    p_model = projector_2d["model"] if isinstance(projector_2d, dict) else projector_2d
                    is_pca = isinstance(projector_2d, dict) and projector_2d.get("type") == "PCA"
                    x_in = x_vec.toarray() if (is_pca and sparse.issparse(x_vec)) else x_vec
                    xy = p_model.transform(x_in)[0]
                    query_xy = (float(xy[0]), float(xy[1]))

                st.session_state["last_prediction"] = {
                    "name": name,
                    "color": color,
                    "appearance": appearance,
                    "model_name": model_name,
                    "predicted": predicted,
                    "top_prob": top_prob,
                    "probs_top": probs_top,
                    "x_vec": x_vec,
                    "query_xy": query_xy,
                }

    pred_state = st.session_state.get("last_prediction")
    if pred_state is not None:
        predicted = pred_state["predicted"]
        cands, emb = get_class_embeddings(predicted, bundle["vectorizer"], bundle["reducer"])
        result_df = pd.DataFrame()
        avg_sim = None
        filter_notice = None

        if not cands.empty and emb is not None:
            scores = cosine_similarity(pred_state["x_vec"], emb)[0]
            cands_work = cands.copy()
            cands_work["similitud_coseno"] = scores
            if same_color:
                filtered = cands_work[cands_work["colour_group_name"] == pred_state["color"]]
                if not filtered.empty:
                    cands_work = filtered
                else:
                    filter_notice = f"No hay artículos de color '{pred_state['color']}' dentro de '{predicted}'; se muestran los más similares sin filtro de color."
            result_df = cands_work.sort_values("similitud_coseno", ascending=False).head(k).copy()
            result_df["similitud_coseno"] = np.round(result_df["similitud_coseno"], 3)
            avg_sim = float(result_df["similitud_coseno"].mean())

        col_pred, col_conf, col_sim = st.columns([1.8, 1.1, 1.1])
        with col_pred:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Grupo de prenda predicho</div>
                    <p class="result-value">{predicted}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_conf:
            conf_txt = f"{pred_state['top_prob'] * 100:.1f}%" if pred_state["top_prob"] is not None else "N/D"
            border_c = ACCENT_TEAL if (pred_state["top_prob"] or 0) >= 0.6 else (ACCENT_AMBER if (pred_state["top_prob"] or 0) >= 0.4 else HM_RED)
            st.markdown(
                f"""
                <div class="result-card" style="border-left-color: {border_c};">
                    <div class="result-label">Confianza ({pred_state['model_name']})</div>
                    <p class="result-value">{conf_txt}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_sim:
            sim_txt = f"{avg_sim:.3f}" if avg_sim is not None else "N/D"
            st.markdown(
                f"""
                <div class="result-card" style="border-left-color: {ACCENT_BLUE};">
                    <div class="result-label">Similitud promedio Top-{k}</div>
                    <p class="result-value">{sim_txt}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if pred_state["top_prob"] is not None and pred_state["top_prob"] < 0.45:
            st.warning("Confianza estimada baja (< 45%). Conviene revisar manualmente la categoría o ampliar la descripción.")
        if filter_notice:
            st.info(filter_notice)

        st.markdown("##### Productos de catálogo similares")
        if result_df.empty:
            st.info("Sin productos de referencia en esta categoría.")
        else:
            cols_show = [c for c in ["article_id", "prod_name", "colour_group_name", "graphical_appearance_name", "garment_group_name", "similitud_coseno"] if c in result_df.columns]
            st.dataframe(
                result_df[cols_show],
                hide_index=True,
                use_container_width=True,
                column_config={
                    "article_id": "ID Artículo",
                    "prod_name": "Producto",
                    "colour_group_name": "Color",
                    "graphical_appearance_name": "Patrón",
                    "garment_group_name": "Grupo",
                    "similitud_coseno": st.column_config.ProgressColumn(
                        "Similitud",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.3f",
                    ),
                },
            )
            st.download_button(
                "Descargar similares en CSV (UTF-8)",
                data=result_df[cols_show].to_csv(index=False).encode("utf-8-sig"),
                file_name=f"similares_{safe_slug(pred_state['name'])}.csv",
                mime="text/csv",
            )

        c_prob, c_map = st.columns([1.0, 1.15], gap="large")
        with c_prob:
            st.markdown("##### Top probabilidades estimadas")
            if pred_state["probs_top"]:
                df_p = pd.DataFrame(pred_state["probs_top"])
                df_p["es_predicha"] = df_p["Categoría"] == predicted
                chart_p = (
                    alt.Chart(df_p)
                    .mark_bar(cornerRadiusEnd=6, size=24)
                    .encode(
                        x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                        y=alt.Y("Categoría:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.es_predicha,
                            alt.value(HM_RED),
                            alt.value("#94A3B8"),
                        ),
                        tooltip=["Categoría", alt.Tooltip("Probabilidad:Q", format=".2%")],
                    )
                    .properties(height=270)
                )
                st.altair_chart(style_altair(chart_p), use_container_width=True, theme=None)
            else:
                st.info("El modelo seleccionado no expone probabilidades estimadas (`predict_proba`).")

        with c_map:
            st.markdown("##### Ubicación en el mapa semántico 2D")
            if mapa_2d_df is not None and pred_state["query_xy"] is not None:
                top_cats = mapa_2d_df["garment_group_name"].value_counts().head(7).index.tolist()
                if predicted not in top_cats:
                    top_cats.append(predicted)
                map_plot = mapa_2d_df.copy()
                map_plot["grupo_vis"] = np.where(map_plot["garment_group_name"].isin(top_cats), map_plot["garment_group_name"], "Otras")
                base_scatter = (
                    alt.Chart(map_plot)
                    .mark_circle(size=34, opacity=0.45)
                    .encode(
                        x=alt.X("x:Q", title="Componente 1"),
                        y=alt.Y("y:Q", title="Componente 2"),
                        color=alt.Color("grupo_vis:N", title="Categoría", scale=alt.Scale(range=PALETTE + ["#CBD5E1"])),
                        tooltip=["prod_name", "garment_group_name", "colour_group_name"],
                    )
                )
                q_df = pd.DataFrame([{
                    "x": pred_state["query_xy"][0],
                    "y": pred_state["query_xy"][1],
                    "etiqueta": f"Tu prenda: {pred_state['name']} ({predicted})",
                }])
                star_pt = (
                    alt.Chart(q_df)
                    .mark_point(shape="diamond", size=280, filled=True, color=HM_RED, stroke="#FFFFFF", strokeWidth=2)
                    .encode(x="x:Q", y="y:Q", tooltip=["etiqueta"])
                )
                st.altair_chart(style_altair((base_scatter + star_pt).properties(height=270)), use_container_width=True, theme=None)
                st.caption("El rombo rojo ubica tu prenda proyectada frente a las categorías del catálogo.")
            else:
                st.info("Ejecuta el notebook para generar `mapa_semantico_2d.csv` y `projector_2d.joblib` y ver la ubicación en vivo.")

        st.caption("La similitud se calcula entre descripciones y atributos del catálogo. No predice compras ni preferencias individuales.")


# =====================================================================
# TAB 2: COMPARATIVA DE MODELOS
# =====================================================================
with tab_comp:
    st.markdown("#### Evaluación comparativa oficial (`reports/metricas.csv`)")
    if metrics_df is None or metrics_df.empty:
        st.info("No se encontró `reports/metricas.csv`. Ejecuta la sección 3 del notebook.")
    else:
        splits_avail = list(metrics_df["conjunto"].dropna().unique())
        sp_default = pick_split_label(splits_avail, {"prueba", "test"}) or splits_avail[0]
        sel_split = st.radio(
            "Partición a inspeccionar",
            splits_avail + (["Todas"] if len(splits_avail) > 1 else []),
            index=splits_avail.index(sp_default),
            horizontal=True,
        )

        core_cols = [c for c in ["f1_macro", "accuracy", "balanced_accuracy"] if c in metrics_df.columns]
        df_show_met = metrics_df if sel_split == "Todas" else metrics_df[metrics_df["conjunto"] == sel_split]

        c_m1, c_m2 = st.columns([1.25, 1.0], gap="large")
        with c_m1:
            if sel_split != "Todas" and core_cols:
                melted = df_show_met.melt(id_vars=["modelo"], value_vars=core_cols, var_name="Métrica", value_name="Valor")
                chart_m = (
                    alt.Chart(melted)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Métrica:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Valor:Q", scale=alt.Scale(domain=[0, 1]), title="Puntuación"),
                        color=alt.Color("modelo:N", title="Modelo", scale=alt.Scale(range=PALETTE)),
                        xOffset="modelo:N",
                        tooltip=["modelo", "Métrica", alt.Tooltip("Valor:Q", format=".4f")],
                    )
                    .properties(height=340, title=f"Comparativa en {sel_split}")
                )
                st.altair_chart(style_altair(chart_m), use_container_width=True, theme=None)
            elif "f1_macro" in metrics_df.columns:
                chart_all = (
                    alt.Chart(metrics_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("conjunto:N", title="Partición", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("f1_macro:Q", scale=alt.Scale(domain=[0, 1]), title="F1 Macro"),
                        color=alt.Color("modelo:N", title="Modelo", scale=alt.Scale(range=PALETTE)),
                        xOffset="modelo:N",
                        tooltip=["modelo", "conjunto", alt.Tooltip("f1_macro:Q", format=".4f")],
                    )
                    .properties(height=340, title="F1 Macro por partición y modelo")
                )
                st.altair_chart(style_altair(chart_all), use_container_width=True, theme=None)

        with c_m2:
            st.dataframe(df_show_met, hide_index=True, use_container_width=True)
            st.download_button(
                "Descargar métricas CSV",
                data=metrics_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="metricas_hm.csv",
                mime="text/csv",
            )
            st.caption("El modelo predeterminado se selecciona usando validación, nunca el conjunto de prueba.")

        sp_train = pick_split_label(splits_avail, {"entrenamiento", "train"})
        sp_val = pick_split_label(splits_avail, {"validacion", "validación", "val", "validation"})
        sp_test = pick_split_label(splits_avail, {"prueba", "test"})
        ref_sp = sp_train or sp_val
        if ref_sp and sp_test and ref_sp != sp_test and "f1_macro" in metrics_df.columns:
            st.markdown(f"##### Brecha de generalización F1 Macro (`{ref_sp}` vs `{sp_test}`)")
            r_df = metrics_df[metrics_df["conjunto"] == ref_sp][["modelo", "f1_macro"]].rename(columns={"f1_macro": "ref"})
            t_df = metrics_df[metrics_df["conjunto"] == sp_test][["modelo", "f1_macro"]].rename(columns={"f1_macro": "test"})
            gap_df = r_df.merge(t_df, on="modelo")
            gap_df["brecha"] = (gap_df["ref"] - gap_df["test"]).round(4)
            st.dataframe(
                gap_df.rename(columns={"ref": f"F1 {ref_sp}", "test": f"F1 {sp_test}", "brecha": "Diferencia (Δ)"}),
                hide_index=True,
                use_container_width=True,
            )

    st.divider()
    st.markdown("#### Desempeño detallado por categoría (`clases_*.csv`)")
    if clases_df is None or clases_df.empty:
        st.info("Ejecuta el notebook para consolidar `reports/resumen_clases.csv` desde `reports/clases_*.csv`.")
    else:
        mods_cls = sorted(clases_df["modelo"].unique().tolist())
        sel_m_cls = st.selectbox("Modelo en análisis por clase", mods_cls, index=0)
        sub_cls = clases_df[clases_df["modelo"] == sel_m_cls].sort_values("f1_score")

        c_c1, c_c2 = st.columns([1.15, 1.0], gap="large")
        with c_c1:
            sub_cls_plot = sub_cls.copy()
            sub_cls_plot["tramo"] = np.where(
                sub_cls_plot["f1_score"] < 0.55, "Débil (<0.55)",
                np.where(sub_cls_plot["f1_score"] < 0.75, "Media (0.55-0.75)", "Sólida (>=0.75)")
            )
            chart_cls = (
                alt.Chart(sub_cls_plot)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("f1_score:Q", scale=alt.Scale(domain=[0, 1]), title="F1-score"),
                    y=alt.Y("clase:N", sort="x", title=None),
                    color=alt.Color(
                        "tramo:N",
                        title="Nivel",
                        scale=alt.Scale(
                            domain=["Débil (<0.55)", "Media (0.55-0.75)", "Sólida (>=0.75)"],
                            range=[HM_RED, ACCENT_AMBER, ACCENT_TEAL],
                        ),
                    ),
                    tooltip=["clase", alt.Tooltip("f1_score:Q", format=".3f"), alt.Tooltip("precision:Q", format=".3f"), alt.Tooltip("recall:Q", format=".3f"), "support"],
                )
                .properties(height=max(360, len(sub_cls_plot) * 22), title=f"F1 por clase · {sel_m_cls}")
            )
            st.altair_chart(style_altair(chart_cls), use_container_width=True, theme=None)

        with c_c2:
            if len(mods_cls) > 1:
                hm_cls = (
                    alt.Chart(clases_df)
                    .mark_rect()
                    .encode(
                        x=alt.X("modelo:N", title="Modelo", axis=alt.Axis(labelAngle=-15)),
                        y=alt.Y("clase:N", title=None, sort=alt.EncodingSortField(field="f1_score", op="mean", order="ascending")),
                        color=alt.Color("f1_score:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[0, 1]), title="F1"),
                        tooltip=["modelo", "clase", alt.Tooltip("f1_score:Q", format=".3f"), "support"],
                    )
                    .properties(height=max(360, clases_df["clase"].nunique() * 22), title="Heatmap F1 entre modelos")
                )
                st.altair_chart(style_altair(hm_cls), use_container_width=True, theme=None)
            else:
                st.dataframe(sub_cls[["clase", "precision", "recall", "f1_score", "support"]], hide_index=True, use_container_width=True)


# =====================================================================
# TAB 3: DIAGNÓSTICO Y ERRORES
# =====================================================================
with tab_diag:
    st.markdown("#### Matriz de confusión, confianza y análisis de errores")
    if diag_json is None:
        st.info("Aún no existe `reports/diagnostico_modelos.json`. Ejecuta la sección 4 del notebook `ACA1_HM_Modelado_Comparativo.ipynb` para habilitar este tablero.")
    else:
        st.caption(diag_json.get("nota", ""))
        d_models = list(diag_json["modelos"].keys())
        def_d_idx = d_models.index(diag_json["winner"]) if diag_json.get("winner") in d_models else 0
        c_opt1, c_opt2, c_opt3 = st.columns([1.4, 1.0, 1.0])
        with c_opt1:
            sel_d_mod = st.selectbox("Modelo a diagnosticar", d_models, index=def_d_idx)
        with c_opt2:
            cm_mode = st.radio("Modo de matriz", ["Normalizada (%)", "Conteos"], horizontal=True)
        with c_opt3:
            top_only = st.checkbox("Mostrar solo Top 12 categorías", value=True)

        d_info = diag_json["modelos"][sel_d_mod]
        labels_d = d_info["labels"]
        cm_mat = np.array(d_info["cm_counts"], dtype=float)
        if top_only and len(labels_d) > 12:
            order = np.argsort(cm_mat.sum(axis=1))[::-1][:12]
            cm_mat = cm_mat[np.ix_(order, order)]
            labels_d = [labels_d[i] for i in order]

        if cm_mode == "Normalizada (%)":
            rs = cm_mat.sum(axis=1, keepdims=True)
            cm_disp = np.divide(cm_mat, rs, out=np.zeros_like(cm_mat), where=rs != 0) * 100.0
            val_fmt = ".1f"
            val_title = "% fila"
        else:
            cm_disp = cm_mat
            val_fmt = ".0f"
            val_title = "Conteo"

        cm_rows = []
        for r_i, rl in enumerate(labels_d):
            for c_i, pl in enumerate(labels_d):
                cm_rows.append({"Real": rl, "Predicho": pl, "Valor": float(cm_disp[r_i, c_i]), "Conteo": int(cm_mat[r_i, c_i])})
        cm_df = pd.DataFrame(cm_rows)

        heat = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicho:N", sort=labels_d, axis=alt.Axis(labelAngle=-35)),
                y=alt.Y("Real:N", sort=labels_d),
                color=alt.Color("Valor:Q", scale=alt.Scale(scheme="blues"), title=val_title),
                tooltip=["Real", "Predicho", alt.Tooltip("Valor:Q", format=val_fmt, title=val_title), "Conteo"],
            )
            .properties(height=max(420, len(labels_d) * 28), title=f"Matriz de confusión · {sel_d_mod} ({cm_mode})")
        )
        txt_layer = (
            alt.Chart(cm_df)
            .mark_text(fontSize=9)
            .encode(
                x=alt.X("Predicho:N", sort=labels_d),
                y=alt.Y("Real:N", sort=labels_d),
                text=alt.condition(alt.datum.Valor >= (2.0 if cm_mode == "Normalizada (%)" else 1.0), alt.Text("Valor:Q", format=".0f"), alt.value("")),
                color=alt.condition(alt.datum.Valor > (50.0 if cm_mode == "Normalizada (%)" else max(cm_disp.max() * 0.5, 1.0)), alt.value("#FFFFFF"), alt.value("#1F2937")),
            )
        )
        st.altair_chart(style_altair(heat + txt_layer), use_container_width=True, theme=None)

        c_cf, c_er = st.columns(2, gap="large")
        with c_cf:
            st.markdown("##### Distribución de confianza: aciertos vs errores")
            conf_info = d_info.get("confianza")
            if conf_info:
                df_conf = pd.DataFrame({
                    "Rango": conf_info["bin_labels"],
                    "Aciertos": conf_info["aciertos"],
                    "Errores": conf_info["errores"],
                }).melt(id_vars=["Rango"], var_name="Resultado", value_name="Artículos")
                chart_conf = (
                    alt.Chart(df_conf)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("Rango:N", title="Confianza máxima estimada", axis=alt.Axis(labelAngle=-25)),
                        y=alt.Y("Artículos:Q", title="Artículos"),
                        color=alt.Color("Resultado:N", scale=alt.Scale(domain=["Aciertos", "Errores"], range=[ACCENT_TEAL, HM_RED])),
                        xOffset="Resultado:N",
                        tooltip=["Rango", "Resultado", "Artículos"],
                    )
                    .properties(height=290)
                )
                st.altair_chart(style_altair(chart_conf), use_container_width=True, theme=None)
                st.caption(f"Confianza media → Aciertos: **{fmt_mean(conf_info.get('media_aciertos'))}** · Errores: **{fmt_mean(conf_info.get('media_errores'))}**")
            else:
                st.info("Este modelo no expone probabilidades estimadas (`predict_proba`).")

        with c_er:
            st.markdown("##### Top pares más confundidos")
            pairs = d_info.get("top_errores", [])[:10]
            if pairs:
                df_pairs = pd.DataFrame([
                    {"Par": f"{p['real']} → {p['predicho']}", "Frecuencia": p["conteo"]}
                    for p in pairs
                ])
                chart_pairs = (
                    alt.Chart(df_pairs)
                    .mark_bar(cornerRadiusEnd=5, color=ACCENT_AMBER)
                    .encode(
                        x=alt.X("Frecuencia:Q", title="Veces confundido"),
                        y=alt.Y("Par:N", sort="-x", title=None),
                        tooltip=["Par", "Frecuencia"],
                    )
                    .properties(height=290)
                )
                st.altair_chart(style_altair(chart_pairs), use_container_width=True, theme=None)
            else:
                st.success("Sin confusiones registradas en la muestra evaluada.")

        if top_errores_df is not None and not top_errores_df.empty:
            st.divider()
            st.markdown("##### Inspección cualitativa de errores con mayor confianza (modelo ganador)")
            search_err = st.text_input("Filtrar por nombre o categoría real/predicha", "")
            df_err_view = top_errores_df.copy()
            if search_err.strip():
                mask = (
                    df_err_view["prod_name"].astype(str).str.contains(search_err, case=False, na=False)
                    | df_err_view["real"].astype(str).str.contains(search_err, case=False, na=False)
                    | df_err_view["predicho"].astype(str).str.contains(search_err, case=False, na=False)
                )
                df_err_view = df_err_view[mask]
            st.dataframe(df_err_view.head(50), hide_index=True, use_container_width=True)


# =====================================================================
# TAB 4: EDA DEL CATÁLOGO
# =====================================================================
with tab_eda:
    st.markdown("#### Exploración y calidad del catálogo H&M")
    if eda_resumen is not None:
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            render_kpi("Duplicados article_id", f"{eda_resumen['duplicados_article_id']:,}", "Limpieza verificada", ACCENT_TEAL)
        with e2:
            render_kpi("Ratio de desbalance", f"{eda_resumen['ratio_desbalance']:.1f}x", "Clase mayor / menor", HM_RED)
        with e3:
            render_kpi("Palabras en descripción", f"{eda_resumen['palabras_desc_media']:.1f}", f"Mediana: {eda_resumen['palabras_desc_mediana']:.0f} palabras", ACCENT_BLUE)
        with e4:
            ok_txt = "Disjuntos ✓" if eda_resumen.get("disjoint_ok") else "Revisar"
            render_kpi("Partición product_code", ok_txt, "Sin fuga entre splits", ACCENT_VIOLET)

        df_cls_eda = pd.DataFrame(eda_resumen["clases_top"])
        if "categoria" not in df_cls_eda.columns and "clase" in df_cls_eda.columns:
            df_cls_eda = df_cls_eda.rename(columns={"clase": "categoria"})
        df_col_eda = pd.DataFrame(eda_resumen["colores_top"])
        df_app_eda = pd.DataFrame(eda_resumen["apariencias_top"])
        df_splits = pd.DataFrame(eda_resumen["splits"])
    else:
        st.caption("Mostrando EDA rápido desde `catalogo_demo.csv`. Ejecuta el notebook para cargar el análisis completo de `articles.csv`.")
        vc_c = catalog["garment_group_name"].value_counts()
        df_cls_eda = pd.DataFrame({"categoria": vc_c.index, "articulos": vc_c.values})
        vc_col = catalog["colour_group_name"].value_counts().head(15)
        df_col_eda = pd.DataFrame({"color": vc_col.index, "articulos": vc_col.values})
        vc_app = catalog["graphical_appearance_name"].value_counts().head(12)
        df_app_eda = pd.DataFrame({"apariencia": vc_app.index, "articulos": vc_app.values})
        df_splits = None

    c_e1, c_e2 = st.columns([1.25, 1.0], gap="large")
    with c_e1:
        ch_cls = (
            alt.Chart(df_cls_eda)
            .mark_bar(cornerRadiusEnd=5, color=HM_RED)
            .encode(
                x=alt.X("articulos:Q", title="Artículos"),
                y=alt.Y("categoria:N", sort="-x", title=None),
                tooltip=["categoria", "articulos"],
            )
            .properties(height=max(340, len(df_cls_eda) * 21), title="Distribución de clases (garment_group_name)")
        )
        st.altair_chart(style_altair(ch_cls), use_container_width=True, theme=None)

    with c_e2:
        if df_splits is not None and not df_splits.empty:
            ch_sp = (
                alt.Chart(df_splits)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("conjunto:N", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("articulos:Q", title="Artículos"),
                    color=alt.Color("conjunto:N", legend=None, scale=alt.Scale(range=[ACCENT_BLUE, ACCENT_AMBER, HM_RED])),
                    tooltip=["conjunto", "articulos", "pct_articulos", "product_codes"],
                )
                .properties(height=240, title="Partición por product_code")
            )
            st.altair_chart(style_altair(ch_sp), use_container_width=True, theme=None)
            st.dataframe(df_splits, hide_index=True, use_container_width=True)
        if eda_resumen and eda_resumen.get("leakage_excluidas"):
            st.caption("Columnas jerárquicas excluidas (anti-leakage): `" + "`, `".join(eda_resumen["leakage_excluidas"]) + "`")

    c_at1, c_at2 = st.columns(2, gap="large")
    with c_at1:
        if not df_col_eda.empty:
            ch_col = (
                alt.Chart(df_col_eda)
                .mark_bar(cornerRadiusEnd=5, color=ACCENT_BLUE)
                .encode(
                    x=alt.X("articulos:Q", title="Artículos"),
                    y=alt.Y("color:N", sort="-x", title=None),
                    tooltip=["color", "articulos"],
                )
                .properties(height=320, title="Top 15 colores")
            )
            st.altair_chart(style_altair(ch_col), use_container_width=True, theme=None)
    with c_at2:
        if not df_app_eda.empty:
            ch_app = (
                alt.Chart(df_app_eda)
                .mark_bar(cornerRadiusEnd=5, color=ACCENT_TEAL)
                .encode(
                    x=alt.X("articulos:Q", title="Artículos"),
                    y=alt.Y("apariencia:N", sort="-x", title=None),
                    tooltip=["apariencia", "articulos"],
                )
                .properties(height=320, title="Top 12 patrones / apariencias")
            )
            st.altair_chart(style_altair(ch_app), use_container_width=True, theme=None)

    if mapa_2d_df is not None and not mapa_2d_df.empty:
        st.divider()
        st.markdown("##### Mapa semántico interactivo del catálogo (2D)")
        all_cats_map = sorted(mapa_2d_df["garment_group_name"].unique().tolist())
        top6_default = mapa_2d_df["garment_group_name"].value_counts().head(6).index.tolist()
        sel_cats = st.multiselect("Categorías visibles en el mapa", all_cats_map, default=top6_default)
        map_filt = mapa_2d_df[mapa_2d_df["garment_group_name"].isin(sel_cats)] if sel_cats else mapa_2d_df
        ch_map = (
            alt.Chart(map_filt)
            .mark_circle(size=42, opacity=0.65)
            .encode(
                x=alt.X("x:Q", title="Componente 1"),
                y=alt.Y("y:Q", title="Componente 2"),
                color=alt.Color("garment_group_name:N", title="Categoría", scale=alt.Scale(range=PALETTE)),
                tooltip=["article_id", "prod_name", "garment_group_name", "colour_group_name"],
            )
            .properties(height=420)
            .interactive()
        )
        st.altair_chart(style_altair(ch_map), use_container_width=True, theme=None)

    if eda_resumen and eda_resumen.get("vocabulario_top"):
        st.divider()
        df_voc = pd.DataFrame(eda_resumen["vocabulario_top"]).head(20)
        ch_voc = (
            alt.Chart(df_voc)
            .mark_bar(cornerRadiusEnd=4, color=ACCENT_VIOLET)
            .encode(
                x=alt.X("frecuencia:Q", title="Frecuencia"),
                y=alt.Y("termino:N", sort="-x", title=None),
                tooltip=["termino", "frecuencia"],
            )
            .properties(height=360, title="Top 20 términos frecuentes en descripciones (muestra 15k)")
        )
        st.altair_chart(style_altair(ch_voc), use_container_width=True, theme=None)


# =====================================================================
# TAB 5: GALERÍA DEL NOTEBOOK (LISTA PARA PÓSTER PDF)
# =====================================================================
with tab_gal:
    st.markdown("#### Gráficas de alta resolución exportadas desde el notebook")
    st.caption("Estas imágenes PNG (tema claro editorial, 150 DPI) están listas para incluir directamente en el póster PDF o la presentación.")
    if not fig_paths:
        st.info("No se encontraron imágenes en `reports/figures/`. Ejecuta `ACA1_HM_Modelado_Comparativo.ipynb` para generarlas automáticamente.")
    else:
        for i in range(0, len(fig_paths), 2):
            cols_g = st.columns(2, gap="large")
            for j, col in enumerate(cols_g):
                if i + j < len(fig_paths):
                    fp = fig_paths[i + j]
                    pretty_name = fp.stem.replace("_", " ").title()
                    with col:
                        st.markdown(f"**{pretty_name}**")
                        st.image(str(fp), use_container_width=True)
                        with open(fp, "rb") as img_f:
                            st.download_button(
                                f"Descargar {fp.name}",
                                data=img_f.read(),
                                file_name=fp.name,
                                mime="image/png",
                                key=f"dl_{fp.name}",
                            )


# =====================================================================
# TAB 6: INTEGRACIÓN MULTI-FUENTE E IMPACTO DE NEGOCIO
# =====================================================================
with tab_biz:
    st.markdown("#### Impacto operativo y regla de automatización por confianza")
    st.caption(
        "Traducción de las métricas técnicas a decisiones de catalogación: las prendas con alta confianza se "
        "etiquetan automáticamente y los casos ambiguos pasan a revisión humana."
    )

    biz_models = (
        [m for m, v in diag_json["modelos"].items() if v.get("confianza")]
        if diag_json and "modelos" in diag_json
        else []
    )
    if biz_models:
        ganador = diag_json.get("winner") or winner_name
        default_idx = biz_models.index(ganador) if ganador in biz_models else 0
        c_b1, c_b2 = st.columns([1.2, 1.0], gap="large")
        with c_b1:
            biz_model = st.selectbox("Modelo para simular regla de negocio", biz_models, index=default_idx, key="biz_model_sel")
        with c_b2:
            umbral = st.slider("Umbral mínimo de confianza para automatizar", min_value=0.40, max_value=0.90, value=0.80, step=0.10, key="biz_umbral")

        conf_d = diag_json["modelos"][biz_model]["confianza"]
        aciertos_b = conf_d["aciertos"]
        errores_b = conf_d["errores"]
        labels_b = conf_d["bin_labels"]

        auto_ok = 0
        auto_err = 0
        rev_tot = 0
        for lbl, ok_n, err_n in zip(labels_b, aciertos_b, errores_b):
            lo = float(lbl.split("-")[0])
            if lo >= umbral - 1e-9:
                auto_ok += ok_n
                auto_err += err_n
            else:
                rev_tot += ok_n + err_n

        auto_tot = auto_ok + auto_err
        grand_tot = auto_tot + rev_tot
        pct_auto = (100.0 * auto_tot / grand_tot) if grand_tot else 0.0
        prec_auto = (100.0 * auto_ok / auto_tot) if auto_tot else 0.0
        pct_rev = (100.0 * rev_tot / grand_tot) if grand_tot else 0.0

        kb1, kb2, kb3 = st.columns(3, gap="medium")
        with kb1:
            render_kpi("Automatización directa", f"{pct_auto:.1f}%", f"{auto_tot:,} de {grand_tot:,} prendas", ACCENT_TEAL)
        with kb2:
            render_kpi("Precisión en automático", f"{prec_auto:.1f}%", f"{auto_ok:,} aciertos / {auto_err:,} errores", ACCENT_BLUE)
        with kb3:
            render_kpi("Cola de revisión humana", f"{pct_rev:.1f}%", f"{rev_tot:,} prendas con baja confianza", HM_RED)

        st.info(
            "**Lectura de negocio:** el ganador (**LinearSVC calibrado**) prioriza `F1 macro` porque `Jersey Fancy` "
            "es ~24× más grande que `Dressed`. Las confusiones se concentran en pares de texto muy parecido "
            "(*Jersey Basic* vs *Jersey Fancy*) y en *Special Offers* (sin variable de precio/descuento)."
        )
    else:
        st.info("Ejecuta `src/train.py` para habilitar la simulación de umbral con `reports/diagnostico_modelos.json`.")

    st.markdown("---")
    st.markdown("#### Segunda fuente complementaria: `Womens Clothing E-Commerce Reviews.csv`")
    st.caption(
        "Transparencia metodológica: ambas fuentes **no comparten** llave `article_id`, por lo que no se cruzan artificialmente; "
        "se analizan de forma complementaria (catálogo H&M para clasificación/similitud + reseñas externas para diagnóstico de calidad y devoluciones)."
    )

    df_dept = load_csv_opt(str(REPORTS_DIR / "resumen_departamentos.csv"))
    df_vif_ini = load_csv_opt(str(REPORTS_DIR / "vif_inicial.csv"))
    df_vif_dep = load_csv_opt(str(REPORTS_DIR / "vif_depurado.csv"))

    if df_dept is not None and not df_dept.empty:
        df_dept_plot = df_dept[df_dept["Department Name"].astype(str) != "No informado"].copy()
        df_dept_plot["rec_pct"] = (df_dept_plot["rec_rate"].astype(float) * 100.0).round(2)

        c_r1, c_r2 = st.columns(2, gap="large")
        with c_r1:
            ch_rec = (
                alt.Chart(df_dept_plot)
                .mark_bar(cornerRadiusEnd=5, color=ACCENT_TEAL)
                .encode(
                    x=alt.X("rec_pct:Q", title="Tasa de recomendación (%)", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Department Name:N", sort="-x", title=None),
                    tooltip=["Department Name", "n", alt.Tooltip("rec_pct:Q", title="% Recomendado", format=".2f"), alt.Tooltip("rating_mean:Q", title="Rating medio", format=".2f")],
                )
                .properties(height=280, title="Tasa de recomendación por departamento (%)")
            )
            st.altair_chart(style_altair(ch_rec), use_container_width=True, theme=None)

        with c_r2:
            ch_ret = (
                alt.Chart(df_dept_plot)
                .mark_bar(cornerRadiusEnd=5, color=HM_RED)
                .encode(
                    x=alt.X("pct_return:Q", title="Menciones de devolución (%)"),
                    y=alt.Y("Department Name:N", sort="-x", title=None),
                    tooltip=["Department Name", "n", alt.Tooltip("pct_return:Q", title="% Devolución", format=".2f"), alt.Tooltip("pct_qual_neg:Q", title="% Calidad neg.", format=".2f")],
                )
                .properties(height=280, title="Menciones de devolución en reseñas (%)")
            )
            st.altair_chart(style_altair(ch_ret), use_container_width=True, theme=None)

        with st.expander("Ver tabla completa de indicadores por departamento"):
            st.dataframe(df_dept, use_container_width=True, hide_index=True)

    if df_vif_ini is not None and df_vif_dep is not None:
        st.markdown("##### Diagnóstico de multicolinealidad (VIF): antes vs. después de depurar")
        c_v1, c_v2 = st.columns(2, gap="large")
        with c_v1:
            st.caption("Inicial (`vif_inicial.csv`) — `review_words` y `review_chars` colineales")
            st.dataframe(df_vif_ini.head(8), use_container_width=True, hide_index=True)
        with c_v2:
            st.caption("Depurado (`vif_depurado.csv`) — sin `review_chars` (VIF < 5)")
            st.dataframe(df_vif_dep.head(8), use_container_width=True, hide_index=True)