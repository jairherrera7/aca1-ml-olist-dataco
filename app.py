"""
Aplicación Interactiva en Streamlit (100% Autónoma / Sin Dependencia de Subcarpetas)
Proyecto Integrador ACA N° 1 — Aprendizaje Automático & Redes Neuronales
Especialización en Inteligencia Artificial (CUN)
Integrantes: Jair Herrera, Sandra Mesa, Michael Milques, Juan Vargas, Harold Hernandez
"""
from __future__ import annotations

import copy
import json
import sys
import types
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, TransformerMixin

# =============================================================================
# 1. DEFINICIONES EMBEBIDAS PARA COMPATIBILIDAD 100% PLANA EN STREAMLIT CLOUD
# =============================================================================
NUMERIC_FEATURES: List[str] = [
    "scheduled_sla_days",
    "distance_km",
    "sla_speed_km_per_day",
    "sla_tightness_ratio",
    "n_items",
    "n_distinct_products",
    "order_subtotal_usd",
    "freight_or_adj_usd",
    "freight_or_adj_ratio",
    "avg_unit_price_usd",
    "payment_terms_count",
    "est_package_weight_kg",
    "approval_or_hold_hours",
    "is_cross_region",
    "purchase_month_sin",
    "purchase_month_cos",
    "purchase_dayofweek",
    "purchase_hour",
    "is_weekend",
    "is_q4_peak",
    "digital_catalog_intensity",
    "corridor_prior_late_rate",
    "group_prior_late_rate",
    "nlp_delay_or_url_signal",
]

CATEGORICAL_FEATURES: List[str] = [
    "source_system",
    "shipping_tier",
    "payment_channel",
    "customer_segment",
    "macro_region",
    "macro_department",
]

TARGET_COL = "late_delivery_risk"


class OutOfFoldPriorAdder(BaseEstimator, TransformerMixin):
    """Transformador de priors Bayesianos compatible con serialización joblib sin requerir carpeta src/."""

    def __init__(self, smoothing: float = 20.0, n_splits: int = 5, random_state: int = 42):
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "OutOfFoldPriorAdder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        fallback = out["source_system"].map(self.source_priors_).fillna(self.global_prior_)

        if "group_prior_late_rate" not in out.columns or out["group_prior_late_rate"].isna().all():
            if "_group_id" in out.columns:
                out["group_prior_late_rate"] = out["_group_id"].map(self.group_map_).fillna(fallback)
            else:
                out["group_prior_late_rate"] = fallback

        if "corridor_prior_late_rate" not in out.columns or out["corridor_prior_late_rate"].isna().all():
            if "_corridor_id" in out.columns:
                out["corridor_prior_late_rate"] = out["_corridor_id"].map(self.corridor_map_).fillna(out["group_prior_late_rate"])
            else:
                out["corridor_prior_late_rate"] = out["group_prior_late_rate"]

        if "nlp_delay_or_url_signal" not in out.columns or out["nlp_delay_or_url_signal"].isna().all():
            is_ol = out["source_system"] == "Olist_Marketplace_BR"
            if "_corridor_id" in out.columns:
                ol_nlp = out["_corridor_id"].map(self.olist_nlp_map_).fillna(self.olist_nlp_prior_)
            else:
                ol_nlp = pd.Series(self.olist_nlp_prior_, index=out.index)
            dc_nlp = out["_static_nlp_url_score"].fillna(0.25) if "_static_nlp_url_score" in out.columns else pd.Series(0.25, index=out.index)
            out["nlp_delay_or_url_signal"] = np.where(is_ol, ol_nlp, dc_nlp)

        return out[CATEGORICAL_FEATURES + NUMERIC_FEATURES].copy()


# Registrar alias de módulo en memoria por si la carpeta src/ no fue subida a GitHub
if "src" not in sys.modules:
    sys.modules["src"] = types.ModuleType("src")
if "src.data_integration" not in sys.modules:
    _di_mod = types.ModuleType("src.data_integration")
    _di_mod.OutOfFoldPriorAdder = OutOfFoldPriorAdder
    _di_mod.CATEGORICAL_FEATURES = CATEGORICAL_FEATURES
    _di_mod.NUMERIC_FEATURES = NUMERIC_FEATURES
    _di_mod.TARGET_COL = TARGET_COL
    sys.modules["src.data_integration"] = _di_mod
    setattr(sys.modules["src"], "data_integration", _di_mod)


class ResidualDenseBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TabularResNetNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.25):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = ResidualDenseBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.4),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        h = self.res_block(h)
        return self.head(h).squeeze(-1)


class TabularResNetClassifier:
    def __init__(self, hidden_dim: int = 256, dropout: float = 0.22):
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.input_dim_: Optional[int] = None
        self.model_: Optional[TabularResNetNet] = None
        self.history_: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_auc": []}
        self.best_epoch_: int = 0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Modelo neuronal no cargado.")
        self.model_.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        probs_list = []
        with torch.no_grad():
            for start in range(0, len(X_arr), 4096):
                xb = torch.from_numpy(X_arr[start : start + 4096])
                p1 = torch.sigmoid(self.model_(xb)).cpu().numpy()
                probs_list.append(p1)
        p1_all = np.concatenate(probs_list, axis=0) if probs_list else np.array([], dtype=np.float32)
        return np.column_stack([1.0 - p1_all, p1_all])

    @classmethod
    def load(cls, path: Path) -> "TabularResNetClassifier":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        inst = cls(hidden_dim=payload["hidden_dim"], dropout=payload["dropout"])
        inst.input_dim_ = int(payload["input_dim"])
        inst.best_epoch_ = int(payload.get("best_epoch", 0))
        inst.history_ = payload.get("history", {"train_loss": [], "val_loss": [], "val_auc": []})
        inst.model_ = TabularResNetNet(inst.input_dim_, hidden_dim=inst.hidden_dim, dropout=inst.dropout)
        inst.model_.load_state_dict(payload["state_dict"])
        inst.model_.eval()
        return inst


# =============================================================================
# 2. RESOLUCIÓN AUTOMÁTICA DE ARCHIVOS (RAÍZ PLANA O SUBCARPETAS)
# =============================================================================
ROOT_DIR = Path(__file__).resolve().parent


def resolve_artifact(filename: str) -> Path:
    candidates = [
        ROOT_DIR / filename,
        ROOT_DIR / "models" / filename,
        ROOT_DIR / "data" / "processed" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No se encontró el archivo '{filename}'. Súbelo a la raíz de tu repositorio GitHub."
    )


st.set_page_config(
    page_title="SLA Risk AI | Olist CRM + DataCo ERP",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.35rem 1.7rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.16);
    }
    .hero-box h1 {
        font-size: 1.6rem;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
    }
    .hero-box p {
        margin: 0.15rem 0;
        font-size: 0.93rem;
        color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(resolve_artifact("preprocessor.joblib"))
    lr_model = joblib.load(resolve_artifact("logistic_regression.joblib"))
    lgb_model = joblib.load(resolve_artifact("lightgbm_ensemble.joblib"))
    nn_model = TabularResNetClassifier.load(resolve_artifact("pytorch_resnet_mlp.pt"))
    with open(resolve_artifact("evaluation_metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(resolve_artifact("ui_metadata.json"), "r", encoding="utf-8") as f:
        ui_meta = json.load(f)
    return preprocessor, lr_model, lgb_model, nn_model, metrics, ui_meta


@st.cache_data
def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(resolve_artifact("unified_sla_sample.csv"))


def predict_all_models(df_input: pd.DataFrame, preprocessor, lr_model, lgb_model, nn_model) -> dict:
    X_mat = preprocessor.transform(df_input)
    return {
        "Regresión Logística (Clásico Lineal)": lr_model.predict_proba(X_mat)[:, 1],
        "LightGBM (Ensamble Gradient Boosting)": lgb_model.predict_proba(X_mat)[:, 1],
        "PyTorch ResNet-MLP (Red Neuronal Profunda)": nn_model.predict_proba(X_mat)[:, 1],
    }


def risk_badge(prob: float, thr: float) -> tuple[str, str]:
    if prob >= max(thr + 0.18, 0.68):
        return "🔴 RIESGO CRÍTICO DE RETRASO", "#DC2626"
    if prob >= thr:
        return "🟠 ALERTA DE INCUMPLIMIENTO SLA", "#D97706"
    return "🟢 ENTREGA A TIEMPO (SLA SEGURO)", "#059669"


def main() -> None:
    preprocessor, lr_model, lgb_model, nn_model, eval_data, ui_meta = load_artifacts()
    sample_df = load_sample_data()
    integ = eval_data["integration_summary"]
    g_metrics = eval_data["global_metrics"]

    st.markdown(
        """
        <div class="hero-box">
            <h1>📦 Sistema Inteligente de Predicción de Riesgo Logístico SLA (CRM + ERP)</h1>
            <p><b>Corporación Unificada Nacional de Educación Superior (CUN)</b> · Especialización en Inteligencia Artificial · Asignatura: Aprendizaje Automático (Docente: Hamilton Rivera Flor)</p>
            <p><b>Integrantes:</b> Jair Herrera · Sandra Mesa · Michael Milques · Juan Vargas · Harold Hernandez</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    best_auc = max(v["roc_auc"] for v in g_metrics.values())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Órdenes Reales Integradas", f"{integ['unified_total_orders']:,}", "Olist (96.5K) + DataCo (62.9K)")
    k2.metric("Fuentes Multi-Tabla Fusionadas", "11 Tablas CSV", "9 Olist CRM + 2 DataCo ERP/Logs")
    k3.metric("Mejor ROC-AUC (Test 31.9K)", f"{best_auc:.4f}", "Comparativa 3 Paradigmas ML/DL")
    k4.metric(
        "Impacto CRM por Entrega Tardía",
        f"{integ['mean_review_late']:.2f} ★ vs {integ['mean_review_on_time']:.2f} ★",
        f"{integ['mean_review_late'] - integ['mean_review_on_time']:.2f} ★ en satisfacción",
        delta_color="inverse",
    )

    with st.sidebar:
        st.header("⚙️ Política de Decisión SLA")
        thr_mode = st.radio(
            "Estrategia de Umbral de Clasificación:",
            ["Umbral Óptimo Validado (τ*)", "Umbral Estándar (0.50)", "Umbral Personalizado"],
            index=0,
        )
        custom_thr = st.slider("Umbral Personalizado (τ)", 0.15, 0.85, 0.45, 0.01, disabled=(thr_mode != "Umbral Personalizado"))

        st.divider()
        st.subheader("📚 Fuentes Oficiales Kaggle")
        st.caption("1. **Brazilian E-Commerce Olist** (`olistbr/brazilian-ecommerce`)")
        st.caption("2. **DataCo Smart Supply Chain** (`shashwatwork/dataco-smart-supply-chain-for-big-data-analysis`)")
        st.info("Pipeline 100% libre de fuga de información: imputación, RobustScaler, OneHotEncoder y priors Bayesianos Out-Of-Fold ajustados exclusivamente en Train.")

    tab_sim, tab_eval, tab_eda = st.tabs([
        "🎯 1. Simulador Interactivo en Tiempo Real (3 Modelos)",
        "📊 2. Evaluación Comparativa & Métricas Rigurosas",
        "🗄️ 3. Arquitectura Multi-Fuente, EDA & Predicción por Lote",
    ])

    with tab_sim:
        st.subheader("Simulación Operativa de Orden y Comparación Instantánea de los 3 Modelos")
        presets = ui_meta.get("preset_scenarios", [])
        if presets:
            st.caption("⚡ **Carga rápida de casos empresariales reales del conjunto de prueba:**")
            p_cols = st.columns(len(presets))
            for idx, p_item in enumerate(presets):
                if p_cols[idx].button(p_item["name"], use_container_width=True):
                    st.session_state["active_preset"] = p_item["features"]

        defaults_map = ui_meta["source_defaults"]
        preset_vals = st.session_state.get("active_preset", defaults_map["DataCo_ERP_Global"])

        c_form1, c_form2, c_form3 = st.columns(3)
        with c_form1:
            st.markdown("##### 🌍 Ruta, Sistema y Promesa SLA")
            src_options = ui_meta["categorical_options"]["source_system"]
            source_system = st.selectbox(
                "Sistema Empresarial Fuente",
                src_options,
                index=src_options.index(preset_vals.get("source_system", src_options[0])),
            )
            src_def = defaults_map[source_system]
            active = preset_vals if preset_vals.get("source_system") == source_system else src_def

            tier_opts = ui_meta["categorical_options"]["shipping_tier"]
            shipping_tier = st.selectbox(
                "Modalidad / Nivel de Envío",
                tier_opts,
                index=tier_opts.index(active.get("shipping_tier", tier_opts[0])),
            )
            reg_opts = ui_meta["categorical_options"]["macro_region"]
            macro_region = st.selectbox(
                "Macro-Región Destino",
                reg_opts,
                index=reg_opts.index(active.get("macro_region", reg_opts[0])),
            )
            scheduled_sla_days = st.slider(
                "Días SLA Prometidos al Cliente",
                min_value=0.5,
                max_value=45.0,
                value=float(np.clip(active.get("scheduled_sla_days", 4.0), 0.5, 45.0)),
                step=0.5,
            )
            distance_km = st.slider(
                "Distancia Geodésica Origen-Destino (km)",
                min_value=10.0,
                max_value=16000.0,
                value=float(np.clip(active.get("distance_km", 1200.0), 10.0, 16000.0)),
                step=25.0,
            )
            is_cross_region = st.checkbox(
                "Ruta Inter-Estatal / Internacional",
                value=bool(active.get("is_cross_region", 1.0) >= 0.5),
            )

        with c_form2:
            st.markdown("##### 🛒 Perfil Comercial y Físico")
            dept_opts = ui_meta["categorical_options"]["macro_department"]
            macro_department = st.selectbox(
                "Macro-Departamento de Producto",
                dept_opts,
                index=dept_opts.index(active.get("macro_department", dept_opts[0])),
            )
            seg_opts = ui_meta["categorical_options"]["customer_segment"]
            customer_segment = st.selectbox(
                "Segmento CRM del Cliente",
                seg_opts,
                index=seg_opts.index(active.get("customer_segment", seg_opts[0])),
            )
            pay_opts = ui_meta["categorical_options"]["payment_channel"]
            payment_channel = st.selectbox(
                "Canal de Pago Armonizado",
                pay_opts,
                index=pay_opts.index(active.get("payment_channel", pay_opts[0])),
            )
            n_items = st.number_input(
                "Unidades Totales en la Orden",
                min_value=1,
                max_value=30,
                value=int(max(1, round(active.get("n_items", 2.0)))),
            )
            order_subtotal_usd = st.number_input(
                "Subtotal Comercial de la Orden (USD)",
                min_value=5.0,
                max_value=5000.0,
                value=float(np.clip(active.get("order_subtotal_usd", 180.0), 5.0, 5000.0)),
                step=10.0,
            )
            freight_or_adj_usd = st.number_input(
                "Flete / Ajuste Comercial (USD)",
                min_value=0.0,
                max_value=800.0,
                value=float(np.clip(active.get("freight_or_adj_usd", 18.0), 0.0, 800.0)),
                step=2.0,
            )
            est_package_weight_kg = st.slider(
                "Peso Físico Estimado del Paquete (kg)",
                min_value=0.1,
                max_value=40.0,
                value=float(np.clip(active.get("est_package_weight_kg", 1.8), 0.1, 40.0)),
                step=0.1,
            )

        with c_form3:
            st.markdown("##### ⏱️ Fricción Pre-Despacho, Historial & NLP")
            approval_or_hold_hours = st.slider(
                "Fricción Pre-Despacho / Aprobación Pago (horas)",
                min_value=0.0,
                max_value=72.0,
                value=float(np.clip(active.get("approval_or_hold_hours", 2.0), 0.0, 72.0)),
                step=0.5,
            )
            corridor_prior_late_rate = st.slider(
                "Tasa Histórica de Retraso del Corredor / Vendedor",
                min_value=0.01,
                max_value=0.98,
                value=float(np.clip(active.get("corridor_prior_late_rate", src_def["corridor_prior_late_rate"]), 0.01, 0.98)),
                step=0.01,
                help="Prior Bayesiano calculado históricamente sobre el corredor logístico o vendedor.",
            )
            nlp_delay_or_url_signal = st.slider(
                "Señal Tokenizada NLP (Quejas Previas / Ruta Web SVD)",
                min_value=0.0,
                max_value=0.80,
                value=float(np.clip(active.get("nlp_delay_or_url_signal", src_def["nlp_delay_or_url_signal"]), 0.0, 0.80)),
                step=0.01,
            )
            digital_catalog_intensity = st.slider(
                "Intensidad Digital / Tráfico Logs Catálogo",
                min_value=1.0,
                max_value=12.0,
                value=float(np.clip(active.get("digital_catalog_intensity", src_def["digital_catalog_intensity"]), 1.0, 12.0)),
                step=0.2,
            )
            purchase_month = st.selectbox("Mes de Compra", list(range(1, 13)), index=10 if active.get("is_q4_peak", 0) > 0.5 else 5)
            is_weekend = st.checkbox("Compra en Fin de Semana", value=bool(active.get("is_weekend", 0.0) >= 0.5))

        reg_med_sla = ui_meta["region_median_sla"].get(source_system, {}).get(macro_region, 4.0 if source_system == "DataCo_ERP_Global" else 21.0)
        reg_med_sla = max(float(reg_med_sla), 0.5)

        row_dict = {
            "source_system": source_system,
            "shipping_tier": shipping_tier,
            "payment_channel": payment_channel,
            "customer_segment": customer_segment,
            "macro_region": macro_region,
            "macro_department": macro_department,
            "scheduled_sla_days": float(scheduled_sla_days),
            "distance_km": float(distance_km),
            "sla_speed_km_per_day": float(distance_km) / max(float(scheduled_sla_days), 0.5),
            "sla_tightness_ratio": float(scheduled_sla_days) / reg_med_sla,
            "n_items": float(n_items),
            "n_distinct_products": float(min(n_items, max(1, round(active.get("n_distinct_products", 1.0))))),
            "order_subtotal_usd": float(order_subtotal_usd),
            "freight_or_adj_usd": float(freight_or_adj_usd),
            "freight_or_adj_ratio": min(3.0, float(freight_or_adj_usd) / (float(order_subtotal_usd) + 1e-3)),
            "avg_unit_price_usd": float(order_subtotal_usd) / max(float(n_items), 1.0),
            "payment_terms_count": float(active.get("payment_terms_count", 2.0)),
            "est_package_weight_kg": float(est_package_weight_kg),
            "approval_or_hold_hours": float(approval_or_hold_hours),
            "is_cross_region": 1.0 if is_cross_region else 0.0,
            "purchase_month_sin": float(np.sin(2.0 * np.pi * purchase_month / 12.0)),
            "purchase_month_cos": float(np.cos(2.0 * np.pi * purchase_month / 12.0)),
            "purchase_dayofweek": 6.0 if is_weekend else 2.0,
            "purchase_hour": float(active.get("purchase_hour", 14.0)),
            "is_weekend": 1.0 if is_weekend else 0.0,
            "is_q4_peak": 1.0 if purchase_month in (11, 12) else 0.0,
            "digital_catalog_intensity": float(digital_catalog_intensity),
            "corridor_prior_late_rate": float(corridor_prior_late_rate),
            "group_prior_late_rate": float(0.65 * corridor_prior_late_rate + 0.35 * src_def["group_prior_late_rate"]),
            "nlp_delay_or_url_signal": float(nlp_delay_or_url_signal),
        }
        input_df = pd.DataFrame([row_dict])
        preds = predict_all_models(input_df, preprocessor, lr_model, lgb_model, nn_model)

        st.divider()
        st.markdown("#### 🧠 Diagnóstico Predictivo en Tiempo Real (Comparación de los 3 Modelos)")
        m_cols = st.columns(3)
        votes_late = 0
        mean_prob = float(np.mean([v[0] for v in preds.values()]))

        for idx, (m_name, p_arr) in enumerate(preds.items()):
            prob_val = float(p_arr[0])
            if thr_mode == "Umbral Óptimo Validado (τ*)":
                thr_used = float(g_metrics[m_name]["optimal_threshold"])
            elif thr_mode == "Umbral Estándar (0.50)":
                thr_used = 0.50
            else:
                thr_used = float(custom_thr)

            if prob_val >= thr_used:
                votes_late += 1
            badge_txt, color_hex = risk_badge(prob_val, thr_used)

            with m_cols[idx]:
                fig_g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob_val * 100.0,
                        number={"suffix": "%", "font": {"size": 30}},
                        title={"text": f"<b>{m_name.split(' (')[0]}</b><br><span style='font-size:12px;color:#64748b'>{m_name.split('(')[1].rstrip(')')}</span>"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": color_hex},
                            "steps": [
                                {"range": [0, thr_used * 100], "color": "#ECFDF5"},
                                {"range": [thr_used * 100, min(100, (thr_used + 0.18) * 100)], "color": "#FEF3C7"},
                                {"range": [min(100, (thr_used + 0.18) * 100), 100], "color": "#FEE2E2"},
                            ],
                            "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.8, "value": thr_used * 100},
                        },
                    )
                )
                fig_g.update_layout(height=245, margin=dict(l=18, r=18, t=52, b=12))
                st.plotly_chart(fig_g, use_container_width=True)
                st.markdown(
                    f"<div style='text-align:center;font-weight:700;color:{color_hex};margin-top:-10px'>{badge_txt}</div>"
                    f"<div style='text-align:center;font-size:0.82rem;color:#475569'>Umbral aplicado τ = {thr_used:.2f} · ROC-AUC Test = {g_metrics[m_name]['roc_auc']:.4f}</div>",
                    unsafe_allow_html=True,
                )

        rec_col, sim_col = st.columns([1.05, 1.45])
        with rec_col:
            st.markdown("##### 💡 Recomendación Prescriptiva para Toma de Decisiones")
            if votes_late >= 2:
                st.error(
                    f"**Consenso de Alerta ({votes_late}/3 modelos detectan incumplimiento · Riesgo medio {mean_prob*100:.1f}%):**\n\n"
                    f"1. **Acción ERP / Supply Chain:** Reasignar despacho a centro de distribución cercano o ampliar la ventana SLA prometida antes de confirmar checkout (velocidad exigida actual: `{row_dict['sla_speed_km_per_day']:.0f} km/día`).\n"
                    f"2. **Acción CRM Preventiva:** Activar notificación proactiva de tracking y cupón de retención; en Olist las entregas tardías reducen el *Review Score* de **4.29 ★ a 2.57 ★**."
                )
            else:
                st.success(
                    f"**Consenso Operativo Seguro ({3 - votes_late}/3 modelos aprueban SLA · Riesgo medio {mean_prob*100:.1f}%):**\n\n"
                    f"La relación distancia/ventana SLA (`{row_dict['sla_speed_km_per_day']:.0f} km/día`) y la confiabilidad histórica del corredor (`{corridor_prior_late_rate*100:.1f}%`) permiten mantener el despacho estándar sin sobrecostos de flete express."
                )

        with sim_col:
            sla_grid = np.linspace(1.0, 32.0, 28)
            grid_rows = []
            for d_val in sla_grid:
                r_copy = dict(row_dict)
                r_copy["scheduled_sla_days"] = float(d_val)
                r_copy["sla_speed_km_per_day"] = float(distance_km) / max(float(d_val), 0.5)
                r_copy["sla_tightness_ratio"] = float(d_val) / reg_med_sla
                grid_rows.append(r_copy)
            grid_df = pd.DataFrame(grid_rows)
            grid_preds = predict_all_models(grid_df, preprocessor, lr_model, lgb_model, nn_model)

            fig_wi = go.Figure()
            colors_m = ["#475569", "#0F766E", "#1D4ED8"]
            for (m_name, p_vals), c_hex in zip(grid_preds.items(), colors_m):
                fig_wi.add_trace(
                    go.Scatter(
                        x=sla_grid,
                        y=p_vals * 100.0,
                        mode="lines+markers",
                        name=m_name.split(" (")[0],
                        line=dict(width=2.5, color=c_hex),
                        marker=dict(size=5),
                    )
                )
            fig_wi.add_vline(x=scheduled_sla_days, line_dash="dash", line_color="#DC2626", annotation_text=f"SLA actual ({scheduled_sla_days:.1f}d)")
            fig_wi.update_layout(
                title="Análisis What-If en Vivo: Sensibilidad del Riesgo (%) según Días SLA Prometidos",
                xaxis_title="Días SLA Programados",
                yaxis_title="Probabilidad de Entrega Tardía (%)",
                yaxis_range=[0, 100],
                height=290,
                margin=dict(l=20, r=20, t=42, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
            )
            st.plotly_chart(fig_wi, use_container_width=True)

    with tab_eval:
        st.subheader("Evaluación Cuantitativa Rigurosa en Conjunto de Prueba Retenido (31,874 Órdenes)")
        rows_tbl = []
        for m_name, gm in g_metrics.items():
            rows_tbl.append({
                "Modelo": m_name,
                "CV / Val ROC-AUC": round(gm["cv_or_val_roc_auc"], 4),
                "Test ROC-AUC": round(gm["roc_auc"], 4),
                "Test PR-AUC": round(gm["pr_auc"], 4),
                "Umbral Óptimo (τ*)": round(gm["optimal_threshold"], 3),
                "F1-Score (τ*)": round(gm["f1_opt"], 4),
                "Accuracy (τ*)": round(gm["accuracy_opt"], 4),
                "Precision (τ*)": round(gm["precision_opt"], 4),
                "Recall (τ*)": round(gm["recall_opt"], 4),
                "Brier Score ↓": round(gm["brier_score"], 4),
                "Entrenamiento (s)": round(gm["train_time_s"], 2),
                "Inferencia (ms/1K)": round(gm["infer_ms_per_1k"], 2),
            })
        st.dataframe(pd.DataFrame(rows_tbl), use_container_width=True, hide_index=True)

        c_roc, c_pr = st.columns(2)
        curves = eval_data["curves"]
        colors_map = {
            "Regresión Logística (Clásico Lineal)": "#475569",
            "LightGBM (Ensamble Gradient Boosting)": "#0F766E",
            "PyTorch ResNet-MLP (Red Neuronal Profunda)": "#1D4ED8",
        }
        with c_roc:
            fig_roc = go.Figure()
            for m_name, cd in curves.items():
                fig_roc.add_trace(go.Scatter(
                    x=cd["fpr"], y=cd["tpr"], mode="lines",
                    name=f"{m_name.split(' (')[0]} (AUC={g_metrics[m_name]['roc_auc']:.4f})",
                    line=dict(width=2.6, color=colors_map[m_name]),
                ))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar (0.50)", line=dict(dash="dash", color="#94a3b8")))
            fig_roc.update_layout(title="Curvas ROC Comparativas (Test Set)", xaxis_title="FPR (1 - Especificidad)", yaxis_title="TPR (Recall)", height=370)
            st.plotly_chart(fig_roc, use_container_width=True)

        with c_pr:
            fig_pr = go.Figure()
            for m_name, cd in curves.items():
                fig_pr.add_trace(go.Scatter(
                    x=cd["recall"], y=cd["precision"], mode="lines",
                    name=f"{m_name.split(' (')[0]} (AP={g_metrics[m_name]['pr_auc']:.4f})",
                    line=dict(width=2.6, color=colors_map[m_name]),
                ))
            fig_pr.update_layout(title="Curvas Precision-Recall Comparativas", xaxis_title="Recall (Sensibilidad)", yaxis_title="Precision", height=370)
            st.plotly_chart(fig_pr, use_container_width=True)

        c_nn, c_imp = st.columns(2)
        with c_nn:
            nn_hist = eval_data["nn_history"]
            ep = list(range(1, len(nn_hist["train_loss"]) + 1))
            fig_nn = go.Figure()
            fig_nn.add_trace(go.Scatter(x=ep, y=nn_hist["train_loss"], mode="lines+markers", name="Train BCE Loss", line=dict(color="#64748B")))
            fig_nn.add_trace(go.Scatter(x=ep, y=nn_hist["val_loss"], mode="lines+markers", name="Val BCE Loss", line=dict(color="#DC2626", dash="dash")))
            fig_nn.add_trace(go.Scatter(x=ep, y=nn_hist["val_auc"], mode="lines+markers", name="Val ROC-AUC", yaxis="y2", line=dict(color="#1D4ED8", width=2.6)))
            fig_nn.update_layout(
                title="Convergencia por Época — PyTorch TabularResNetMLP",
                xaxis_title="Época",
                yaxis=dict(title="BCE Loss"),
                yaxis2=dict(title="Val ROC-AUC", overlaying="y", side="right"),
                height=370,
            )
            st.plotly_chart(fig_nn, use_container_width=True)

        with c_imp:
            top_f = pd.DataFrame(eval_data["top_features"]).head(12).iloc[::-1]
            fig_imp = px.bar(
                top_f, x="lgbm_norm", y="feature", orientation="h",
                title="Top-12 Variables más Influyentes (Importancia Relativa LightGBM)",
                labels={"lgbm_norm": "Importancia Normalizada", "feature": "Característica"},
                color_discrete_sequence=["#0F766E"],
            )
            fig_imp.update_layout(height=370)
            st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown("##### 🔍 Desempeño Desagregado por Fuente Empresarial (Equidad y Generalización Multi-Dominio)")
        sub_rows = []
        for s_name, m_dict in eval_data["subgroup_metrics"].items():
            for m_name, vals in m_dict.items():
                sub_rows.append({
                    "Fuente Empresarial": s_name,
                    "Órdenes Test": vals["n_orders"],
                    "Modelo": m_name,
                    "ROC-AUC Subgrupo": round(vals["roc_auc"], 4),
                    "PR-AUC Subgrupo": round(vals["pr_auc"], 4),
                    "Brier Score": round(vals["brier_score"], 4),
                })
        st.dataframe(pd.DataFrame(sub_rows), use_container_width=True, hide_index=True)

    with tab_eda:
        st.subheader("Exploración Multi-Fuente (Olist Marketplace CRM + DataCo Supply Chain ERP)")
        e1, e2 = st.columns(2)
        with e1:
            tier_grp = (
                sample_df.groupby(["source_system", "shipping_tier"])[TARGET_COL]
                .mean()
                .mul(100)
                .reset_index()
                .rename(columns={TARGET_COL: "% Incumplimiento SLA"})
            )
            fig_e1 = px.bar(
                tier_grp, x="shipping_tier", y="% Incumplimiento SLA", color="source_system",
                barmode="group", title="Tasa de Retraso por Modalidad Logística y Sistema Fuente",
                color_discrete_sequence=["#0284C7", "#EA580C"],
            )
            st.plotly_chart(fig_e1, use_container_width=True)

        with e2:
            reg_grp = (
                sample_df.groupby(["macro_region", "source_system"])[TARGET_COL]
                .mean()
                .mul(100)
                .reset_index()
                .rename(columns={TARGET_COL: "% Incumplimiento SLA"})
            )
            fig_e2 = px.bar(
                reg_grp.sort_values("% Incumplimiento SLA", ascending=True),
                x="% Incumplimiento SLA", y="macro_region", color="source_system",
                orientation="h", title="Riesgo Logístico por Macro-Región Geográfica",
                color_discrete_sequence=["#0284C7", "#EA580C"],
            )
            st.plotly_chart(fig_e2, use_container_width=True)

        st.divider()
        st.markdown("##### 📂 Simulación Masiva por Lotes (Scoring con los 3 Modelos sobre Órdenes Reales)")
        uploaded = st.file_uploader("Sube un archivo CSV con columnas canónicas (o usa la muestra integrada lista para evaluación):", type=["csv"])
        batch_df = pd.read_csv(uploaded) if uploaded is not None else sample_df.sample(n=25, random_state=7).copy()

        batch_preds = predict_all_models(batch_df, preprocessor, lr_model, lgb_model, nn_model)
        scored_df = batch_df[["source_system", "shipping_tier", "macro_region", "macro_department", "scheduled_sla_days", "distance_km", "order_subtotal_usd"]].copy()
        scored_df["Prob_LogReg"] = np.round(batch_preds["Regresión Logística (Clásico Lineal)"], 4)
        scored_df["Prob_LightGBM"] = np.round(batch_preds["LightGBM (Ensamble Gradient Boosting)"], 4)
        scored_df["Prob_ResNet_MLP"] = np.round(batch_preds["PyTorch ResNet-MLP (Red Neuronal Profunda)"], 4)
        if TARGET_COL in batch_df.columns:
            scored_df["Real_SLA_Breach"] = batch_df[TARGET_COL].values

        st.dataframe(scored_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Descargar Predicciones Comparativas (CSV)",
            data=scored_df.to_csv(index=False).encode("utf-8"),
            file_name="predicciones_sla_3_modelos.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
