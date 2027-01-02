"""CodeRoute — Interface Vision Streamlit (F1 : recadrage, F2 : Top-3, F3 : Grad-CAM, F4 : doute, C3 : comparaison).

Authors: Marwan (F1–F2, C3) & Chaymae (F3 Grad-CAM, F4 seuil de doute, évaluation 50 + 20)
Run locally:
    streamlit run src/app/vision_app.py
"""

from __future__ import annotations

import json
import hashlib
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_cropper import st_cropper

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SELECTED_CLASSES
from src.rag.generator import CitedRAGAnswerer
from src.rag.indexer import RAG_INDEX_DIR
from src.rag.retriever import RuleRetriever
from src.vision.explainability import compute_gradcam, overlay_gradcam, predict_with_doubt
from src.vision.crop_suggestion import suggest_red_sign_crop
from src.vision.inference import (
    DEFAULT_CHECKPOINTS,
    ImageValidationError,
    SignClassifier,
    validate_and_load_image,
)

st.set_page_config(
    page_title="CodeRoute — Reconnaissance visuelle",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
}
.stApp { background-color: #F8FAFC; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1240px; }

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stDeployButton"] {display: none;}
[data-testid="stToolbar"] {right: 1rem;}

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

.cr-topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding-bottom: 1.25rem; margin-bottom: 1.5rem;
    border-bottom: 1px solid #E2E8F0; gap: 1rem; flex-wrap: wrap;
}
.cr-brand { display: flex; align-items: baseline; gap: 0.75rem; }
.cr-brand-title { font-size: 1.45rem; font-weight: 700; letter-spacing: -0.025em; color: #0F172A; margin: 0; }
.cr-brand-sub { font-size: 0.85rem; font-weight: 500; color: #64748B; }
.cr-safety-pill {
    display: inline-flex; align-items: center; gap: 0.45rem;
    font-size: 0.78rem; font-weight: 500; color: #991B1B;
    background-color: #FEF2F2; border: 1px solid #FECACA;
    padding: 0.35rem 0.75rem; border-radius: 999px;
}
.cr-safety-dot { width: 7px; height: 7px; border-radius: 50%; background-color: #DC2626; display: inline-block; }

.cr-card {
    background: #FFFFFF; border: 1px solid #E2E8F0;
    border-radius: 10px; padding: 1.2rem 1.35rem; margin-bottom: 0.9rem;
}
.cr-card-doubt {
    background: #FFFBEB; border: 1px solid #FDE68A; border-left: 3px solid #D97706;
    border-radius: 10px; padding: 1.1rem 1.25rem; margin-bottom: 0.9rem;
}
.cr-card-label {
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.06em; color: #64748B; margin-bottom: 0.4rem;
}
.cr-primary-title { font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; color: #0F172A; margin: 0 0 0.35rem 0; }
.cr-meta-row { display: flex; align-items: center; gap: 0.55rem; flex-wrap: wrap; font-size: 0.82rem; color: #475569; }
.cr-badge {
    font-size: 0.75rem; font-weight: 600; padding: 0.18rem 0.55rem;
    border-radius: 6px; background: #F1F5F9; color: #334155;
    border: 1px solid #E2E8F0; font-variant-numeric: tabular-nums;
}
.cr-badge-score { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
.cr-badge-warn { background: #FEF3C7; color: #92400E; border-color: #FDE68A; }

.cr-rank-list { display: flex; flex-direction: column; gap: 0.85rem; margin-top: 0.75rem; }
.cr-rank-head { display: flex; justify-content: space-between; align-items: baseline; font-size: 0.88rem; margin-bottom: 0.3rem; }
.cr-rank-name { font-weight: 600; color: #0F172A; }
.cr-rank-name-muted { font-weight: 500; color: #475569; }
.cr-rank-pct { font-weight: 600; font-variant-numeric: tabular-nums; color: #0F172A; font-size: 0.85rem; }
.cr-bar-track { width: 100%; height: 6px; background: #F1F5F9; border-radius: 999px; overflow: hidden; }
.cr-bar-fill-top { height: 100%; background: #0F172A; border-radius: 999px; }
.cr-bar-fill-sub { height: 100%; background: #94A3B8; border-radius: 999px; }

.cr-kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.9rem; margin-bottom: 1.4rem; }
.cr-kpi { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 1rem 1.15rem; }
.cr-kpi-val { font-size: 1.5rem; font-weight: 700; letter-spacing: -0.025em; color: #0F172A; font-variant-numeric: tabular-nums; margin: 0.15rem 0; }
.cr-kpi-sub { font-size: 0.78rem; color: #64748B; }

.cr-error {
    background: #FEF2F2; border: 1px solid #FECACA; border-left: 3px solid #DC2626;
    color: #991B1B; border-radius: 8px; padding: 0.85rem 1rem; font-size: 0.88rem; margin: 0.75rem 0;
}

[data-testid="stFileUploader"] { background: #FFFFFF; border: 1px dashed #CBD5E1; border-radius: 10px; padding: 0.75rem 1rem; }
.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid #E2E8F0; }
.stTabs [data-baseweb="tab"] { padding: 0.6rem 0; font-weight: 500; font-size: 0.9rem; color: #64748B; }
.stTabs [aria-selected="true"] { color: #0F172A !important; font-weight: 600 !important; }
</style>
"""


@st.cache_resource
def load_classifier(model_type: str) -> SignClassifier:
    return SignClassifier(model_type=model_type)


@st.cache_resource
def load_retriever() -> RuleRetriever | None:
    if not (RAG_INDEX_DIR / "faiss.index").exists():
        return None
    return RuleRetriever()


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _sample_images() -> dict[str, Path]:
    candidates = {
        "Stop — Agadir (Maroc)": PROJECT_ROOT / "CodeRoute_Marwan/14_stop/stop_01_agadir.jpg",
        "Travaux — Drâa-Tafilalet (Maroc)": PROJECT_ROOT / "CodeRoute_Marwan/25_roadworks/roadworks_01_draa_tafilalet.jpg",
        "Piétons — Agadir (Maroc)": PROJECT_ROOT / "data/moroccan_signs/chaymae/27_pedestrians/pedestrians_02_agadir_morocco.jpg",
        "Limitation 30 km/h": PROJECT_ROOT / "CodeRoute_Marwan/01_speed_limit_30/speed30_01_saint_cyr.jpg",
        "Doute (flou) — Limitation floue": PROJECT_ROOT / "data/hard_images/marwan/hard_10_blurry_speed_sign.jpg",
        "Doute (hors sujet) — Chat Marrakech": PROJECT_ROOT / "data/hard_images/marwan/hard_06_offtopic_cat_marrakech.jpg",
    }
    return {label: p for label, p in candidates.items() if p.exists()}


def render_sidebar(available_models: list[str], comp_data: list[dict]) -> tuple[str, bool, float]:
    by_type = {d["model_type"]: d for d in comp_data}
    model_labels = {
        "resnet18": "ResNet18 pré-entraîné",
        "cnn_scratch": "CNN from scratch",
    }

    st.sidebar.markdown("### Paramètres d'analyse")
    selected = st.sidebar.radio(
        "Modèle PyTorch",
        options=available_models,
        format_func=lambda k: model_labels.get(k, k),
    )

    show_gradcam = st.sidebar.checkbox("Afficher la carte Grad-CAM (F3)", value=True)
    cam_alpha = st.sidebar.slider("Opacité Grad-CAM", min_value=0.15, max_value=0.75, value=0.45, step=0.05) if show_gradcam else 0.45

    info = by_type.get(selected)
    if info:
        st.sidebar.markdown(
            f'<div class="cr-card" style="padding:0.85rem 1rem; margin-top:0.5rem;">'
            f'<div class="cr-card-label">Fiche modèle</div>'
            f'<div style="font-size:0.84rem; color:#334155; line-height:1.65;">'
            f'<strong>F1 macro test :</strong> {info["test_f1_macro"]:.4f}<br>'
            f'<strong>Précision test :</strong> {info["test_accuracy"]*100:.2f} %<br>'
            f'<strong>Résolution :</strong> {info["image_size"]}×{info["image_size"]} px<br>'
            f'<strong>Taille :</strong> {info["checkpoint_size_mb"]:.2f} Mo<br>'
            f'<strong>Latence :</strong> {info["avg_inference_ms"]:.2f} ms'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    with st.sidebar.expander("10 panneaux pris en charge", expanded=False):
        for cid, meta in SELECTED_CLASSES.items():
            st.markdown(f"- `{cid:02d}` · {meta['label_fr']}")

    return selected, show_gradcam, cam_alpha


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="cr-topbar">'
        '<div class="cr-brand">'
        '<h1 class="cr-brand-title">CodeRoute</h1>'
        '<span class="cr-brand-sub">Reconnaissance de panneaux · Code de la route marocain (Loi 52-05)</span>'
        '</div>'
        '<div class="cr-safety-pill"><span class="cr-safety-dot"></span>Outil pédagogique uniquement — Ne pas utiliser au volant</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    available_models = [key for key, path in DEFAULT_CHECKPOINTS.items() if path.exists()]
    if not available_models:
        st.markdown('<div class="cr-error">Aucun fichier de poids <code>.pt</code> trouvé dans <code>models/</code>.</div>', unsafe_allow_html=True)
        return

    comp_data = _load_json(PROJECT_ROOT / "reports" / "model_comparison.json") or []
    selected_model, show_gradcam, cam_alpha = render_sidebar(available_models, comp_data)

    tab_analyze, tab_rag, tab_compare, tab_external = st.tabs([
        "Analyse d'un panneau (F1–F4)",
        "Assistant règles & RAG (F6–F8)",
        "Comparaison des modèles (C3)",
        "Évaluation externe & Doute (50 + 20)",
    ])

    with tab_analyze:
        src_col, sample_col = st.columns([2.2, 1.0])
        with src_col:
            uploaded = st.file_uploader("Importer une photo (JPG ou PNG, 10 Mo max)", type=None)
        with sample_col:
            samples = _sample_images()
            sample_choice = st.selectbox("Ou choisir un exemple local", options=["— Aucun —"] + list(samples.keys()))

        raw_bytes: bytes | None = None
        filename = ""
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            filename = uploaded.name
        elif sample_choice != "— Aucun —":
            sample_path = samples[sample_choice]
            raw_bytes = sample_path.read_bytes()
            filename = sample_path.name

        if raw_bytes is None:
            st.markdown(
                '<div class="cr-card" style="text-align:center; padding:2.5rem 1.5rem; color:#64748B;">'
                '<div style="font-size:0.98rem; font-weight:600; color:#0F172A; margin-bottom:0.35rem;">Aucune image sélectionnée</div>'
                '<div style="font-size:0.86rem;">Importez une photo JPG ou PNG (≤ 10 Mo) ou sélectionnez un exemple pour cadrer le panneau, visualiser Grad-CAM et vérifier le niveau de confiance.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            try:
                image = validate_and_load_image(raw_bytes, filename)
            except ImageValidationError as exc:
                st.markdown(f'<div class="cr-error"><strong>Validation (F1) :</strong> {exc}</div>', unsafe_allow_html=True)
                return

            col_crop, col_result = st.columns([1.2, 1.05], gap="large")

            with col_crop:
                size_kb = len(raw_bytes) / 1024
                st.markdown(
                    f'<div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:0.3rem;">'
                    f'<span class="cr-card-label" style="margin:0;">1 · Recadrage du panneau (F1)</span>'
                    f'<span style="font-size:0.78rem; color:#64748B;">{filename} · {image.width}×{image.height} px · {size_kb:.0f} Ko</span>'
                    f'</div>'
                    f'<div style="font-size:0.8rem; color:#64748B; margin-bottom:0.6rem;">Ajustez les bords du cadre rouge pour serrer autour du panneau.</div>',
                    unsafe_allow_html=True,
                )
                file_key = hashlib.sha256(raw_bytes).hexdigest()[:12]
                crop_coords_key = f"crop_coords_{file_key}"
                crop_version_key = f"crop_version_{file_key}"
                full_coords = (0, image.width, 0, image.height)
                suggestion = suggest_red_sign_crop(image)
                suggested_coords = None
                if suggestion is not None:
                    suggested_image = image.crop(suggestion)
                    _, suggested_doubt = predict_with_doubt(
                        load_classifier(selected_model), suggested_image, k=1
                    )
                    if not suggested_doubt.is_doubt:
                        x1, y1, x2, y2 = suggestion
                        suggested_coords = (x1, x2, y1, y2)
                if crop_coords_key not in st.session_state:
                    st.session_state[crop_coords_key] = suggested_coords or full_coords
                if suggested_coords is not None:
                    auto_col, reset_col = st.columns(2)
                    with auto_col:
                        if st.button("Cadrer la zone rouge", key=f"suggest_crop_{file_key}"):
                            st.session_state[crop_coords_key] = suggested_coords
                            st.session_state[crop_version_key] = st.session_state.get(crop_version_key, 0) + 1
                    with reset_col:
                        if st.button("Voir la photo entière", key=f"reset_crop_{file_key}"):
                            st.session_state[crop_coords_key] = full_coords
                            st.session_state[crop_version_key] = st.session_state.get(crop_version_key, 0) + 1
                    st.caption("Cadrage initial proposé automatiquement. Vérifiez le cadre rouge et ajustez-le si nécessaire.")
                cropped_img, crop_box = st_cropper(
                    image,
                    realtime_update=True,
                    default_coords=st.session_state[crop_coords_key],
                    box_color="#DC2626",
                    aspect_ratio=None,
                    return_type="both",
                    should_resize_image=True,
                    key=f"cropper_v2_{file_key}_{st.session_state.get(crop_version_key, 0)}",
                )
                # The widget is resized for display, but its crop is taken from
                # the original photo. Keep the analysis preview bounded so
                # Grad-CAM does not allocate a full-resolution overlay.
                analysis_img = cropped_img.copy()
                analysis_img.thumbnail((1024, 1024))
                crop_fraction = (crop_box["width"] * crop_box["height"]) / (image.width * image.height)
                if crop_fraction > 0.8:
                    st.warning(
                        "Le cadre rouge couvre presque toute la photo. Glissez ses bords pour ne garder "
                        "que le panneau, puis attendez la nouvelle analyse. Les scores sur la scène entière "
                        "peuvent désigner un autre panneau."
                    )

            with col_result:
                st.markdown('<div class="cr-card-label">2 · Classement Top 3, Grad-CAM & Doute (F2–F4)</div>', unsafe_allow_html=True)

                clf = load_classifier(selected_model)
                t0 = time.perf_counter()
                preds, doubt = predict_with_doubt(clf, analysis_img, k=3)
                gradcam_img = None
                if show_gradcam and not doubt.is_doubt:
                    hm, _, _, _ = compute_gradcam(clf, analysis_img, target_class=preds[0].label_idx)
                    gradcam_img = overlay_gradcam(analysis_img, hm, alpha=cam_alpha)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                top1 = preds[0]

                if doubt.is_doubt:
                    guidance = (
                        "Le cadre rouge couvre presque toute la photo. Resserrez-le autour du panneau avant "
                        "d'interpréter les scores."
                        if crop_fraction > 0.8
                        else "Si la photo contient un des 10 panneaux pris en charge, cadrez-le plus serré. "
                             "Sinon, ignorez les scores du modèle : ils ne prouvent pas la présence d’un panneau."
                    )
                    st.markdown(
                        f'<div class="cr-card-doubt">'
                        f'<div class="cr-card-label" style="color:#B45309;">Signalement de doute (F4)</div>'
                        f'<div style="font-size:0.95rem; font-weight:600; color:#78350F; margin-bottom:0.35rem;">'
                        f'Aucun panneau reconnu de manière fiable</div>'
                        f'<div style="font-size:0.84rem; color:#92400E; margin-bottom:0.5rem;">{guidance}</div>'
                        f'<div class="cr-meta-row">'
                        f'<span class="cr-badge cr-badge-warn">Confiance : {doubt.max_prob*100:.1f} % (seuil {doubt.prob_threshold*100:.1f} %)</span>'
                        f'<span class="cr-badge cr-badge-warn">Énergie : {doubt.energy:.2f} (seuil {doubt.energy_threshold:.2f})</span>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="cr-card">'
                        f'<div class="cr-card-label">Prédiction principale</div>'
                        f'<div class="cr-primary-title">{top1.label_fr}</div>'
                        f'<div class="cr-meta-row">'
                        f'<span class="cr-badge cr-badge-score">{top1.score * 100:.2f} %</span>'
                        f'<span class="cr-badge">GTSRB #{top1.gtsrb_id}</span>'
                        f'<span class="cr-badge">Énergie {doubt.energy:.2f}</span>'
                        f'<span class="cr-badge">{elapsed_ms:.1f} ms</span>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )

                img_c1, img_c2 = st.columns(2, gap="medium")
                img_c1.image(analysis_img, caption="Zone analysée (F1)", use_container_width=True)
                if gradcam_img is not None:
                    img_c2.image(gradcam_img, caption="Superposition Grad-CAM (F3)", use_container_width=True)
                elif doubt.is_doubt and show_gradcam:
                    img_c2.caption("Grad-CAM masqué : aucune prédiction fiable à expliquer.")

                rows_html = []
                for p in preds:
                    pct = p.score * 100.0
                    name_cls = "cr-rank-name" if p.rank == 1 else "cr-rank-name-muted"
                    bar_cls = "cr-bar-fill-top" if p.rank == 1 else "cr-bar-fill-sub"
                    rows_html.append(
                        f'<div>'
                        f'<div class="cr-rank-head">'
                        f'<span class="{name_cls}">{p.rank}. {p.label_fr} '
                        f'<span style="color:#94A3B8; font-weight:400;">· ID {p.gtsrb_id}</span></span>'
                        f'<span class="cr-rank-pct">{pct:.2f} %</span>'
                        f'</div>'
                        f'<div class="cr-bar-track">'
                        f'<div class="{bar_cls}" style="width: {max(pct, 0.8):.2f}%;"></div>'
                        f'</div></div>'
                    )

                ranking_html = (
                    f'<div class="cr-card" style="margin-top:0.8rem;">'
                    f'<div class="cr-card-label">Distribution des 3 classes les plus probables (F2)</div>'
                    f'<div class="cr-rank-list">{"".join(rows_html)}</div>'
                    f'</div>'
                )
                if doubt.is_doubt:
                    with st.expander("Scores bruts non validés (diagnostic)", expanded=False):
                        st.caption("Le modèle répartit toujours ses scores entre 10 classes, même si la photo ne contient aucun panneau.")
                        st.markdown(ranking_html, unsafe_allow_html=True)
                else:
                    st.markdown(ranking_html, unsafe_allow_html=True)

    with tab_rag:
        st.markdown('<div class="cr-card-label">Assistant réglementaire · NARSA & Code de la route marocain (F6–F8)</div>', unsafe_allow_html=True)
        retriever = load_retriever()
        if retriever is None:
            st.markdown(
                '<div class="cr-error">Index RAG non construit. Exécutez <code>python scripts/build_rag_index.py</code>.</div>',
                unsafe_allow_html=True,
            )
        else:
            meta = retriever.meta
            st.markdown(
                f'<div class="cr-meta-row" style="margin-bottom:0.9rem;">'
                f'<span class="cr-badge">{meta.get("num_documents", 0)} documents officiels</span>'
                f'<span class="cr-badge">{meta.get("num_chunks", 0)} passages indexés</span>'
                f'<span class="cr-badge">{meta.get("embedding_model", "")}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            q_col, k_col = st.columns([3.2, 0.8])
            with q_col:
                rag_query = st.text_input(
                    "Poser une question sur le Code de la route marocain",
                    placeholder="Ex. Quelle est la différence entre un carrefour à sens giratoire et un rond-point ?",
                )
            with k_col:
                top_k = st.selectbox("Passages", options=[3, 5, 8], index=1)

            if rag_query.strip():
                answerer = CitedRAGAnswerer(retriever)
                t0 = time.perf_counter()
                rag_res = answerer.answer(rag_query, top_k=top_k)
                rag_ms = (time.perf_counter() - t0) * 1000.0

                if not rag_res.found:
                    st.markdown(
                        f'<div class="cr-card-doubt">'
                        f'<div class="cr-card-label" style="color:#B45309;">Absence d\'information dans le corpus (F8)</div>'
                        f'<div style="font-size:0.92rem; font-weight:600; color:#78350F; margin-bottom:0.3rem;">Information non trouvée</div>'
                        f'<div style="font-size:0.86rem; color:#92400E;">{rag_res.answer_fr}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    cited_documents = len({citation["doc_id"] for citation in rag_res.citations})
                    st.markdown(
                        f'<div class="cr-card">'
                        f'<div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:0.5rem;">'
                        f'<span class="cr-card-label" style="margin:0;">Réponse sourcée (F7)</span>'
                        f'<span class="cr-badge cr-badge-score">{rag_ms:.0f} ms · {cited_documents} document(s) cité(s)</span>'
                        f'</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(rag_res.answer_fr)

                if rag_res.passages:
                    with st.expander(f"Passages officiels consultables ({len(rag_res.passages)}) — F6", expanded=rag_res.found):
                        for p in rag_res.passages:
                            st.markdown(
                                f'<div class="cr-card">'
                                f'<div style="display:flex; justify-content:space-between; align-items:baseline; gap:0.75rem; margin-bottom:0.35rem;">'
                                f'<span style="font-weight:600; font-size:0.95rem; color:#0F172A;">#{p.rank} · {p.title}</span>'
                                f'<span class="cr-badge cr-badge-score">Score {p.score:.3f}</span>'
                                f'</div>'
                                f'<div class="cr-meta-row" style="margin-bottom:0.55rem;">'
                                f'<span class="cr-badge">{p.organization}</span>'
                                f'<span class="cr-badge">{p.publication_date}</span>'
                                f'<span class="cr-badge">{p.page_or_section}</span>'
                                f'</div>'
                                f'<div style="font-size:0.88rem; color:#334155; line-height:1.6;">{p.text}</div>'
                                f'<div style="margin-top:0.45rem; font-size:0.78rem;"><a href="{p.url}" target="_blank" style="color:#1D4ED8; text-decoration:none;">Consulter la source officielle →</a></div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

    with tab_compare:
        if len(comp_data) >= 2:
            cnn, res = comp_data[0], comp_data[1]
            err_drop = int(round((1 - res["total_errors"] / max(cnn["total_errors"], 1)) * 100))
            st.markdown(
                f'<div class="cr-kpi-grid">'
                f'<div class="cr-kpi"><div class="cr-card-label">ResNet18 pré-entraîné</div><div class="cr-kpi-val">{res["test_f1_macro"]:.4f}</div><div class="cr-kpi-sub">F1 macro test (objectif ≥ 0,95)</div></div>'
                f'<div class="cr-kpi"><div class="cr-card-label">CNN from scratch</div><div class="cr-kpi-val">{cnn["test_f1_macro"]:.4f}</div><div class="cr-kpi-sub">F1 macro test (objectif ≥ 0,90)</div></div>'
                f'<div class="cr-kpi"><div class="cr-card-label">Réduction des erreurs</div><div class="cr-kpi-val">-{err_drop} %</div><div class="cr-kpi-sub">{cnn["total_errors"]} → {res["total_errors"]} sur 4 560 images</div></div>'
                f'<div class="cr-kpi"><div class="cr-card-label">Latence d\'inférence</div><div class="cr-kpi-val">{cnn["avg_inference_ms"]:.1f}–{res["avg_inference_ms"]:.1f} ms</div><div class="cr-kpi-sub">Par image sur GPU (seuil C8 &lt; 30 s)</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            summary_df = pd.DataFrame([
                {"Critère": "Test F1 macro", "CNN from scratch (Marwan)": f"{cnn['test_f1_macro']:.4f}", "ResNet18 pré-entraîné (Chaymae)": f"{res['test_f1_macro']:.4f}"},
                {"Critère": "Test Accuracy", "CNN from scratch (Marwan)": f"{cnn['test_accuracy']*100:.2f} %", "ResNet18 pré-entraîné (Chaymae)": f"{res['test_accuracy']*100:.2f} %"},
                {"Critère": "Erreurs totales (/ 4 560)", "CNN from scratch (Marwan)": str(cnn["total_errors"]), "ResNet18 pré-entraîné (Chaymae)": str(res["total_errors"])},
                {"Critère": "Confusions limites 30 / 50 / 80", "CNN from scratch (Marwan)": str(cnn["speed_limit_errors_30_50_80"]), "ResNet18 pré-entraîné (Chaymae)": str(res["speed_limit_errors_30_50_80"])},
                {"Critère": "Paramètres entraînables", "CNN from scratch (Marwan)": f"{cnn['trainable_params']:,}", "ResNet18 pré-entraîné (Chaymae)": f"{res['trainable_params']:,}"},
                {"Critère": "Taille checkpoint (.pt)", "CNN from scratch (Marwan)": f"{cnn['checkpoint_size_mb']:.2f} Mo", "ResNet18 pré-entraîné (Chaymae)": f"{res['checkpoint_size_mb']:.2f} Mo"},
                {"Critère": "Latence moyenne / image", "CNN from scratch (Marwan)": f"{cnn['avg_inference_ms']:.2f} ms", "ResNet18 pré-entraîné (Chaymae)": f"{res['avg_inference_ms']:.2f} ms"},
            ])
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2, gap="large")
            cm_cnn = PROJECT_ROOT / "reports" / "cnn_scratch_confusion_matrix.png"
            cm_res = PROJECT_ROOT / "reports" / "pretrained_confusion_matrix.png"
            if cm_cnn.exists():
                c1.image(str(cm_cnn), caption="Matrice de confusion — CNN from scratch", use_container_width=True)
            if cm_res.exists():
                c2.image(str(cm_res), caption="Matrice de confusion — ResNet18 pré-entraîné", use_container_width=True)

    with tab_external:
        md_20 = PROJECT_ROOT / "reports" / "hard_images_eval_20.md"
        md_50 = PROJECT_ROOT / "reports" / "external_eval_50.md"
        md_crop = PROJECT_ROOT / "reports" / "external_crop_comparison.md"
        if md_20.exists():
            st.markdown(md_20.read_text(encoding="utf-8"))
        st.markdown("---")
        if md_50.exists():
            st.markdown(md_50.read_text(encoding="utf-8"))
        if md_crop.exists():
            st.markdown("---")
            st.markdown(md_crop.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
