# ============================================================
# DiasporaConnect Togo — Point d'entrée Streamlit
# Lancer :  streamlit run app/main.py
# ============================================================

import sys
import pathlib
# Ajoute la racine du projet au path (permet les imports "app.xxx")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import streamlit as st

from app.database import db
from app.rag.retrieval import build_rag
from app.ui.components import inject_css, render_auth
from app.ui.pages import render_sidebar, render_assistant, render_stats

# ── Configuration de la page ─────────────────────────────────
st.set_page_config(page_title="DiasporaConnect Togo", page_icon="🇹🇬",
                   layout="centered", initial_sidebar_state="expanded")

db.init_db()
inject_css()

# ── Chargement du RAG (mis en cache) ─────────────────────────
@st.cache_resource(show_spinner=False)
def load_rag():
    return build_rag()

# ── Porte d'entrée : authentification ────────────────────────
if "user" not in st.session_state:
    render_auth()
    st.stop()

user = st.session_state["user"]
if "messages" not in st.session_state:
    st.session_state["messages"] = db.get_history(user["id"])

# ── Navigation ───────────────────────────────────────────────
menu = render_sidebar(user)

if menu == "📊 Statistiques":
    render_stats()
else:
    with st.spinner("Initialisation du système…"):
        retriever, llm, nb_chunks, statut = load_rag()
    render_assistant(retriever, llm, user, statut)
