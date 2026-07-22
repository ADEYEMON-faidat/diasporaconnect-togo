# ============================================================
# Pages de l'interface (Streamlit)
# ============================================================

import streamlit as st
import pandas as pd

from app.utils.helpers import escape
from app.database import db
from app.rag.retrieval import recuperer_contexte, PROMPT_TEMPLATE
from app.ui.components import logo_img, AVATAR_BOT, bulle_user, tags_sources


# ── SIDEBAR ───────────────────────────────────────────────────
def render_sidebar(user) -> str:
    with st.sidebar:
        st.markdown(
            f'<div class="side-logo">{logo_img(40)}'
            f'<div><div class="txt-title">DiasporaConnect</div>'
            f'<div class="txt-sub">Assistant consulaire</div></div></div>',
            unsafe_allow_html=True)

        menu = st.radio("Menu", ["💬 Assistant", "📊 Statistiques"], label_visibility="collapsed")

        if st.button("➕  Nouvelle conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

        if menu == "💬 Assistant":
            st.markdown('<div class="side-section">Suggestions</div>', unsafe_allow_html=True)
            for ex in ["Comment renouveler mon passeport ?",
                       "Quels documents pour un visa ?",
                       "Contacter l'ambassade en Allemagne ?",
                       "Services disponibles aux USA ?"]:
                if st.button(ex, key=f"ex_{ex}", use_container_width=True):
                    st.session_state["question_en_attente"] = ex
                    st.rerun()

        nom = user.get("nom") or user["username"]
        initiales = "".join(w[0] for w in nom.split()[:2]).upper() or "U"
        sous_titre = user.get("pays") or "Diaspora togolaise"
        st.markdown(
            f'<div class="profile"><div class="circle">{escape(initiales)}</div>'
            f'<div><div class="p-name">{escape(nom)}</div>'
            f'<div class="p-sub">{escape(sous_titre)}</div></div></div>',
            unsafe_allow_html=True)

        if st.button("🚪  Se déconnecter", use_container_width=True):
            for k in ["user", "messages"]:
                st.session_state.pop(k, None)
            st.rerun()
    return menu


# ── PAGE STATISTIQUES ────────────────────────────────────────
def render_stats():
    st.markdown(
        f'<div class="topbar">{logo_img(34)}'
        f'<span class="t-title">Statistiques d\'usage</span>'
        f'<span class="t-sub">📊 Tableau de bord</span></div>',
        unsafe_allow_html=True)
    total = db.count_messages()
    st.metric("Questions posées (tous utilisateurs)", total)
    if total == 0:
        st.info("Aucune donnée pour le moment. Posez des questions à l'assistant.")
        return
    st.markdown("#### Répartition par catégorie")
    cats = db.stats_par_categorie()
    df = pd.DataFrame(cats, columns=["Catégorie", "Nombre"]).set_index("Catégorie")
    st.bar_chart(df)
    st.markdown("#### Questions les plus fréquentes")
    top = db.stats_top_questions(10)
    st.dataframe(pd.DataFrame([{"Question": q, "Nombre": n} for q, n in top]),
                 use_container_width=True, hide_index=True)


# ── PAGE ASSISTANT ───────────────────────────────────────────
def render_assistant(retriever, llm, user, statut):
    st.markdown(
        f'<div class="topbar">{logo_img(34)}'
        f'<span class="t-title">DiasporaConnect Togo</span>'
        f'<span class="t-sub">🇹🇬 Assistant consulaire</span></div>',
        unsafe_allow_html=True)
    if statut != "ok":
        st.warning(f"⚠️ {statut}")

    for msg in st.session_state["messages"]:
        if msg["role"] == "user":
            bulle_user(msg["content"])
        else:
            with st.chat_message("assistant", avatar=AVATAR_BOT):
                st.markdown(msg["content"])
                tags_sources(msg.get("sources"))

    if not st.session_state["messages"]:
        st.markdown(
            '<div class="welcome"><h3>👋 Bienvenue</h3>'
            '<p>Posez votre question consulaire ci-dessous,<br>'
            'ou choisissez une suggestion dans le menu de gauche.</p></div>',
            unsafe_allow_html=True)

    question_en_attente = st.session_state.pop("question_en_attente", None)
    saisie = st.chat_input("Écrivez votre question…")
    question = question_en_attente or saisie

    st.markdown('<div class="disclaimer">Informations à titre indicatif — '
                'vérifiez auprès de l\'ambassade concernée.</div>', unsafe_allow_html=True)

    if not question:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    bulle_user(question)

    categorie = ""
    with st.chat_message("assistant", avatar=AVATAR_BOT):
        if retriever is None:
            reponse, sources = "❌ Système RAG non initialisé. Lance d'abord le pipeline.", []
            st.error(reponse)
        else:
            with st.spinner("🔎 Recherche dans le corpus consulaire…"):
                contexte, sources, categorie = recuperer_contexte(retriever, question)
            prompt = PROMPT_TEMPLATE.format(context=contexte, question=question)
            placeholder = st.empty()
            placeholder.markdown("🧠 *DiasporaConnect réfléchit…*")
            try:
                def flux():
                    premier = True
                    for chunk in llm.stream(prompt):
                        if premier:
                            placeholder.empty(); premier = False
                        yield chunk
                reponse = st.write_stream(flux())
            except Exception as e:
                placeholder.empty()
                reponse = f"❌ Erreur : {e}\n\nVérifie qu'Ollama tourne : `ollama serve`"
                st.error(reponse); sources = []
            tags_sources(sources)

    st.session_state["messages"].append(
        {"role": "assistant", "content": reponse, "sources": sources})
    db.save_message(user["id"], question, reponse, categorie, sources)
    if question_en_attente:
        st.rerun()
