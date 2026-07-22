# ============================================================
# DiasporaConnect Togo — Interface Streamlit v4
# + Authentification (bcrypt/SQLite)
# + Historisation des conversations par utilisateur
# + Page Statistiques (questions fréquentes)
# pip install streamlit langchain-ollama langchain-chroma sentence-transformers bcrypt
# Lancer : streamlit run app_streamlit.py
# ============================================================

import streamlit as st
from chromadb.utils import embedding_functions
import chromadb
from typing import List
from collections import Counter
import os
import base64
import html
import pandas as pd

import db  # notre module de base de données (db.py, même dossier)

# ── IMPORTS TOLÉRANTS (LangChain 1.x, sinon 0.3) ─────────────
try:
    from langchain_ollama import OllamaLLM as Ollama
except ImportError:
    from langchain_community.llms import Ollama

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

try:
    from langchain_core.embeddings import Embeddings
except ImportError:
    from langchain.embeddings.base import Embeddings

# ── CONFIGURATION ─────────────────────────────────────────────
CHROMA_DIR      = r"c:\Users\fadeyemon\Desktop\Cours Data\chroma_db"
COLLECTION_NAME = "ambassades_togo"
OLLAMA_MODEL    = "mistral"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
TOP_K           = 3

db.init_db()  # crée les tables si besoin (au premier lancement)

# ── LOGO PIE ──────────────────────────────────────────────────
LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo_pie.png")
LOGO_OK   = os.path.exists(LOGO_PATH)
AVATAR_BOT = LOGO_PATH if LOGO_OK else "🐦"

def _logo_b64() -> str:
    if not LOGO_OK:
        return ""
    with open(LOGO_PATH, "rb") as f:
        return base64.b64encode(f.read()).decode()

_B64 = _logo_b64()
def logo_img(size: int) -> str:
    if LOGO_OK:
        return (f'<img src="data:image/png;base64,{_B64}" '
                f'style="height:{size}px;width:{size}px;border-radius:50%;'
                f'vertical-align:middle;">')
    return "🐦"

# ── PAGE ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="DiasporaConnect Togo",
    page_icon="🇹🇬",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── STYLE ─────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background: #F6F7F9; }
    .block-container { padding-top: 2.2rem; max-width: 820px; }

    /* Sidebar sombre */
    section[data-testid="stSidebar"] > div { background: #0B3D2E; }
    section[data-testid="stSidebar"] * { color: #E9F1EC !important; }
    .side-logo { display:flex; align-items:center; gap:.6rem; padding:.2rem 0 1rem 0; }
    .side-logo .txt-title { font-size:1.1rem; font-weight:700; line-height:1.1; }
    .side-logo .txt-sub   { font-size:.78rem; opacity:.75; }
    .side-section { font-size:.72rem; letter-spacing:.08em; text-transform:uppercase;
        opacity:.6; margin:1.1rem 0 .4rem 0; }
    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.14);
        border-radius:10px; text-align:left; font-weight:500; }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(255,255,255,.14); border-color: rgba(255,255,255,.30); }
    .profile { display:flex; align-items:center; gap:.6rem;
        border-top:1px solid rgba(255,255,255,.12); margin-top:1rem; padding-top:.9rem; }
    .profile .circle { width:38px; height:38px; border-radius:50%; background:#C8A84B;
        color:#0B3D2E !important; display:flex; align-items:center; justify-content:center;
        font-weight:700; font-size:.85rem; }
    .profile .p-name { font-size:.85rem; font-weight:600; line-height:1.1; }
    .profile .p-sub  { font-size:.74rem; opacity:.7; }

    /* Zone principale */
    .topbar { display:flex; align-items:center; gap:.7rem; padding-bottom:.8rem;
        margin-bottom:1rem; border-bottom:1px solid #E6E8EB; }
    .topbar .t-title { font-size:1.15rem; font-weight:700; color:#0B3D2E; }
    .topbar .t-sub   { font-size:.82rem; color:#8A94A0; margin-left:auto; }

    [data-testid="stChatMessage"] { background:#FFFFFF; border:1px solid #E6E8EB;
        border-radius:14px; padding:.3rem .7rem; box-shadow:0 1px 2px rgba(16,24,40,.04); }

    .user-row { display:flex; justify-content:flex-end; margin:.5rem 0; }
    .user-bubble { background:#006B3F; color:#FFFFFF; padding:.7rem 1rem;
        border-radius:14px 14px 4px 14px; max-width:80%; font-weight:500;
        box-shadow:0 1px 2px rgba(16,24,40,.10); }

    .src-tag { display:inline-block; background:#FDF8EC; border:1px solid #E3D2A0;
        color:#8B6914; padding:.16rem .55rem; border-radius:20px; font-size:.74rem;
        margin:.3rem .2rem 0 0; }

    .welcome { text-align:center; padding:2rem 1rem; color:#8A94A0; }
    .welcome h3 { color:#0B3D2E; }
    .disclaimer { text-align:center; color:#A0A8B2; font-size:.78rem; margin-top:.6rem; }

    /* Écran de connexion */
    .auth-head { text-align:center; margin:1rem 0 1.4rem 0; }
    .auth-head .a-title { font-size:1.6rem; font-weight:700; color:#0B3D2E; }
    .auth-head .a-sub   { color:#8A94A0; font-size:.9rem; }

    footer { visibility:hidden; }
    #MainMenu { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ── EMBEDDING / RAG ───────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embedding_fn():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL)

class ChromaEmbedding(Embeddings):
    def __init__(self, ef): self._ef = ef
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._ef(texts)
    def embed_query(self, text: str) -> List[float]:
        return self._ef([text])[0]

PROMPT_TEMPLATE = """Tu es DiasporaConnect, l'assistant consulaire officiel du Ministère des Affaires Étrangères du Togo.
Tu aides les citoyens togolais de la diaspora avec leurs démarches consulaires.

Règles :
- Réponds UNIQUEMENT à partir du contexte fourni ci-dessous.
- Si l'information n'est pas dans le contexte, dis :
  "Je n'ai pas cette information dans ma base. Contactez directement l'ambassade concernée."
- Sois clair, précis et bienveillant. Utilise des listes à puces quand c'est pertinent.
- Réponds dans la langue de la question.

Contexte :
{context}

Question : {question}

Réponse :"""

@st.cache_resource(show_spinner=False)
def load_rag():
    try:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        col = client.get_collection(COLLECTION_NAME)
        nb = col.count()
        if nb == 0:
            return None, None, 0, "ChromaDB vide — relance pipeline_v3.py"
        embeddings  = ChromaEmbedding(get_embedding_fn())
        vectorstore = Chroma(collection_name=COLLECTION_NAME,
                             embedding_function=embeddings, persist_directory=CHROMA_DIR)
        retriever = vectorstore.as_retriever(search_type="similarity",
                                             search_kwargs={"k": TOP_K})
        llm = Ollama(model=OLLAMA_MODEL, temperature=0.1, num_predict=512)
        return retriever, llm, nb, "ok"
    except Exception as e:
        return None, None, 0, str(e)

def recuperer_contexte(retriever, question: str):
    docs = retriever.invoke(question)
    contexte = "\n\n".join(d.page_content for d in docs) if docs else "Aucune information trouvée."
    sources, cats = [], []
    for d in docs:
        m = d.metadata
        cats.append(m.get("categorie", "Général"))
        cle = f"{m.get('pays','?')} — {m.get('categorie','?')}"
        if cle not in sources:
            sources.append(cle)
    categorie = Counter(cats).most_common(1)[0][0] if cats else "Général"
    return contexte, sources, categorie

def bulle_user(texte: str):
    st.markdown(f'<div class="user-row"><div class="user-bubble">{html.escape(texte)}</div></div>',
                unsafe_allow_html=True)

def tags_sources(sources):
    if sources:
        tags = " ".join(f'<span class="src-tag">📎 {s}</span>' for s in sources)
        st.markdown(tags, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PORTE D'ENTRÉE : AUTHENTIFICATION
# ══════════════════════════════════════════════════════════════
def page_authentification():
    st.markdown(
        f'<div class="auth-head">{logo_img(56)}'
        f'<div class="a-title">DiasporaConnect Togo</div>'
        f'<div class="a-sub">Connectez-vous pour accéder à l\'assistant consulaire</div></div>',
        unsafe_allow_html=True)

    onglet_co, onglet_inscr = st.tabs(["Connexion", "Créer un compte"])

    with onglet_co:
        u = st.text_input("Nom d'utilisateur", key="login_user")
        p = st.text_input("Mot de passe", type="password", key="login_pw")
        if st.button("Se connecter", use_container_width=True, type="primary"):
            user = db.authenticate(u, p)
            if user:
                st.session_state["user"] = user
                st.session_state["messages"] = db.get_history(user["id"])
                st.rerun()
            else:
                st.error("Nom d'utilisateur ou mot de passe incorrect.")

    with onglet_inscr:
        nu = st.text_input("Nom d'utilisateur", key="reg_user")
        nom = st.text_input("Nom complet (optionnel)", key="reg_nom")
        pays = st.text_input("Pays de résidence (optionnel)", key="reg_pays")
        np1 = st.text_input("Mot de passe", type="password", key="reg_pw")
        if st.button("Créer mon compte", use_container_width=True):
            ok, res = db.create_user(nu, np1, nom=nom, pays=pays)
            if ok:
                st.success("Compte créé ! Connectez-vous dans l'onglet « Connexion ».")
            else:
                st.error(res)

if "user" not in st.session_state:
    page_authentification()
    st.stop()

user = st.session_state["user"]
if "messages" not in st.session_state:
    st.session_state["messages"] = db.get_history(user["id"])


# ══════════════════════════════════════════════════════════════
# SIDEBAR (utilisateur connecté)
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        f'<div class="side-logo">{logo_img(40)}'
        f'<div><div class="txt-title">DiasporaConnect</div>'
        f'<div class="txt-sub">Assistant consulaire</div></div></div>',
        unsafe_allow_html=True)

    menu = st.radio("Menu", ["💬 Assistant", "📊 Statistiques"],
                    label_visibility="collapsed")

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

    # Carte profil (utilisateur réel)
    nom_affiche = user.get("nom") or user["username"]
    initiales = "".join(w[0] for w in nom_affiche.split()[:2]).upper() or "U"
    sous_titre = user.get("pays") or "Diaspora togolaise"
    st.markdown(
        f'<div class="profile"><div class="circle">{html.escape(initiales)}</div>'
        f'<div><div class="p-name">{html.escape(nom_affiche)}</div>'
        f'<div class="p-sub">{html.escape(sous_titre)}</div></div></div>',
        unsafe_allow_html=True)

    if st.button("🚪  Se déconnecter", use_container_width=True):
        for k in ["user", "messages"]:
            st.session_state.pop(k, None)
        st.rerun()


# ══════════════════════════════════════════════════════════════
# PAGE 2 : STATISTIQUES
# ══════════════════════════════════════════════════════════════
if menu == "📊 Statistiques":
    st.markdown(
        f'<div class="topbar">{logo_img(34)}'
        f'<span class="t-title">Statistiques d\'usage</span>'
        f'<span class="t-sub">📊 Tableau de bord</span></div>',
        unsafe_allow_html=True)

    total = db.count_messages()
    st.metric("Questions posées (tous utilisateurs)", total)

    if total == 0:
        st.info("Aucune donnée pour le moment. Posez des questions à l'assistant "
                "pour alimenter les statistiques.")
    else:
        st.markdown("#### Répartition par catégorie")
        cats = db.stats_par_categorie()
        df_cat = pd.DataFrame(cats, columns=["Catégorie", "Nombre"]).set_index("Catégorie")
        st.bar_chart(df_cat)

        st.markdown("#### Questions les plus fréquentes")
        top = db.stats_top_questions(10)
        df_top = pd.DataFrame(
            [{"Question": q, "Nombre": n} for q, n in top]
        )
        st.dataframe(df_top, use_container_width=True, hide_index=True)

    st.stop()


# ══════════════════════════════════════════════════════════════
# PAGE 1 : ASSISTANT
# ══════════════════════════════════════════════════════════════
with st.spinner("Initialisation du système…"):
    retriever, llm, nb_chunks, statut = load_rag()

st.markdown(
    f'<div class="topbar">{logo_img(34)}'
    f'<span class="t-title">DiasporaConnect Togo</span>'
    f'<span class="t-sub">🇹🇬 Assistant consulaire</span></div>',
    unsafe_allow_html=True)

if statut != "ok":
    st.warning(f"⚠️ {statut}")

# Historique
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

# Saisie
question_en_attente = st.session_state.pop("question_en_attente", None)
saisie = st.chat_input("Écrivez votre question…")
question = question_en_attente or saisie

st.markdown('<div class="disclaimer">Informations à titre indicatif — '
            'vérifiez auprès de l\'ambassade concernée.</div>', unsafe_allow_html=True)

# Traitement
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    bulle_user(question)

    categorie = ""
    with st.chat_message("assistant", avatar=AVATAR_BOT):
        if retriever is None:
            reponse, sources = "❌ Système RAG non initialisé. Lance d'abord pipeline_v3.py.", []
            st.error(reponse)
        else:
            # 1) Recherche dans le corpus
            with st.spinner("🔎 Recherche dans le corpus consulaire…"):
                contexte, sources, categorie = recuperer_contexte(retriever, question)

            prompt_final = PROMPT_TEMPLATE.format(context=contexte, question=question)

            # 2) Indicateur "réflexion" affiché tant que le 1er mot n'est pas arrivé
            placeholder = st.empty()
            placeholder.markdown("🧠 *DiasporaConnect réfléchit…*")
            try:
                def flux():
                    premier = True
                    for chunk in llm.stream(prompt_final):
                        if premier:              # dès le 1er morceau reçu…
                            placeholder.empty()  # …on efface le "réfléchit…"
                            premier = False
                        yield chunk
                reponse = st.write_stream(flux())
            except Exception as e:
                placeholder.empty()
                reponse = f"❌ Erreur : {e}\n\nVérifie qu'Ollama tourne : `ollama serve`"
                st.error(reponse)
                sources = []
            tags_sources(sources)

    st.session_state["messages"].append(
        {"role": "assistant", "content": reponse, "sources": sources})

    # ── Historisation en base ──
    db.save_message(user["id"], question, reponse, categorie, sources)

    if question_en_attente:
        st.rerun()
