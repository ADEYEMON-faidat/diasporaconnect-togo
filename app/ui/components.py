# ============================================================
# Composants d'interface réutilisables (Streamlit)
# ============================================================

import streamlit as st

from app.utils import config
from app.utils.helpers import escape, image_base64
from app.database import db

# ── Logo ──────────────────────────────────────────────────────
LOGO_OK    = config.LOGO_PATH.exists()
AVATAR_BOT = str(config.LOGO_PATH) if LOGO_OK else "🐦"
_B64       = image_base64(config.LOGO_PATH)

def logo_img(size: int) -> str:
    if LOGO_OK:
        return (f'<img src="data:image/png;base64,{_B64}" '
                f'style="height:{size}px;width:{size}px;border-radius:50%;vertical-align:middle;">')
    return "🐦"


# ── CSS ───────────────────────────────────────────────────────
CSS = """
<style>
    .stApp { background: #F6F7F9; }
    .block-container { padding-top: 2.2rem; max-width: 820px; }
    section[data-testid="stSidebar"] > div { background: #0B3D2E; }
    section[data-testid="stSidebar"] * { color: #E9F1EC !important; }
    .side-logo { display:flex; align-items:center; gap:.6rem; padding:.2rem 0 1rem 0; }
    .side-logo .txt-title { font-size:1.1rem; font-weight:700; line-height:1.1; }
    .side-logo .txt-sub { font-size:.78rem; opacity:.75; }
    .side-section { font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; opacity:.6; margin:1.1rem 0 .4rem 0; }
    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.14);
        border-radius:10px; text-align:left; font-weight:500; }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(255,255,255,.14); border-color: rgba(255,255,255,.30); }
    .profile { display:flex; align-items:center; gap:.6rem; border-top:1px solid rgba(255,255,255,.12);
        margin-top:1rem; padding-top:.9rem; }
    .profile .circle { width:38px; height:38px; border-radius:50%; background:#C8A84B; color:#0B3D2E !important;
        display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.85rem; }
    .profile .p-name { font-size:.85rem; font-weight:600; line-height:1.1; }
    .profile .p-sub { font-size:.74rem; opacity:.7; }
    .topbar { display:flex; align-items:center; gap:.7rem; padding-bottom:.8rem; margin-bottom:1rem; border-bottom:1px solid #E6E8EB; }
    .topbar .t-title { font-size:1.15rem; font-weight:700; color:#0B3D2E; }
    .topbar .t-sub { font-size:.82rem; color:#8A94A0; margin-left:auto; }
    [data-testid="stChatMessage"] { background:#FFFFFF; border:1px solid #E6E8EB; border-radius:14px;
        padding:.3rem .7rem; box-shadow:0 1px 2px rgba(16,24,40,.04); }
    .user-row { display:flex; justify-content:flex-end; margin:.5rem 0; }
    .user-bubble { background:#006B3F; color:#FFFFFF; padding:.7rem 1rem; border-radius:14px 14px 4px 14px;
        max-width:80%; font-weight:500; box-shadow:0 1px 2px rgba(16,24,40,.10); }
    .src-tag { display:inline-block; background:#FDF8EC; border:1px solid #E3D2A0; color:#8B6914;
        padding:.16rem .55rem; border-radius:20px; font-size:.74rem; margin:.3rem .2rem 0 0; }
    .welcome { text-align:center; padding:2rem 1rem; color:#8A94A0; }
    .welcome h3 { color:#0B3D2E; }
    .disclaimer { text-align:center; color:#A0A8B2; font-size:.78rem; margin-top:.6rem; }
    .auth-head { text-align:center; margin:1rem 0 1.4rem 0; }
    .auth-head .a-title { font-size:1.6rem; font-weight:700; color:#0B3D2E; }
    .auth-head .a-sub { color:#8A94A0; font-size:.9rem; }
    footer { visibility:hidden; } #MainMenu { visibility:hidden; }
</style>
"""

def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# ── Bulles ────────────────────────────────────────────────────
def bulle_user(texte: str):
    st.markdown(f'<div class="user-row"><div class="user-bubble">{escape(texte)}</div></div>',
                unsafe_allow_html=True)

def tags_sources(sources):
    if sources:
        tags = " ".join(f'<span class="src-tag">📎 {s}</span>' for s in sources)
        st.markdown(tags, unsafe_allow_html=True)


# ── Page d'authentification ──────────────────────────────────
def render_auth():
    st.markdown(
        f'<div class="auth-head">{logo_img(56)}'
        f'<div class="a-title">DiasporaConnect Togo</div>'
        f'<div class="a-sub">Connectez-vous pour accéder à l\'assistant consulaire</div></div>',
        unsafe_allow_html=True)
    onglet_co, onglet_inscr = st.tabs(["Connexion", "Créer un compte"])
    with onglet_co:
        u = st.text_input("Nom d'utilisateur", key="login_user")
        pw = st.text_input("Mot de passe", type="password", key="login_pw")
        if st.button("Se connecter", use_container_width=True, type="primary"):
            user = db.authenticate(u, pw)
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
        pw2 = st.text_input("Mot de passe", type="password", key="reg_pw")
        if st.button("Créer mon compte", use_container_width=True):
            ok, res = db.create_user(nu, pw2, nom=nom, pays=pays)
            if ok:
                st.success("Compte créé ! Connectez-vous dans l'onglet « Connexion ».")
            else:
                st.error(res)
