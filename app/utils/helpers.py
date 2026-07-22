# ============================================================
# Petites fonctions utilitaires partagées
# ============================================================

import base64
import html
from pathlib import Path


def escape(texte: str) -> str:
    """Échappe le HTML (pour afficher du texte utilisateur en toute sécurité)."""
    return html.escape(texte or "")


def image_base64(path) -> str:
    """Encode une image en base64 (pour l'intégrer dans du HTML/Markdown)."""
    p = Path(path)
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()


def pays_depuis_url(url: str) -> str:
    """Identifie le pays d'une ambassade depuis l'URL de son site."""
    if not isinstance(url, str):
        return "Inconnu"
    u = url.lower()
    if "abudhabi" in u: return "Émirats Arabes Unis"
    if "usa" in u:      return "États-Unis"
    if "visahq" in u:   return "Congo Brazzaville"
    if "berlin" in u:   return "Allemagne"
    return "Autre"
