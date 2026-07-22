# ============================================================
# Configuration centrale du projet
# Tous les chemins sont RELATIFS à la racine du projet
# (fini les "c:\Users\..." : le projet marche sur toute machine)
# ============================================================

import os
from pathlib import Path

# Charge éventuellement un fichier .env (facultatif)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Racine du projet = dossier qui contient "app/"
# config.py est dans app/utils/  ->  parents[2] = racine
BASE_DIR = Path(__file__).resolve().parents[2]

# ── Dossiers ──────────────────────────────────────────────────
DATA_DIR       = BASE_DIR / "data"
RAW_DIR        = DATA_DIR / "raw"
PROCESSED_DIR  = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
ASSETS_DIR     = BASE_DIR / "assets"

# ── Fichiers ──────────────────────────────────────────────────
CSV_RAW   = RAW_DIR / "ambassades_togo.csv"        # sortie du scraper
CSV_CLEAN = PROCESSED_DIR / "ambassades_clean.csv"  # sortie du nettoyage
CHROMA_DIR = EMBEDDINGS_DIR / "chroma_db"           # base vectorielle
DB_PATH    = DATA_DIR / "diaspora.db"               # comptes + historique
LOGO_PATH  = ASSETS_DIR / "logo_pie.png"            # logo pie

# ── Paramètres (surchageables via variables d'environnement) ──
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "ambassades_togo")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "mistral")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")
TOP_K           = int(os.getenv("TOP_K", "3"))

# Paramètres du pipeline
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
MAX_TEXTE     = int(os.getenv("MAX_TEXTE", "15000"))

# S'assure que les dossiers de données existent
for _d in (RAW_DIR, PROCESSED_DIR, EMBEDDINGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
