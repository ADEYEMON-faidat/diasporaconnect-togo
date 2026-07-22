# Ingestion complète : scraping PUIS construction de l'index.
# Lancer : python scripts/ingest.py
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.scraping.scraper import run as scraper_run
from app.rag.pipeline import run as pipeline_run
if __name__ == "__main__":
    print(">>> 1/2 — Scraping des sites d'ambassades")
    scraper_run()
    print("\n>>> 2/2 — Construction de la base vectorielle")
    pipeline_run()
