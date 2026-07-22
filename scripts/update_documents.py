# Met à jour les données brutes en relançant le scraping.
# Lancer : python scripts/update_documents.py
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.scraping.scraper import run
if __name__ == "__main__":
    run()
