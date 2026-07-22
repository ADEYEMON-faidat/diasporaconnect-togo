# Construit la base vectorielle à partir du CSV nettoyé/brut.
# Lancer : python scripts/build_index.py
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.rag.pipeline import run
if __name__ == "__main__":
    run()
