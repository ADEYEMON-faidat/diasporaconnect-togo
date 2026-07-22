"""Tests des fonctions pures du pipeline RAG (sans Ollama/ChromaDB)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.rag.pipeline import nettoyer, categorie, chunker

def test_nettoyer_supprime_html():
    assert "<b>" not in nettoyer("Bonjour <b>monde</b>")

def test_nettoyer_vide():
    assert nettoyer("") == "" and nettoyer(None) == ""

def test_categorie_passeport():
    assert categorie("renouvellement de passeport") == "Documents d'identité"

def test_categorie_visa():
    assert categorie("demande de visa et séjour") == "Visa & Immigration"

def test_chunker_texte_court():
    assert chunker("trop court") == []

def test_chunker_decoupe():
    texte = "Phrase. " * 200
    chunks = chunker(texte)
    assert len(chunks) > 1
