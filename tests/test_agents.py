"""Tests de la logique de routage des agents (sans LLM)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.agents.agents_langgraph import agent_superviseur

def test_superviseur_detecte_urgence():
    etat = agent_superviseur({"question_originale": "Je suis bloqué, passeport volé !"})
    assert etat["est_urgence"] is True
    assert etat["domaine"] == "urgence"

def test_superviseur_economique():
    etat = agent_superviseur({"question_originale": "Comment envoyer de l'argent au Togo ?"})
    assert etat["domaine"] == "economique"

def test_superviseur_consulaire():
    etat = agent_superviseur({"question_originale": "Renouveler mon passeport"})
    assert etat["domaine"] == "consulaire"
    assert etat["est_urgence"] is False
