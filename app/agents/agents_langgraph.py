# ============================================================
# Phase 2 — Architecture Agentic AI (7 agents / LangGraph)
# Lancer :  python -m app.agents.agents_langgraph
# ============================================================

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import operator
from typing import TypedDict, Annotated, List

from langgraph.graph import StateGraph, END

from app.rag.retrieval import build_llm, build_retriever


# ── État partagé entre les agents ────────────────────────────
class EtatDiaspora(TypedDict):
    question_originale: str
    langue_detectee: str
    question_traduite: str
    domaine: str
    chunks_trouves: List[str]
    sources: List[dict]
    reponse_brute: str
    reponse_finale: str
    est_urgence: bool
    alerte_envoyee: bool
    etapes: Annotated[List[str], operator.add]


# ── AGENT 1 — SUPERVISEUR ────────────────────────────────────
def agent_superviseur(etat):
    print("\n[SUPERVISEUR] Analyse de la requête...")
    q = etat["question_originale"].lower()
    mots_urgence = ['bloqué', 'urgence', 'danger', 'crise', 'rapatriement',
                    'arrêté', 'blessé', 'accident', 'perdu', 'volé', 'mort']
    mots_eco = ['transfert', 'argent', 'envoyer', 'wave', 'western union', 'investir',
                'entreprise', 'apim', 'microfinance', 'salaire', 'diplôme', 'travail', 'emploi']
    mots_consul = ['passeport', 'visa', 'légalisation', 'acte', 'mariage', 'naissance',
                   'consulat', 'ambassade', 'carte consulaire']
    est_urgence = any(m in q for m in mots_urgence)
    est_eco = any(m in q for m in mots_eco)
    est_consul = any(m in q for m in mots_consul)
    if est_urgence:      domaine = "urgence"
    elif est_eco and est_consul: domaine = "mixte"
    elif est_eco:        domaine = "economique"
    else:                domaine = "consulaire"
    print(f"  → Domaine : {domaine} | Urgence : {est_urgence}")
    return {"domaine": domaine, "est_urgence": est_urgence,
            "etapes": [f"[Superviseur] Domaine={domaine}, Urgence={est_urgence}"]}


# ── AGENT 2 — LANGUE ─────────────────────────────────────────
def agent_langue(etat, llm):
    print("\n[LANGUE] Détection de la langue...")
    q = etat["question_originale"]
    if any(m in q.lower() for m in ['how', 'what', 'when', 'where', 'my', 'can i']):
        langue = "EN"
    elif any(m in q.lower() for m in ['ŋ', 'ɖ', 'ƒ', 'wo', 'nye']):
        langue = "EWE"
    else:
        langue = "FR"
    if langue != "FR":
        q_fr = llm.invoke(f"Traduis cette question en français :\nQuestion : {q}\nTraduction :").strip()
        print(f"  → {langue} → traduit en FR")
    else:
        q_fr = q
        print("  → FR (pas de traduction)")
    return {"langue_detectee": langue, "question_traduite": q_fr,
            "etapes": [f"[Langue] Langue={langue}"]}


# ── AGENT 3 — RECHERCHE ──────────────────────────────────────
def agent_recherche(etat, retriever):
    print("\n[RECHERCHE] Recherche dans ChromaDB...")
    q = etat.get("question_traduite") or etat["question_originale"]
    docs = retriever.invoke(q)
    chunks = [d.page_content for d in docs]
    sources = [d.metadata for d in docs]
    print(f"  → {len(chunks)} chunks récupérés")
    return {"chunks_trouves": chunks, "sources": sources,
            "etapes": [f"[Recherche] {len(chunks)} chunks trouvés"]}


# ── AGENT 4 — SYNTHÈSE ───────────────────────────────────────
def agent_synthese(etat, llm):
    print("\n[SYNTHÈSE] Génération de la réponse...")
    contexte = "\n\n".join(etat["chunks_trouves"]) if etat["chunks_trouves"] else "Aucune information trouvée."
    q = etat["question_originale"]
    prompt = f"""Tu es DiasporaConnect, l'assistant consulaire du MAE Togo.
Réponds uniquement à partir du contexte ci-dessous. Si l'information n'est pas disponible, dis-le.
Sois précis, clair et bienveillant. Réponds dans la langue de la question.

Contexte :
{contexte}

Question : {q}

Réponse :"""
    reponse = llm.invoke(prompt).strip()
    return {"reponse_brute": reponse, "etapes": ["[Synthèse] Réponse générée"]}


# ── AGENT 5 — ÉCONOMIQUE ─────────────────────────────────────
def agent_economique(etat, llm):
    print("\n[ÉCONOMIQUE] Enrichissement économique...")
    q = etat["question_originale"].lower()
    enr = ""
    if any(m in q for m in ['transfert', 'envoyer', 'argent', 'wave', 'western union']):
        enr = ("\n💰 Transferts vers le Togo :\n"
               "• Wave : frais ~1%, immédiat\n• Western Union : 3-8%, 0-3 jours\n"
               "• Mobile Money : ~2%, immédiat\nℹ️ Comparez toujours les frais.")
    elif any(m in q for m in ['investir', 'entreprise', 'apim']):
        enr = ("\n🏢 Investissement au Togo :\n"
               "• APIM : guichet unique (création en 24h)\n"
               "• Code des investissements : exonérations possibles")
    reponse = etat["reponse_brute"] + ("\n\n" + enr if enr else "")
    return {"reponse_finale": reponse, "etapes": ["[Économique] Enrichissement appliqué"]}


# ── AGENT 6 — ALERTE ─────────────────────────────────────────
def agent_alerte(etat):
    print("\n[ALERTE] ⚠️ Urgence détectée !")
    message = ("🆘 URGENCE CONSULAIRE\n\n"
               "Contactez immédiatement l'ambassade togolaise la plus proche.\n"
               "En cas de danger immédiat : 112 (Europe) / 911 (USA).\n"
               "Signalez votre situation à la Direction des Togolais de l'Étranger.\n"
               "(Coordonnées officielles : site du MAE Togo.)")
    actuelle = etat.get("reponse_finale") or etat.get("reponse_brute", "")
    print("  → (Simulation) alerte envoyée")
    return {"reponse_finale": message + "\n\n" + actuelle, "alerte_envoyee": True,
            "etapes": ["[Alerte] Message d'urgence ajouté"]}


# ── AGENT 7 — MÉMOIRE ────────────────────────────────────────
def agent_memoire(etat):
    print("\n[MÉMOIRE] Finalisation...")
    reponse = etat.get("reponse_finale") or etat.get("reponse_brute", "")
    if etat.get("sources"):
        vus, uniques = set(), []
        for s in etat["sources"]:
            cle = f"{s.get('pays','?')} — {s.get('categorie','?')}"
            if cle not in vus:
                uniques.append(cle); vus.add(cle)
        reponse += "\n\n---\n**Sources :**\n" + "\n".join(f"  📎 {s}" for s in uniques)
    return {"reponse_finale": reponse, "etapes": ["[Mémoire] Réponse finalisée"]}


# ── CONSTRUCTION DU GRAPHE ───────────────────────────────────
def construire_graphe():
    llm = build_llm()
    retriever = build_retriever()

    g = StateGraph(EtatDiaspora)
    g.add_node("superviseur", lambda e: agent_superviseur(e))
    g.add_node("langue",      lambda e: agent_langue(e, llm))
    g.add_node("recherche",   lambda e: agent_recherche(e, retriever))
    g.add_node("synthese",    lambda e: agent_synthese(e, llm))
    g.add_node("economique",  lambda e: agent_economique(e, llm))
    g.add_node("alerte",      lambda e: agent_alerte(e))
    g.add_node("memoire",     lambda e: agent_memoire(e))

    g.set_entry_point("superviseur")
    g.add_edge("superviseur", "langue")
    g.add_edge("langue", "recherche")
    g.add_edge("recherche", "synthese")

    def routage(etat):
        if etat.get("est_urgence"): return "alerte"
        if etat.get("domaine") in ["economique", "mixte"]: return "economique"
        return "memoire"

    g.add_conditional_edges("synthese", routage,
                            {"alerte": "alerte", "economique": "economique", "memoire": "memoire"})
    g.add_edge("alerte", "memoire")
    g.add_edge("economique", "memoire")
    g.add_edge("memoire", END)
    return g.compile()


def chatbot_agentique():
    print("\n" + "█"*55)
    print("  DiasporaConnect Togo — Phase 2 : Agentic AI (7 agents)")
    print("  Tapez 'quitter' pour arrêter")
    print("█"*55)
    app = construire_graphe()
    print(" Graphe LangGraph compilé.\n")
    while True:
        q = input("\nVous : ").strip()
        if not q:
            continue
        if q.lower() in ['quitter', 'exit', 'q']:
            print(" À bientôt !")
            break
        etat0 = {"question_originale": q, "langue_detectee": "", "question_traduite": "",
                 "domaine": "", "chunks_trouves": [], "sources": [], "reponse_brute": "",
                 "reponse_finale": "", "est_urgence": False, "alerte_envoyee": False, "etapes": []}
        res = app.invoke(etat0)
        print("\n" + "═"*55)
        print("🤖 DiasporaConnect (Agentic AI) :")
        print("═"*55)
        print(res["reponse_finale"])
        print(f"\n📊 Agents activés : {' → '.join(res['etapes'])}")


if __name__ == "__main__":
    chatbot_agentique()
