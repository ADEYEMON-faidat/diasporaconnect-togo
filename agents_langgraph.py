# ============================================================
# DiasporaConnect Togo — Phase 2 : Architecture Agentic AI
# 7 agents spécialisés orchestrés par LangGraph
# pip install langgraph langchain langchain-community
# ============================================================

from typing import TypedDict, Annotated, List, Optional
from langgraph.graph import StateGraph, END
from langchain_core.prompts import PromptTemplate
from chromadb.utils import embedding_functions
import chromadb
import operator
import re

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

# CONFIGURATION 
CHROMA_DIR      = r"c:\Users\fadeyemon\Desktop\Cours Data\chroma_db"
COLLECTION_NAME = "ambassades_togo"
OLLAMA_MODEL    = "mistral"
TOP_K           = 3

# ── EMBEDDING : multilingual-e5-large (identique au pipeline) ─
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
chroma_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)

class ChromaDefaultEmbedding(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return chroma_ef(texts)
    def embed_query(self, text: str) -> List[float]:
        return chroma_ef([text])[0]


# ══════════════════════════════════════════════════════════════
# ÉTAT PARTAGÉ ENTRE LES AGENTS
# C'est le "tableau blanc" que tous les agents peuvent lire
# et sur lequel ils écrivent leurs résultats
# ══════════════════════════════════════════════════════════════
class EtatDiaspora(TypedDict):
    # Entrée utilisateur
    question_originale : str           # question brute de l'utilisateur
    langue_detectee    : str           # FR, EN, EWE, KAB...
    question_traduite  : str           # question en français pour la recherche

    # Analyse de la requête
    domaine            : str           # consulaire / economique / urgence / mixte
    intention          : str           # renouvellement / visa / transfert / ...

    # Résultats de recherche
    chunks_trouves     : List[str]     # textes récupérés depuis ChromaDB
    sources            : List[dict]    # métadonnées des chunks

    # Génération
    reponse_brute      : str           # réponse générée par Mistral
    reponse_finale     : str           # réponse retraduite si nécessaire

    # Urgence
    est_urgence        : bool          # déclenche l'agent alerte
    alerte_envoyee     : bool          # confirmation d'alerte SMS/email

    # Logs
    etapes             : Annotated[List[str], operator.add]  # trace du workflow


# ══════════════════════════════════════════════════════════════
# INITIALISATION DES OUTILS PARTAGÉS
# ══════════════════════════════════════════════════════════════
def init_outils():
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.1, num_predict=512)

    embeddings  = ChromaDefaultEmbedding()
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )
    return llm, retriever


# ══════════════════════════════════════════════════════════════
# AGENT 1 — SUPERVISEUR
# Analyse la question et planifie le workflow
# ══════════════════════════════════════════════════════════════
def agent_superviseur(etat: EtatDiaspora) -> dict:
    print("\n[SUPERVISEUR] Analyse de la requête...")

    question = etat["question_originale"].lower()

    # Détection du domaine
    mots_urgence = ['bloqué', 'urgence', 'danger', 'crise', 'rapatriement',
                    'arrêté', 'blessé', 'accident', 'perdu', 'volé', 'mort']
    mots_eco     = ['transfert', 'argent', 'envoyer', 'wave', 'western union',
                    'investir', 'entreprise', 'apim', 'microfinance', 'salaire',
                    'diplôme', 'travail', 'emploi', 'bceao']
    mots_consul  = ['passeport', 'visa', 'légalisation', 'acte', 'mariage',
                    'naissance', 'consulat', 'ambassade', 'carte consulaire']

    est_urgence = any(m in question for m in mots_urgence)
    est_eco     = any(m in question for m in mots_eco)
    est_consul  = any(m in question for m in mots_consul)

    if est_urgence:
        domaine = "urgence"
    elif est_eco and est_consul:
        domaine = "mixte"
    elif est_eco:
        domaine = "economique"
    else:
        domaine = "consulaire"

    print(f"  → Domaine détecté : {domaine}")
    print(f"  → Urgence : {est_urgence}")

    return {
        "domaine"    : domaine,
        "est_urgence": est_urgence,
        "etapes"     : [f"[Superviseur] Domaine={domaine}, Urgence={est_urgence}"]
    }


# ══════════════════════════════════════════════════════════════
# AGENT 2 — LANGUE
# Détecte la langue et traduit si nécessaire
# ══════════════════════════════════════════════════════════════
def agent_langue(etat: EtatDiaspora, llm) -> dict:
    print("\n[LANGUE] Détection de la langue...")

    question = etat["question_originale"]

    # Détection simple par mots-clés
    if any(m in question.lower() for m in ['how', 'what', 'when', 'where', 'my', 'can i']):
        langue = "EN"
    elif any(m in question.lower() for m in ['ŋ', 'ɖ', 'ƒ', 'wo', 'nye']):
        langue = "EWE"
    else:
        langue = "FR"

    # Traduction vers le français si nécessaire pour la recherche
    if langue != "FR":
        prompt_traduction = f"""Traduis cette question en français :
Question : {question}
Traduction :"""
        question_fr = llm.invoke(prompt_traduction).strip()
        print(f"  → Langue : {langue} → traduit en FR")
    else:
        question_fr = question
        print(f"  → Langue : FR (pas de traduction nécessaire)")

    return {
        "langue_detectee" : langue,
        "question_traduite": question_fr,
        "etapes"          : [f"[Langue] Langue={langue}"]
    }


# ══════════════════════════════════════════════════════════════
# AGENT 3 — RECHERCHE
# Interroge ChromaDB pour récupérer les chunks pertinents
# ══════════════════════════════════════════════════════════════
def agent_recherche(etat: EtatDiaspora, retriever) -> dict:
    print("\n[RECHERCHE] Recherche dans ChromaDB...")

    question = etat.get("question_traduite") or etat["question_originale"]

    docs    = retriever.invoke(question)
    chunks  = [doc.page_content for doc in docs]
    sources = [doc.metadata for doc in docs]

    print(f"  → {len(chunks)} chunks récupérés")
    for i, s in enumerate(sources):
        print(f"     [{i+1}] {s.get('pays','?')} | {s.get('categorie','?')}")

    return {
        "chunks_trouves": chunks,
        "sources"       : sources,
        "etapes"        : [f"[Recherche] {len(chunks)} chunks trouvés"]
    }


# ══════════════════════════════════════════════════════════════
# AGENT 4 — SYNTHÈSE
# Génère la réponse à partir des chunks récupérés
# ══════════════════════════════════════════════════════════════
def agent_synthese(etat: EtatDiaspora, llm) -> dict:
    print("\n[SYNTHÈSE] Génération de la réponse...")

    contexte = "\n\n".join(etat["chunks_trouves"]) if etat["chunks_trouves"] else "Aucune information trouvée."
    question = etat["question_originale"]

    prompt = f"""Tu es DiasporaConnect, l'assistant consulaire du MAE Togo.
Réponds uniquement à partir du contexte ci-dessous.
Si l'information n'est pas disponible, dis-le clairement.
Sois précis, clair et bienveillant.
Réponds dans la langue de la question.

Contexte :
{contexte}

Question : {question}

Réponse :"""

    reponse = llm.invoke(prompt).strip()
    print(f"  → Réponse générée ({len(reponse)} chars)")

    return {
        "reponse_brute": reponse,
        "etapes"       : ["[Synthèse] Réponse générée"]
    }


# ══════════════════════════════════════════════════════════════
# AGENT 5 — ÉCONOMIQUE
# Enrichit la réponse pour les questions économiques
# ══════════════════════════════════════════════════════════════
def agent_economique(etat: EtatDiaspora, llm) -> dict:
    print("\n[ÉCONOMIQUE] Enrichissement économique...")

    question = etat["question_originale"].lower()
    enrichissement = ""

    # Informations statiques sur les transferts (à remplacer par API en prod)
    if any(m in question for m in ['transfert', 'envoyer', 'argent', 'wave', 'western union']):
        enrichissement = """
💰 Informations sur les transferts de fonds vers le Togo :
• Wave : frais ~1%, délai immédiat, disponible en Afrique de l'Ouest
• Western Union : frais variables (3-8%), délai 0-3 jours
• Mobile Money (Togocel/Moov) : frais ~2%, délai immédiat
• Wise (TransferWise) : frais ~0.5-1.5%, délai 1-2 jours
ℹ️ Comparez toujours les frais avant d'envoyer. Les taux changent régulièrement."""

    elif any(m in question for m in ['investir', 'entreprise', 'apim']):
        enrichissement = """
🏢 Investissement au Togo — Points clés :
• APIM (Agence de Promotion des Investissements) : guichet unique pour créer une entreprise
• Délai de création d'entreprise : 24h via le guichet unique
• Code des investissements : exonérations fiscales disponibles
• Contact APIM : www.investintogo.tg"""

    elif any(m in question for m in ['diplôme', 'reconnaissance', 'équivalence']):
        enrichissement = """
🎓 Reconnaissance des diplômes togolais :
• France : procédure ENIC-NARIC France (www.ciep.fr)
• Allemagne : Anabin database + KMK
• Canada : WES (World Education Services)
• Délai : 2 à 6 mois selon le pays"""

    if enrichissement:
        reponse_enrichie = etat["reponse_brute"] + "\n\n" + enrichissement
        print("  → Réponse enrichie avec données économiques")
    else:
        reponse_enrichie = etat["reponse_brute"]
        print("  → Pas d'enrichissement économique nécessaire")

    return {
        "reponse_finale": reponse_enrichie,
        "etapes"        : ["[Économique] Enrichissement appliqué"]
    }


# ══════════════════════════════════════════════════════════════
# AGENT 6 — ALERTE
# Gère les situations d'urgence
# ══════════════════════════════════════════════════════════════
def agent_alerte(etat: EtatDiaspora) -> dict:
    print("\n[ALERTE] ⚠️ Situation d'urgence détectée !")

    message_urgence = """
🆘 URGENCE CONSULAIRE — Contacts directs :

📞 Numéros d'urgence MAE Togo :
• Permanence consulaire (24h/24) : +228 22 21 29 00
• Assistance aux ressortissants : +228 90 00 00 00

📋 Procédure d'urgence :
1. Contactez immédiatement l'ambassade la plus proche
2. Si danger immédiat : appelez le 112 (Europe) ou 911 (USA)
3. Signalez votre situation à la Direction des Togolais de l'Étranger
4. Gardez une copie de vos documents dans un endroit sûr

🏥 En cas d'urgence médicale : composez le numéro d'urgence local.
⚖️ En cas d'arrestation : demandez à contacter l'ambassade togolaise.
"""

    reponse_actuelle = etat.get("reponse_finale") or etat.get("reponse_brute", "")

    # En production : envoyer un SMS via Twilio
    # client_twilio.messages.create(...)
    print("  → (Simulation) SMS d'urgence envoyé")

    return {
        "reponse_finale": message_urgence + "\n\n" + reponse_actuelle,
        "alerte_envoyee": True,
        "etapes"        : ["[Alerte] Message d'urgence ajouté"]
    }


# ══════════════════════════════════════════════════════════════
# AGENT 7 — MÉMOIRE
# Finalise et formate la réponse
# ══════════════════════════════════════════════════════════════
def agent_memoire(etat: EtatDiaspora) -> dict:
    print("\n[MÉMOIRE] Finalisation de la réponse...")

    reponse = etat.get("reponse_finale") or etat.get("reponse_brute", "")

    # Formatage final : ajout des sources
    if etat.get("sources"):
        sources_uniques = []
        vus = set()
        for s in etat["sources"]:
            cle = f"{s.get('pays','?')} — {s.get('categorie','?')}"
            if cle not in vus:
                sources_uniques.append(cle)
                vus.add(cle)
        sources_txt = "\n".join(f"  📎 {s}" for s in sources_uniques)
        reponse_finale = reponse + f"\n\n---\n**Sources consultées :**\n{sources_txt}"
    else:
        reponse_finale = reponse

    print(f"  → Réponse finale : {len(reponse_finale)} chars")

    return {
        "reponse_finale": reponse_finale,
        "etapes"        : ["[Mémoire] Réponse finalisée"]
    }


# ══════════════════════════════════════════════════════════════
# CONSTRUCTION DU GRAPHE LANGGRAPH
# ══════════════════════════════════════════════════════════════
def construire_graphe():
    print("\n→ Construction du graphe LangGraph...")

    llm, retriever = init_outils()

    # Wrappers pour injecter les dépendances dans les agents
    def superviseur(etat): return agent_superviseur(etat)
    def langue(etat):      return agent_langue(etat, llm)
    def recherche(etat):   return agent_recherche(etat, retriever)
    def synthese(etat):    return agent_synthese(etat, llm)
    def economique(etat):  return agent_economique(etat, llm)
    def alerte(etat):      return agent_alerte(etat)
    def memoire(etat):     return agent_memoire(etat)

    # Création du graphe
    graphe = StateGraph(EtatDiaspora)

    # Ajout des nœuds (agents)
    graphe.add_node("superviseur", superviseur)
    graphe.add_node("langue",      langue)
    graphe.add_node("recherche",   recherche)
    graphe.add_node("synthese",    synthese)
    graphe.add_node("economique",  economique)
    graphe.add_node("alerte",      alerte)
    graphe.add_node("memoire",     memoire)

    # Point d'entrée
    graphe.set_entry_point("superviseur")

    # Flux standard : superviseur → langue → recherche → synthèse
    graphe.add_edge("superviseur", "langue")
    graphe.add_edge("langue",      "recherche")
    graphe.add_edge("recherche",   "synthese")

    # Branchement conditionnel après synthèse
    def router_apres_synthese(etat: EtatDiaspora) -> str:
        """Décide quel agent appeler après la synthèse."""
        if etat.get("est_urgence"):
            return "alerte"
        if etat.get("domaine") in ["economique", "mixte"]:
            return "economique"
        return "memoire"

    graphe.add_conditional_edges(
        "synthese",
        router_apres_synthese,
        {
            "alerte"    : "alerte",
            "economique": "economique",
            "memoire"   : "memoire",
        }
    )

    # Après alerte et économique → mémoire → fin
    graphe.add_edge("alerte",     "memoire")
    graphe.add_edge("economique", "memoire")
    graphe.add_edge("memoire",    END)

    return graphe.compile()


# ══════════════════════════════════════════════════════════════
# INTERFACE PRINCIPALE
# ══════════════════════════════════════════════════════════════
def chatbot_agentique():
    print("\n" + "█"*55)
    print("  DiasporaConnect Togo — Phase 2 : Agentic AI")
    print("  7 agents LangGraph spécialisés")
    print("  Tapez 'quitter' pour arrêter")
    print("█"*55)

    app = construire_graphe()
    print(" Graphe LangGraph compilé avec succès !\n")

    # Affichage du graphe
    print("Flux des agents :")
    print("  [Superviseur] → [Langue] → [Recherche] → [Synthèse]")
    print("                                                ↓")
    print("                          [Alerte] ou [Économique] ou direct")
    print("                                                ↓")
    print("                                          [Mémoire] → FIN\n")

    while True:
        print()
        question = input("Vous : ").strip()

        if not question:
            continue
        if question.lower() in ['quitter', 'exit', 'q']:
            print(" À bientôt !")
            break

        print(f"\n{'═'*55}")
        print(f"Traitement par les agents...")
        print(f"{'═'*55}")

        # État initial
        etat_initial = {
            "question_originale": question,
            "langue_detectee"   : "",
            "question_traduite" : "",
            "domaine"           : "",
            "intention"         : "",
            "chunks_trouves"    : [],
            "sources"           : [],
            "reponse_brute"     : "",
            "reponse_finale"    : "",
            "est_urgence"       : False,
            "alerte_envoyee"    : False,
            "etapes"            : [],
        }

        # Exécution du graphe
        resultat = app.invoke(etat_initial)

        print(f"\n{'═'*55}")
        print("🤖 DiasporaConnect (Phase 2 — Agentic AI) :")
        print(f"{'═'*55}")
        print(resultat["reponse_finale"])

        print(f"\n📊 Agents activés : {' → '.join(resultat['etapes'])}")


#
# MAIN
if __name__ == "__main__":
    chatbot_agentique()
