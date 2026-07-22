<div align="center">

<img src="assets/logo_pie.png" alt="Logo DiasporaConnect Togo" width="120"/>

# DiasporaConnect Togo

### Assistant IA consulaire multilingue pour la diaspora togolaise

**RAG → Agentic AI · 100 % local**

</div>

---

## À propos

**DiasporaConnect Togo** est un assistant conversationnel qui répond aux questions
consulaires des citoyens togolais de la diaspora (passeport, visa, état civil,
urgences, transferts…), à partir d'informations collectées sur les sites officiels
des ambassades togolaises.

Le système est **souverain** (corpus, base vectorielle et LLM tournent en local, sans
cloud) et **honnête** (quand une information manque, il le dit au lieu d'inventer).

> Projet tuteuré — Master 1 IA & Big Data
> Autrice : **ADEYEMON Faidat** · Encadrant : NADJAK Alex

---

## Fonctionnalités

- **Chaîne RAG** : recherche vectorielle multilingue puis génération par un LLM local.
- **Multi-agents (Phase 2)** : 7 agents LangGraph avec routage conditionnel (urgence, économique, standard).
- **Multilingue** : répond dans la langue de la question.
- **Interface web** : identité visuelle dédiée, réponses en streaming, indicateur de réflexion.
- **Authentification** : comptes utilisateurs, mots de passe hachés (bcrypt), base SQLite locale.
- **Historisation** des conversations par utilisateur.
- **Statistiques d'usage** : répartition des questions par catégorie.

---

## Aperçu

<!-- Déposez vos captures dans assets/images/ puis ajustez les chemins ci-dessous -->

| Assistant | Statistiques |
|-----------|--------------|
| ![Interface](assets/images/interface.png) | ![Statistiques](assets/images/statistiques.png) |

---

## Structure du projet

```
DiasporaConnect-Togo/
├── app/
│   ├── main.py              # Point d'entrée Streamlit
│   ├── agents/              # Système multi-agents (LangGraph)
│   ├── rag/                 # Pipeline, retrieval, chatbot RAG
│   ├── database/            # Base SQLite (comptes, historique)
│   ├── scraping/            # Collecte des données
│   ├── utils/               # Config, logger, helpers
│   └── ui/                  # Composants et pages Streamlit
├── data/                    # raw / processed / embeddings (ignorés par Git)
├── documents/               # Sources documentaires (pdf, markdown)
├── assets/                  # Logo, images, icônes
├── presentations/           # Support de soutenance
├── tests/                   # Tests unitaires
└── scripts/                 # Scripts d'ingestion et d'indexation
```

---

## Architecture

### Phase 1 — Pipeline RAG

```
Scraping          Nettoyage +        ChromaDB           Mistral 7B         Interface
(BeautifulSoup) → Chunking        → (e5-large)       → (via Ollama)     → Streamlit
```

### Phase 2 — Orchestration multi-agents (LangGraph)

```
[Superviseur] → [Langue] → [Recherche] → [Synthèse]
                                              │
                        ┌─────────────────────┼─────────────────────┐
                     [Alerte]            [Économique]             (direct)
                        └─────────────────────┼─────────────────────┘
                                          [Mémoire] → FIN
```

---

## Stack technique

Python 3.12 · LangChain · LangGraph · ChromaDB · Ollama + Mistral 7B ·
multilingual-e5-large · Streamlit · SQLite + bcrypt · BeautifulSoup

---

## Installation

### Prérequis

- Python 3.12
- [Ollama](https://ollama.com) avec le modèle Mistral :
  ```bash
  ollama pull mistral
  ```

### Étapes

```bash
# 1. Cloner
git clone https://github.com/ADEYEMON-faidat/diasporaconnect-togo.git
cd diasporaconnect-togo

# 2. Dépendances
pip install -r requirements.txt

# 3. Ingestion complète (scraping + indexation)
python scripts/ingest.py
#   (ou séparément : python scripts/update_documents.py puis python scripts/build_index.py)

# 4. Lancer l'interface
streamlit run app/main.py
```

L'application s'ouvre sur `http://localhost:8501`.

> Au premier lancement, le modèle d'embedding e5-large (~2 Go) est téléchargé automatiquement.

---

## Commandes utiles

```bash
python scripts/ingest.py            # scraping + indexation
python scripts/build_index.py       # (re)construire la base vectorielle
streamlit run app/main.py           # interface web
python -m app.rag.rag_chain         # chatbot RAG (terminal)
python -m app.agents.agents_langgraph  # système multi-agents (terminal)
pytest                              # lancer les tests
```

---

## Limites & perspectives

**Limites** — réponses moins fiables sur les questions vagues (sans pays) ; alertes
d'urgence simulées ; authentification de niveau prototype ; déploiement local.

**Perspectives** — filtrage par pays, envoi SMS réel (Twilio), mode « API » pour un
déploiement en ligne, extension de l'Éwé et du Kabiyè à la génération.

---

## Avertissement

Les informations fournies sont données **à titre indicatif**. Pour toute démarche
officielle, vérifiez auprès de l'ambassade ou du consulat concerné.

---

<div align="center"><i>Projet réalisé dans le cadre du Master 1 IA & Big Data.</i></div>
