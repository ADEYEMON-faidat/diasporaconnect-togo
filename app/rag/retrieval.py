# ============================================================
# Récupération (retrieval) : embedding, base vectorielle, LLM
# Brique commune au RAG, aux agents et à l'interface.
# ============================================================

from functools import lru_cache
from typing import List
from collections import Counter

import chromadb
from chromadb.utils import embedding_functions

from app.utils import config

# ── Imports tolérants (LangChain 1.x, sinon 0.3) ─────────────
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


# ── Embedding (mis en cache : chargé une seule fois) ─────────
@lru_cache(maxsize=1)
def get_embedding_fn():
    """Fonction d'embedding ChromaDB : multilingual-e5-large."""
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL
    )


class ChromaEmbedding(Embeddings):
    """Adaptateur : rend l'embedding ChromaDB utilisable par LangChain."""
    def __init__(self, ef=None):
        self._ef = ef or get_embedding_fn()
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._ef(texts)
    def embed_query(self, text: str) -> List[float]:
        return self._ef([text])[0]


# ── Diagnostic ────────────────────────────────────────────────
def compter_chunks() -> int:
    try:
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        return client.get_collection(config.COLLECTION_NAME).count()
    except Exception:
        return 0


# ── Construction de la chaîne ────────────────────────────────
def build_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=ChromaEmbedding(),
        persist_directory=str(config.CHROMA_DIR),
    )

def build_retriever():
    return build_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.TOP_K},
    )

def build_llm():
    return Ollama(model=config.OLLAMA_MODEL, temperature=0.1, num_predict=512)

def build_rag():
    """Retourne (retriever, llm, nb_chunks, statut)."""
    nb = compter_chunks()
    if nb == 0:
        return None, None, 0, "ChromaDB vide — lance d'abord scripts/build_index.py"
    try:
        return build_retriever(), build_llm(), nb, "ok"
    except Exception as e:
        return None, None, 0, str(e)


# ── Récupération du contexte pour une question ───────────────
def recuperer_contexte(retriever, question: str):
    """Retourne (contexte, sources, categorie) pour une question."""
    docs = retriever.invoke(question)
    contexte = "\n\n".join(d.page_content for d in docs) if docs else "Aucune information trouvée."
    sources, cats = [], []
    for d in docs:
        m = d.metadata
        cats.append(m.get("categorie", "Général"))
        cle = f"{m.get('pays', '?')} — {m.get('categorie', '?')}"
        if cle not in sources:
            sources.append(cle)
    categorie = Counter(cats).most_common(1)[0][0] if cats else "Général"
    return contexte, sources, categorie


# ── Prompt consulaire ─────────────────────────────────────────
PROMPT_TEMPLATE = """Tu es DiasporaConnect, l'assistant consulaire officiel du Ministère des Affaires Étrangères du Togo.
Tu aides les citoyens togolais de la diaspora avec leurs démarches consulaires.

Règles :
- Réponds UNIQUEMENT à partir du contexte fourni ci-dessous.
- Si l'information n'est pas dans le contexte, dis :
  "Je n'ai pas cette information dans ma base. Contactez directement l'ambassade concernée."
- Sois clair, précis et bienveillant. Utilise des listes à puces quand c'est pertinent.
- Réponds dans la langue de la question.

Contexte :
{context}

Question : {question}

Réponse :"""
