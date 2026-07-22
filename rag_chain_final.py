# ============================================================
# DiasporaConnect Togo — Chaîne RAG (compatible LangChain 1.x)
# - Sans RetrievalQA (supprimé en LangChain 1.0)
# - Imports tolérants : fonctionne en 1.x ET en 0.3
# - Embedding : multilingual-e5-large (identique au pipeline)
# pip install langchain-ollama langchain-chroma sentence-transformers
# ============================================================

from typing import List
import chromadb
from chromadb.utils import embedding_functions

# ── IMPORTS TOLÉRANTS (nouveaux paquets, sinon anciens) ──────
try:
    from langchain_ollama import OllamaLLM as Ollama          # LangChain 1.x
except ImportError:
    from langchain_community.llms import Ollama               # LangChain 0.3

try:
    from langchain_chroma import Chroma                       # LangChain 1.x
except ImportError:
    from langchain_community.vectorstores import Chroma       # LangChain 0.3

try:
    from langchain_core.embeddings import Embeddings          # 0.3 et 1.x
except ImportError:
    from langchain.embeddings.base import Embeddings          # très ancien

# ── CHEMINS ───────────────────────────────────────────────────
CHROMA_DIR      = r"c:\Users\fadeyemon\Desktop\Cours Data\chroma_db"
COLLECTION_NAME = "ambassades_togo"
OLLAMA_MODEL    = "mistral"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
TOP_K           = 3

# ── MÊME EMBEDDING QUE LE PIPELINE ───────────────────────────
chroma_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)

class ChromaSTEmbedding(Embeddings):
    """Adaptateur : rend l'embedding ChromaDB utilisable par LangChain."""
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return chroma_ef(texts)
    def embed_query(self, text: str) -> List[float]:
        return chroma_ef([text])[0]


# ── PROMPT (simple chaîne, plus besoin de PromptTemplate) ────
PROMPT_TEMPLATE = """Tu es DiasporaConnect, l'assistant consulaire officiel du Ministère des Affaires Étrangères du Togo.
Tu aides les citoyens togolais de la diaspora avec leurs démarches consulaires.

Règles :
- Réponds UNIQUEMENT à partir du contexte fourni ci-dessous.
- Si l'information n'est pas dans le contexte, réponds :
  "Je n'ai pas cette information. Contactez directement l'ambassade concernée."
- Sois clair, précis et bienveillant.
- Réponds dans la langue de la question.

Contexte :
{context}

Question : {question}

Réponse :"""


# ── DIAGNOSTIC ────────────────────────────────────────────────
def diagnostic_chroma():
    print("\n  Diagnostic ChromaDB...")
    try:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        cols = client.list_collections()
        print(f"  Collections : {[c.name for c in cols]}")
        total = 0
        for col in cols:
            c = client.get_collection(col.name)
            n = c.count()
            total += n
            print(f"  → '{col.name}' : {n} chunks")
        return total
    except Exception as e:
        print(f"  ✗ Erreur : {e}")
        return 0


# ── INITIALISATION ────────────────────────────────────────────
def initialiser_rag():
    print("\n" + "="*52)
    print("  DiasporaConnect Togo — Initialisation RAG")
    print("="*52)

    nb_chunks = diagnostic_chroma()
    if nb_chunks == 0:
        print("\n⚠ 0 chunks trouvés dans ChromaDB !")
        print("  → Lance d'abord : python pipeline_v3.py")
        return None, None

    print(f"\n→ Connexion ChromaDB ({nb_chunks} chunks)...")
    embeddings  = ChromaSTEmbedding()
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )
    print("✓ ChromaDB connecté")

    print("→ Connexion Ollama/Mistral...")
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.1, num_predict=512)
    print(f"✓ Modèle '{OLLAMA_MODEL}' prêt")
    print("✓ Chaîne RAG construite\n")
    return retriever, llm


# ── QUESTION ──────────────────────────────────────────────────
def poser_question(retriever, llm, question: str):
    print(f"\n{'─'*52}")
    print(f"❓ {question}")
    print(f"{'─'*52}")
    print("⏳ Mistral réfléchit (30-60s la première fois)...")

    # 1. Recherche des chunks pertinents
    docs = retriever.invoke(question)
    contexte = "\n\n".join(d.page_content for d in docs) if docs else "Aucune information trouvée."

    # 2. Construction du prompt + génération
    prompt = PROMPT_TEMPLATE.format(context=contexte, question=question)
    reponse = llm.invoke(prompt).strip()

    # 3. Affichage
    print(f"\n🤖 DiasporaConnect :\n{reponse}")
    print(f"\n📎 Sources :")
    for d in docs:
        m = d.metadata
        print(f"   • {m.get('pays','?')} | {m.get('categorie','?')}")

    return reponse


# ── CHATBOT ───────────────────────────────────────────────────
def chatbot(retriever, llm):
    print("\n" + "█"*52)
    print("  DiasporaConnect — Chatbot Consulaire")
    print("  Tapez 'quitter' pour arrêter")
    print("█"*52)

    while True:
        print()
        q = input("Vous : ").strip()
        if not q:
            continue
        if q.lower() in ['quitter', 'exit', 'q']:
            print(" À bientôt !")
            break
        poser_question(retriever, llm, q)


# ── MAIN ──────────────────────────────────────────────────────
if __name__ == "__main__":
    retriever, llm = initialiser_rag()

    if retriever is None:
        print("\n❌ Arrêt — relance pipeline_v3.py d'abord.")
    else:
        print("Mode :")
        print("  1 → Tests automatiques")
        print("  2 → Chatbot interactif")
        choix = input("Choix (1/2) : ").strip()

        if choix == "1":
            questions = [
                "Comment renouveler mon passeport togolais depuis l'Allemagne ?",
                "Quels services consulaires sont disponibles aux États-Unis ?",
                "Comment contacter l'ambassade du Togo ?",
            ]
            for q in questions:
                poser_question(retriever, llm, q)
        else:
            chatbot(retriever, llm)
