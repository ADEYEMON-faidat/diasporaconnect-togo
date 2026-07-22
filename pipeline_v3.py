# ============================================================
# DiasporaConnect Togo — Pipeline RAG v3 FINAL
# Chemins absolus + embedding cohérent avec rag_chain.py
# ============================================================

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import re
import uuid
from datetime import date
from collections import Counter

# ── CHEMINS ABSOLUS ───────────────────────────────────────────
CSV_INPUT  = r"c:\Users\fadeyemon\Desktop\Cours Data\ambassades_togo.csv"
CSV_OUTPUT = r"c:\Users\fadeyemon\Desktop\Cours Data\ambassades_clean.csv"
CHROMA_DIR = r"c:\Users\fadeyemon\Desktop\Cours Data\chroma_db"

COLLECTION_NAME = "ambassades_togo"
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 80
MAX_TEXTE       = 15000


# ── EMBEDDING : multilingue e5-large (même modèle que rag_chain / app) ──
# On remplace all-MiniLM-L6-v2 (anglophone) par multilingual-e5-large,
# bien meilleur en français et adapté à l'objectif "multilingue" du projet.
# ⚠ Le MÊME modèle doit être utilisé partout (pipeline, rag_chain, app, agents).
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)


# ════════════════════════════════════════════════════════════
# ÉTAPE 1 — NETTOYAGE
# ════════════════════════════════════════════════════════════

def nettoyer(texte: str) -> str:
    if not isinstance(texte, str) or not texte.strip():
        return ""
    texte = re.sub(r'<[^>]+>', ' ', texte)
    texte = re.sub(r'https?://\S+', '', texte)
    texte = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\'\"àâäéèêëîïôùûüçÀÂÉÈÊËÎÏÔÙÛÜÇ|]', ' ', texte)
    nav = r'\b(accueil|home|menu|connexion|login|cookie|next|previous|suivant|' \
          r'précédent|english|español|deutsch|lire la suite|cliquez ici|' \
          r'back to top|newsletter|subscribe|abonnez)\b'
    texte = re.sub(nav, '', texte, flags=re.IGNORECASE)
    texte = re.sub(r'\s+', ' ', texte).strip()
    if len(texte) > MAX_TEXTE:
        texte = texte[:MAX_TEXTE]
        print(f"   Texte tronqué à {MAX_TEXTE} chars")
    return texte


def categorie(texte: str) -> str:
    t = texte.lower()
    if any(w in t for w in ['passeport', 'laissez-passer', 'carte consulaire']):
        return "Documents d'identité"
    if any(w in t for w in ['visa', 'immigration', 'séjour', 'résidence']):
        return "Visa & Immigration"
    if any(w in t for w in ['mariage', 'naissance', 'état civil', 'acte']):
        return "État civil"
    if any(w in t for w in ['légalisation', 'authentification', 'certification']):
        return "Légalisation"
    if any(w in t for w in ['urgence', 'rapatriement', 'décès', 'crise']):
        return "Urgences consulaires"
    if any(w in t for w in ['investir', 'économie', 'diaspora', 'transfert']):
        return "Économique"
    return "Général"


def pays_depuis_url(url: str) -> str:
    if not isinstance(url, str): return "Inconnu"
    u = url.lower()
    if "abudhabi" in u: return "Émirats Arabes Unis"
    if "usa"      in u: return "États-Unis"
    if "visahq"   in u: return "Congo Brazzaville"
    if "berlin"   in u: return "Allemagne"
    return "Autre"


def etape1_nettoyer():
    print("\n" + "="*52)
    print("  ÉTAPE 1 — Nettoyage du CSV")
    print("="*52)

    df = pd.read_csv(CSV_INPUT, encoding='utf-8-sig', on_bad_lines='skip')
    print(f" {len(df)} lignes chargées | Colonnes : {list(df.columns)}")

    print("\n  Taille brute par entrée :")
    for _, row in df.iterrows():
        taille = len(str(row.get('Details', '')))
        print(f"    • {str(row.get('Source','?'))[:50]} → {taille:,} chars")

    df['texte_propre'] = df['Details'].apply(nettoyer)
    df['pays']         = df['Source'].apply(pays_depuis_url)
    df['categorie']    = df['texte_propre'].apply(categorie)
    df['date_collecte']= str(date.today())
    df['nb_chars']     = df['texte_propre'].str.len()

    avant = len(df)
    df = df[df['nb_chars'] > 100].reset_index(drop=True)
    print(f"\n Entrées supprimées (trop courtes) : {avant - len(df)}")

    avant = len(df)
    df = df.drop_duplicates(subset='texte_propre').reset_index(drop=True)
    print(f" Doublons supprimés : {avant - len(df)}")
    print(f" Entrées conservées : {len(df)}")

    df[['Source','Procedure','pays','categorie',
        'texte_propre','date_collecte','nb_chars']]\
        .to_csv(CSV_OUTPUT, index=False, encoding='utf-8-sig')
    print(f" Fichier propre → {CSV_OUTPUT}")

    print("\n  Résumé par ambassade :")
    for pays, grp in df.groupby('pays'):
        print(f"    • {pays:30s} → {len(grp)} entrée(s) | {grp['nb_chars'].sum():,} chars")

    return df


# ════════════════════════════════════════════════════════════
# ÉTAPE 2 — CHUNKING
# ════════════════════════════════════════════════════════════

def chunker(texte: str) -> list:
    if not texte or len(texte) < 80:
        return []
    if len(texte) <= CHUNK_SIZE:
        return [texte]

    chunks, debut, iterations = [], 0, 0
    while debut < len(texte) and iterations < 200:
        iterations += 1
        fin = min(debut + CHUNK_SIZE, len(texte))
        if fin >= len(texte):
            fragment = texte[debut:].strip()
            if len(fragment) > 80:
                chunks.append(fragment)
            break
        coupe = texte.rfind('. ', debut, fin)
        if coupe == -1 or coupe <= debut:
            coupe = texte.rfind(' ', debut, fin)
        if coupe == -1 or coupe <= debut:
            coupe = fin - 1
        fragment = texte[debut:coupe+1].strip()
        if len(fragment) > 80:
            chunks.append(fragment)
        nouveau_debut = coupe + 1 - CHUNK_OVERLAP
        if nouveau_debut <= debut:
            nouveau_debut = debut + max(1, CHUNK_SIZE - CHUNK_OVERLAP)
        debut = nouveau_debut

    return chunks


def etape2_chunking(df: pd.DataFrame) -> list:
    print("\n" + "="*52)
    print("  ÉTAPE 2 — Chunking")
    print("="*52)

    all_chunks = []
    for _, row in df.iterrows():
        morceaux = chunker(row['texte_propre'])
        print(f"  • {row['pays']:30s} → {len(morceaux)} chunks")
        for i, morceau in enumerate(morceaux):
            all_chunks.append({
                "id"           : str(uuid.uuid4()),
                "texte"        : morceau,
                "source"       : str(row['Source']),
                "pays"         : str(row['pays']),
                "procedure"    : str(row['Procedure']),
                "categorie"    : str(row['categorie']),
                "date_collecte": str(row['date_collecte']),
                "chunk_index"  : i,
                "nb_chunks"    : len(morceaux),
            })

    if not all_chunks:
        print(" Aucun chunk généré")
        return []

    moy = sum(len(c['texte']) for c in all_chunks) // len(all_chunks)
    print(f"\n Chunks créés     : {len(all_chunks)}")
    print(f"  Longueur moyenne : {moy} chars")
    return all_chunks


# ════════════════════════════════════════════════════════════
# ÉTAPE 3 — CHROMADB
# ════════════════════════════════════════════════════════════

def etape3_chromadb(chunks: list):
    print("\n" + "="*52)
    print("  ÉTAPE 3 — Injection ChromaDB")
    print("="*52)

    if not chunks:
        print(" Pas de chunks à injecter")
        return None

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Supprime et recrée la collection
    try:
        client.delete_collection(COLLECTION_NAME)
        print("  (ancienne collection effacée)")
    except Exception:
        pass

    # Crée avec l'embedding par défaut (all-MiniLM-L6-v2)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )
    print(f" Collection '{COLLECTION_NAME}' créée")
    print(f"  Embedding : {EMBEDDING_MODEL} (multilingue)")

    # Injection par batchs
    BATCH = 50
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i+BATCH]
        collection.add(
            documents=[c["texte"]    for c in batch],
            ids      =[c["id"]       for c in batch],
            metadatas=[{
                "source"       : c["source"],
                "pays"         : c["pays"],
                "procedure"    : c["procedure"],
                "categorie"    : c["categorie"],
                "date_collecte": c["date_collecte"],
                "chunk_index"  : c["chunk_index"],
            } for c in batch],
        )

    total = collection.count()
    print(f" {total} chunks indexés ")
    return collection


# ════════════════════════════════════════════════════════════
# ÉTAPE 4 — TEST RECHERCHE
# ════════════════════════════════════════════════════════════

def etape4_test(collection):
    if not collection:
        return
    print("\n" + "="*52)
    print("  ÉTAPE 4 — Test de recherche")
    print("="*52)

    questions = [
        "Comment renouveler mon passeport togolais ?",
        "Services consulaires disponibles",
        "Contacter l'ambassade du Togo",
    ]
    for q in questions:
        print(f"\n  ❓ {q}")
        res = collection.query(query_texts=[q], n_results=2)
        for j in range(len(res['documents'][0])):
            meta = res['metadatas'][0][j]
            dist = res['distances'][0][j]
            doc  = res['documents'][0][j]
            print(f"     [{j+1}] {meta['pays']:25s} | score={round(1-dist,3)}")
            print(f"          \"{doc[:100]}...\"")


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "█"*52)
    print("  DiasporaConnect Togo — Pipeline RAG v3 FINAL")
    print("█"*52)

    df     = etape1_nettoyer()
    chunks = etape2_chunking(df)
    col    = etape3_chromadb(chunks)
    etape4_test(col)

    print("\n" + "█"*52)
    if col:
        print(f"  ✅ Pipeline terminé — {col.count()} chunks dans ChromaDB")
        print("  → Lance maintenant : python rag_chain.py")
    print("█"*52)
