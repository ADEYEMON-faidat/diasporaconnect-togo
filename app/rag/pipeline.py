# ============================================================
# Pipeline RAG : nettoyage → chunking → indexation ChromaDB
# Lancer :  python -m app.rag.pipeline   (ou scripts/build_index.py)
# ============================================================

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import re
import uuid
from datetime import date

import pandas as pd
import chromadb

from app.utils import config
from app.utils.helpers import pays_depuis_url
from app.rag.retrieval import get_embedding_fn


# ════════════════════════════════════════════════════════════
# ÉTAPE 1 — NETTOYAGE
# ════════════════════════════════════════════════════════════
def nettoyer(texte: str) -> str:
    if not isinstance(texte, str) or not texte.strip():
        return ""
    texte = re.sub(r'<[^>]+>', ' ', texte)
    texte = re.sub(r'https?://\S+', '', texte)
    texte = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\'\"àâäéèêëîïôùûüçÀÂÉÈÊËÎÏÔÙÛÜÇ|]', ' ', texte)
    nav = (r'\b(accueil|home|menu|connexion|login|cookie|next|previous|suivant|'
           r'précédent|english|español|deutsch|lire la suite|cliquez ici|'
           r'back to top|newsletter|subscribe|abonnez)\b')
    texte = re.sub(nav, '', texte, flags=re.IGNORECASE)
    texte = re.sub(r'\s+', ' ', texte).strip()
    if len(texte) > config.MAX_TEXTE:
        texte = texte[:config.MAX_TEXTE]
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


def etape1_nettoyer():
    print("\n" + "="*52 + "\n  ÉTAPE 1 — Nettoyage du CSV\n" + "="*52)
    df = pd.read_csv(config.CSV_RAW, encoding='utf-8-sig', on_bad_lines='skip')
    print(f"✓ {len(df)} lignes chargées | Colonnes : {list(df.columns)}")

    df['texte_propre'] = df['Details'].apply(nettoyer)
    df['pays']         = df['Source'].apply(pays_depuis_url)
    df['categorie']    = df['texte_propre'].apply(categorie)
    df['date_collecte'] = str(date.today())
    df['nb_chars']     = df['texte_propre'].str.len()

    avant = len(df)
    df = df[df['nb_chars'] > 100].reset_index(drop=True)
    print(f"✓ Entrées trop courtes supprimées : {avant - len(df)}")
    avant = len(df)
    df = df.drop_duplicates(subset='texte_propre').reset_index(drop=True)
    print(f"✓ Doublons supprimés : {avant - len(df)}")
    print(f"✓ Entrées conservées : {len(df)}")

    df[['Source', 'Procedure', 'pays', 'categorie',
        'texte_propre', 'date_collecte', 'nb_chars']] \
        .to_csv(config.CSV_CLEAN, index=False, encoding='utf-8-sig')
    print(f"✓ Fichier propre → {config.CSV_CLEAN}")
    return df


# ════════════════════════════════════════════════════════════
# ÉTAPE 2 — CHUNKING
# ════════════════════════════════════════════════════════════
def chunker(texte: str) -> list:
    if not texte or len(texte) < 80:
        return []
    if len(texte) <= config.CHUNK_SIZE:
        return [texte]
    chunks, debut, iters = [], 0, 0
    while debut < len(texte) and iters < 200:
        iters += 1
        fin = min(debut + config.CHUNK_SIZE, len(texte))
        if fin >= len(texte):
            frag = texte[debut:].strip()
            if len(frag) > 80:
                chunks.append(frag)
            break
        coupe = texte.rfind('. ', debut, fin)
        if coupe == -1 or coupe <= debut:
            coupe = texte.rfind(' ', debut, fin)
        if coupe == -1 or coupe <= debut:
            coupe = fin - 1
        frag = texte[debut:coupe + 1].strip()
        if len(frag) > 80:
            chunks.append(frag)
        nouveau = coupe + 1 - config.CHUNK_OVERLAP
        debut = nouveau if nouveau > debut else debut + max(1, config.CHUNK_SIZE - config.CHUNK_OVERLAP)
    return chunks


def etape2_chunking(df) -> list:
    print("\n" + "="*52 + "\n  ÉTAPE 2 — Chunking\n" + "="*52)
    all_chunks = []
    for _, row in df.iterrows():
        morceaux = chunker(row['texte_propre'])
        print(f"  • {row['pays']:30s} → {len(morceaux)} chunks")
        for i, m in enumerate(morceaux):
            all_chunks.append({
                "id": str(uuid.uuid4()), "texte": m,
                "source": str(row['Source']), "pays": str(row['pays']),
                "procedure": str(row['Procedure']), "categorie": str(row['categorie']),
                "date_collecte": str(row['date_collecte']), "chunk_index": i,
            })
    print(f"\n✓ Chunks créés : {len(all_chunks)}")
    return all_chunks


# ════════════════════════════════════════════════════════════
# ÉTAPE 3 — INDEXATION CHROMADB
# ════════════════════════════════════════════════════════════
def etape3_chromadb(chunks: list):
    print("\n" + "="*52 + "\n  ÉTAPE 3 — Injection ChromaDB\n" + "="*52)
    if not chunks:
        print("⚠ Pas de chunks à injecter")
        return None
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(config.COLLECTION_NAME)
        print("  (ancienne collection effacée)")
    except Exception:
        pass
    collection = client.create_collection(
        name=config.COLLECTION_NAME,
        embedding_function=get_embedding_fn(),
        metadata={"hnsw:space": "cosine"},
    )
    print(f"✓ Collection '{config.COLLECTION_NAME}' créée")
    print(f"  Embedding : {config.EMBEDDING_MODEL} (multilingue)")

    BATCH = 50
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        collection.add(
            documents=[c["texte"] for c in batch],
            ids=[c["id"] for c in batch],
            metadatas=[{
                "source": c["source"], "pays": c["pays"],
                "procedure": c["procedure"], "categorie": c["categorie"],
                "date_collecte": c["date_collecte"], "chunk_index": c["chunk_index"],
            } for c in batch],
        )
    print(f"✓ {collection.count()} chunks indexés ✅")
    return collection


def run():
    print("\n" + "█"*52 + "\n  DiasporaConnect Togo — Pipeline RAG\n" + "█"*52)
    df = etape1_nettoyer()
    chunks = etape2_chunking(df)
    col = etape3_chromadb(chunks)
    if col:
        print(f"\n✅ Pipeline terminé — {col.count()} chunks dans ChromaDB")


if __name__ == "__main__":
    run()
