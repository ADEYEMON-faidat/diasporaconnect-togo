# ============================================================
# Chatbot RAG en ligne de commande
# Lancer :  python -m app.rag.rag_chain
# ============================================================

import sys
import pathlib
# Permet le lancement direct : ajoute la racine du projet au path
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from app.rag.retrieval import build_rag, recuperer_contexte, PROMPT_TEMPLATE


def poser_question(retriever, llm, question: str):
    print(f"\n{'─'*52}\n❓ {question}\n{'─'*52}")
    print("⏳ Mistral réfléchit (30-60s la première fois)...")
    contexte, sources, _ = recuperer_contexte(retriever, question)
    prompt = PROMPT_TEMPLATE.format(context=contexte, question=question)
    reponse = llm.invoke(prompt).strip()
    print(f"\n🤖 DiasporaConnect :\n{reponse}")
    print("\n📎 Sources :")
    for s in sources:
        print(f"   • {s}")
    return reponse


def chatbot(retriever, llm):
    print("\n" + "█"*52)
    print("  DiasporaConnect — Chatbot Consulaire")
    print("  Tapez 'quitter' pour arrêter")
    print("█"*52)
    while True:
        q = input("\nVous : ").strip()
        if not q:
            continue
        if q.lower() in ["quitter", "exit", "q"]:
            print(" À bientôt !")
            break
        poser_question(retriever, llm, q)


def main():
    retriever, llm, nb, statut = build_rag()
    if retriever is None:
        print(f"\n❌ {statut}")
        return
    print(f"✓ RAG prêt — {nb} chunks indexés")
    print("Mode :  1 → Tests automatiques   2 → Chatbot interactif")
    choix = input("Choix (1/2) : ").strip()
    if choix == "1":
        for q in [
            "Comment renouveler mon passeport togolais depuis l'Allemagne ?",
            "Quels services consulaires sont disponibles aux États-Unis ?",
            "Comment contacter l'ambassade du Togo ?",
        ]:
            poser_question(retriever, llm, q)
    else:
        chatbot(retriever, llm)


if __name__ == "__main__":
    main()
