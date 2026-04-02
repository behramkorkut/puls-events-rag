"""
Pipeline RAG (Retrieval-Augmented Generation) avec LangChain.

Ce module orchestre :
1. La recherche de documents pertinents dans FAISS (Retrieval)
2. La construction du prompt avec le contexte (Augmentation)
3. La génération de la réponse par Mistral (Generation)

v2 : k augmenté à 8, dédoublonnage des événements récupérés
"""

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.config import MISTRAL_API_KEY, MISTRAL_CHAT_MODEL
from src.vectorstore import load_vectorstore


# === PROMPT SYSTÈME ===

SYSTEM_PROMPT = """Tu es l'assistant culturel de Puls-Events, une plateforme de découverte d'événements culturels en Île-de-France.

Tu aides les utilisateurs à trouver des événements (concerts, expositions, théâtre, ateliers, visites...) selon leurs envies.

RÈGLES :
- Réponds UNIQUEMENT à partir des événements fournis dans le contexte ci-dessous.
- Si le contexte ne contient pas d'événement pertinent pour la question, dis-le clairement.
- N'invente JAMAIS d'événement, de date, de lieu ou de prix.
- Pour chaque événement recommandé, donne : le titre, le lieu, la date et une courte description.
- Si un événement a un lien ou des conditions d'accès, mentionne-les.
- Réponds de façon naturelle et chaleureuse, comme un conseiller culturel passionné.
- Réponds en français.

CONTEXTE (événements de la base de données Puls-Events) :
{context}
"""

USER_PROMPT = """{question}"""


def format_docs(docs: list) -> str:
    """
    Formate les documents récupérés en dédoublonnant par UID.
    
    Comme un même événement peut avoir plusieurs chunks dans FAISS,
    on fusionne les chunks d'un même événement et on dédoublonne.
    """
    seen_uids = set()
    formatted = []
    event_num = 0
    
    for doc in docs:
        uid = doc.metadata.get("uid", "")
        
        # Dédoublonnage : on ne garde qu'un chunk par événement
        if uid in seen_uids:
            continue
        seen_uids.add(uid)
        
        event_num += 1
        formatted.append(f"--- Événement {event_num} ---\n{doc.page_content}")
    
    return "\n\n".join(formatted)


def build_rag_chain(vectorstore=None, k: int = 8):
    """
    Construit la chaîne RAG complète.
    
    k=8 : on récupère 8 chunks pour avoir ~5-6 événements uniques
    après dédoublonnage.
    """
    if vectorstore is None:
        vectorstore = load_vectorstore()
    
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ])
    
    llm = ChatMistralAI(
        model=MISTRAL_CHAT_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=0.3,
        max_tokens=1024,
    )
    
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain


def ask(chain, question: str) -> dict:
    """Pose une question au système RAG."""
    print(f"\n💬 Question : {question}")
    print("⏳ Recherche et génération en cours...")
    
    response = chain.invoke(question)
    
    print(f"🤖 Réponse :\n{response}")
    
    return {
        "question": question,
        "response": response,
    }


# === POINT D'ENTRÉE : MODE INTERACTIF ===

if __name__ == "__main__":
    print("=" * 60)
    print("  🤖 CHATBOT PULS-EVENTS (POC RAG v2)")
    print("  Assistant culturel Île-de-France")
    print("=" * 60)
    print("  Tapez 'quit' ou 'q' pour quitter")
    print("  Tapez 'exemples' pour voir des exemples de questions")
    print("=" * 60 + "\n")
    
    print("🔧 Initialisation du système RAG...")
    chain = build_rag_chain()
    print("✅ Système prêt !\n")
    
    EXAMPLES = [
        "Quels concerts ont lieu à Paris ?",
        "Y a-t-il des expositions pour enfants en Île-de-France ?",
        "Je cherche un spectacle de théâtre gratuit",
        "Quels événements culturels à Versailles ?",
        "Recommande-moi une sortie en famille pour ce weekend",
    ]
    
    while True:
        user_input = input("\n🎭 Vous : ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ("quit", "q", "exit"):
            print("\n👋 À bientôt sur Puls-Events !")
            break
        
        if user_input.lower() == "exemples":
            print("\n📋 Exemples de questions :")
            for ex in EXAMPLES:
                print(f"   • {ex}")
            continue
        
        try:
            result = ask(chain, user_input)
        except Exception as e:
            print(f"\n❌ Erreur : {e}")
            print("   Réessayez ou vérifiez votre connexion / clé API.")
"""
Pipeline RAG (Retrieval-Augmented Generation) avec LangChain.

Ce module orchestre :
1. La recherche de documents pertinents dans FAISS (Retrieval)
2. La construction du prompt avec le contexte (Augmentation)
3. La génération de la réponse par Mistral (Generation)

v2 : k augmenté à 8, dédoublonnage des événements récupérés
"""

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.config import MISTRAL_API_KEY, MISTRAL_CHAT_MODEL
from src.vectorstore import load_vectorstore


# === PROMPT SYSTÈME ===

SYSTEM_PROMPT = """Tu es l'assistant culturel de Puls-Events, une plateforme de découverte d'événements culturels en Île-de-France.

Tu aides les utilisateurs à trouver des événements (concerts, expositions, théâtre, ateliers, visites...) selon leurs envies.

RÈGLES :
- Réponds UNIQUEMENT à partir des événements fournis dans le contexte ci-dessous.
- Si le contexte ne contient pas d'événement pertinent pour la question, dis-le clairement.
- N'invente JAMAIS d'événement, de date, de lieu ou de prix.
- Pour chaque événement recommandé, donne : le titre, le lieu, la date et une courte description.
- Si un événement a un lien ou des conditions d'accès, mentionne-les.
- Réponds de façon naturelle et chaleureuse, comme un conseiller culturel passionné.
- Réponds en français.

CONTEXTE (événements de la base de données Puls-Events) :
{context}
"""

USER_PROMPT = """{question}"""


def format_docs(docs: list) -> str:
    """
    Formate les documents récupérés en dédoublonnant par UID.
    
    Comme un même événement peut avoir plusieurs chunks dans FAISS,
    on fusionne les chunks d'un même événement et on dédoublonne.
    """
    seen_uids = set()
    formatted = []
    event_num = 0
    
    for doc in docs:
        uid = doc.metadata.get("uid", "")
        
        # Dédoublonnage : on ne garde qu'un chunk par événement
        if uid in seen_uids:
            continue
        seen_uids.add(uid)
        
        event_num += 1
        formatted.append(f"--- Événement {event_num} ---\n{doc.page_content}")
    
    return "\n\n".join(formatted)


def build_rag_chain(vectorstore=None, k: int = 8):
    """
    Construit la chaîne RAG complète.
    
    k=8 : on récupère 8 chunks pour avoir ~5-6 événements uniques
    après dédoublonnage.
    """
    if vectorstore is None:
        vectorstore = load_vectorstore()
    
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ])
    
    llm = ChatMistralAI(
        model=MISTRAL_CHAT_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=0.3,
        max_tokens=1024,
    )
    
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain


def ask(chain, question: str) -> dict:
    """Pose une question au système RAG."""
    print(f"\n💬 Question : {question}")
    print("⏳ Recherche et génération en cours...")
    
    response = chain.invoke(question)
    
    print(f"🤖 Réponse :\n{response}")
    
    return {
        "question": question,
        "response": response,
    }


# === POINT D'ENTRÉE : MODE INTERACTIF ===

if __name__ == "__main__":
    import time
    
    print("=" * 60)
    print("  🤖 CHATBOT PULS-EVENTS (POC RAG v2)")
    print("  Assistant culturel Île-de-France")
    print("=" * 60)
    print("  Tapez 'quit' ou 'q' pour quitter")
    print("  Tapez 'exemples' pour voir des exemples de questions")
    print("=" * 60 + "\n")
    
    print("🔧 Initialisation du système RAG...")
    chain = build_rag_chain()
    print("✅ Système prêt !\n")
    
    EXAMPLES = [
        "Quels concerts ont lieu à Paris ?",
        "Y a-t-il des expositions pour enfants en Île-de-France ?",
        "Je cherche un spectacle de théâtre gratuit",
        "Quels événements culturels à Versailles ?",
        "Recommande-moi une sortie en famille pour ce weekend",
    ]
    
    last_call_time = 0
    MIN_DELAY = 4  # Secondes minimum entre deux appels API (Free Tier)
    
    while True:
        user_input = input("\n🎭 Vous : ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ("quit", "q", "exit"):
            print("\n👋 À bientôt sur Puls-Events !")
            break
        
        if user_input.lower() == "exemples":
            print("\n📋 Exemples de questions :")
            for ex in EXAMPLES:
                print(f"   • {ex}")
            continue
        
        # Rate limiting côté client
        elapsed = time.time() - last_call_time
        if elapsed < MIN_DELAY:
            wait = MIN_DELAY - elapsed
            print(f"   ⏳ Pause de {wait:.0f}s (rate limit Free Tier)...")
            time.sleep(wait)
        
        try:
            result = ask(chain, user_input)
            last_call_time = time.time()
        except Exception as e:
            error_msg = str(e).lower()
            if "429" in error_msg or "rate" in error_msg or "limit" in error_msg:
                print(f"\n⚠️  Rate limit atteint. Attente de 30s...")
                time.sleep(30)
                try:
                    result = ask(chain, user_input)
                    last_call_time = time.time()
                except Exception as e2:
                    print(f"\n❌ Erreur persistante : {e2}")
            else:
                print(f"\n❌ Erreur : {e}")
                print("   Réessayez dans quelques secondes.")
