"""
Construction et gestion de la base vectorielle FAISS.

Ce module :
1. Charge les documents pré-processés (chunks + métadonnées)
2. Vectorise chaque chunk via l'API Mistral Embed
3. Indexe les vecteurs dans FAISS
4. Permet de sauvegarder/charger l'index
5. Expose une fonction de recherche par similarité

L'intégration avec LangChain permet d'utiliser FAISS comme
un "retriever" directement dans la chaîne RAG.
"""

import json
import os
import time

from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


from src.config import (
    MISTRAL_API_KEY,
    MISTRAL_EMBED_MODEL,
    DATA_DIR,
    FAISS_INDEX_DIR,
)


# Chemin des documents pré-processés
DOCUMENTS_PATH = os.path.join(DATA_DIR, "documents.json")


def load_documents(filepath: str = DOCUMENTS_PATH) -> list[Document]:
    """
    Charge les documents pré-processés et les convertit en objets
    LangChain Document.
    
    LangChain utilise sa propre classe Document qui contient :
    - page_content : le texte du chunk
    - metadata : les métadonnées associées
    
    C'est ce format que FAISS (via LangChain) attend en entrée.
    
    Args:
        filepath: Chemin vers documents.json
    
    Returns:
        Liste d'objets LangChain Document
    """
    print(f"📂 Chargement des documents depuis {filepath}...")
    
    with open(filepath, "r", encoding="utf-8") as f:
        raw_docs = json.load(f)
    
    documents = []
    for doc in raw_docs:
        documents.append(
            Document(
                page_content=doc["text"],
                metadata=doc["metadata"],
            )
        )
    
    print(f"   ✅ {len(documents)} documents chargés")
    return documents


def get_embeddings_model() -> MistralAIEmbeddings:
    """
    Initialise le modèle d'embeddings Mistral.
    
    MistralAIEmbeddings est le wrapper LangChain qui appelle
    l'API Mistral pour transformer du texte en vecteurs.
    
    Le modèle 'mistral-embed' produit des vecteurs de 1024 dimensions.
    
    Returns:
        Instance de MistralAIEmbeddings
    """
    print(f"🤖 Initialisation du modèle d'embeddings : {MISTRAL_EMBED_MODEL}")
    
    embeddings = MistralAIEmbeddings(
        model=MISTRAL_EMBED_MODEL,
        api_key=MISTRAL_API_KEY,
    )
    
    return embeddings


def build_vectorstore(
    documents: list[Document] = None,
    batch_size: int = 25,
) -> FAISS:
    """
    Construit la base vectorielle FAISS à partir des documents.
    
    Le processus :
    1. Chaque document est envoyé à l'API Mistral Embed
    2. L'API retourne un vecteur de 1024 dimensions
    3. FAISS indexe ce vecteur avec ses métadonnées
    
    On traite par batches pour respecter les limites de l'API Mistral
    et éviter les timeouts.
    
    Args:
        documents: Liste de LangChain Documents
        batch_size: Nombre de documents par appel API
    
    Returns:
        Instance FAISS prête pour la recherche
    """
    if documents is None:
        documents = load_documents()
    
    embeddings = get_embeddings_model()
    
    total = len(documents)
    print(f"\n🔨 Construction de l'index FAISS ({total} documents)...")
    print(f"   Batch size : {batch_size}")
    print(f"   Nombre de batches estimé : {(total // batch_size) + 1}\n")
    
    # On construit l'index par batches pour éviter de surcharger l'API
    vectorstore = None
    
    for i in range(0, total, batch_size):
        batch = documents[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (total // batch_size) + 1
        
        print(f"   📦 Batch {batch_num}/{total_batches} "
              f"({len(batch)} docs, {i+len(batch)}/{total} total)...")
        
        try:
            if vectorstore is None:
                # Premier batch : crée l'index
                vectorstore = FAISS.from_documents(batch, embeddings)
            else:
                # Batches suivants : ajoute à l'index existant
                batch_store = FAISS.from_documents(batch, embeddings)
                vectorstore.merge_from(batch_store)
        except Exception as e:
            print(f"   ⚠️  Erreur batch {batch_num} : {e}")
            print(f"   ⏳ Pause de 30s avant retry...")
            time.sleep(30)
            try:
                if vectorstore is None:
                    vectorstore = FAISS.from_documents(batch, embeddings)
                else:
                    batch_store = FAISS.from_documents(batch, embeddings)
                    vectorstore.merge_from(batch_store)
            except Exception as e2:
                print(f"   ❌ Échec définitif batch {batch_num} : {e2}")
                continue
        
        # Pause entre les batches pour respecter le rate limit
        time.sleep(2)
    
    if vectorstore:
        print(f"\n   ✅ Index FAISS construit : {vectorstore.index.ntotal} vecteurs")
    
    return vectorstore


def save_vectorstore(vectorstore: FAISS, path: str = FAISS_INDEX_DIR):
    """
    Sauvegarde l'index FAISS sur disque.
    
    FAISS peut sérialiser son index sur disque, ce qui permet de
    le recharger sans refaire toute la vectorisation (qui coûte
    des appels API et du temps).
    
    LangChain sauvegarde deux fichiers :
    - index.faiss : l'index vectoriel
    - index.pkl : les métadonnées et le mapping ID → document
    """
    os.makedirs(path, exist_ok=True)
    vectorstore.save_local(path)
    print(f"💾 Index FAISS sauvegardé → {path}")


def load_vectorstore(path: str = FAISS_INDEX_DIR) -> FAISS:
    """
    Charge un index FAISS depuis le disque.
    
    Permet de réutiliser un index déjà construit sans refaire
    les appels API d'embeddings.
    
    Args:
        path: Chemin du dossier contenant l'index
    
    Returns:
        Instance FAISS prête pour la recherche
    """
    print(f"📂 Chargement de l'index FAISS depuis {path}...")
    
    embeddings = get_embeddings_model()
    
    vectorstore = FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True,  # Nécessaire pour charger les pickles
    )
    
    print(f"   ✅ Index chargé : {vectorstore.index.ntotal} vecteurs")
    return vectorstore


def search(vectorstore: FAISS, query: str, k: int = 5) -> list[Document]:
    """
    Recherche les documents les plus similaires à une requête.
    
    Le processus :
    1. La requête est vectorisée par le même modèle Mistral Embed
    2. FAISS calcule la distance entre ce vecteur et tous les vecteurs indexés
    3. Les K plus proches sont retournés
    
    Args:
        vectorstore: Index FAISS
        query: Question de l'utilisateur
        k: Nombre de résultats à retourner
    
    Returns:
        Liste de Documents les plus pertinents
    """
    results = vectorstore.similarity_search(query, k=k)
    return results


# === POINT D'ENTRÉE ===

if __name__ == "__main__":
    print("=" * 60)
    print("  CONSTRUCTION DE LA BASE VECTORIELLE FAISS")
    print("=" * 60 + "\n")
    
    # Étape 1 : Charger les documents
    documents = load_documents()
    
    # Étape 2 : Construire l'index
    vectorstore = build_vectorstore(documents)
    
    # Étape 3 : Sauvegarder
    if vectorstore:
        save_vectorstore(vectorstore)
        
        # Étape 4 : Test de recherche
        print("\n" + "=" * 60)
        print("  🧪 TEST DE RECHERCHE")
        print("=" * 60)
        
        test_queries = [
            "concert de jazz à Paris",
            "exposition pour enfants",
            "théâtre ce weekend",
            "événement gratuit en plein air",
            "musée à visiter en famille",
        ]
        
        for query in test_queries:
            print(f"\n🔍 Requête : \"{query}\"")
            results = search(vectorstore, query, k=3)
            for j, doc in enumerate(results):
                title = doc.metadata.get("title", "Sans titre")
                city = doc.metadata.get("location_city", "?")
                date = doc.metadata.get("daterange", "?")
                print(f"   {j+1}. {title[:60]} | {city} | {date[:40]}")
