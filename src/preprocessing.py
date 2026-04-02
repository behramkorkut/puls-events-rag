"""
Pré-processing des événements pour la vectorisation.

Ce module transforme les événements nettoyés en documents textuels
prêts à être vectorisés puis indexés dans FAISS.

Pipeline :
1. Construction d'un texte riche par événement (toutes les infos combinées)
2. Découpage en chunks si le texte est trop long
3. Ajout de métadonnées pour chaque chunk

AMÉLIORATION v2 : le titre et le lieu sont répétés en tête de chaque chunk
pour éviter la perte de contexte lors du découpage.
"""

import json
import os
from src.config import CLEAN_DATA_PATH, DATA_DIR


# === CONFIGURATION DU CHUNKING ===

MAX_CHUNK_SIZE = 1500      # Augmenté pour réduire le nombre de découpages
CHUNK_OVERLAP = 150        # Chevauchement entre chunks


def build_event_text(event: dict) -> str:
    """
    Construit un texte riche à partir des données d'un événement.
    """
    parts = []
    
    title = event.get("title", "")
    if title:
        parts.append(f"Événement : {title}")
    
    description = event.get("description", "")
    if description:
        parts.append(f"Description : {description}")
    
    long_desc = event.get("long_description", "")
    if long_desc:
        parts.append(f"Détails : {long_desc[:500]}")
    
    daterange = event.get("daterange", "")
    if daterange:
        parts.append(f"Dates : {daterange}")
    
    location_parts = []
    if event.get("location_name"):
        location_parts.append(event["location_name"])
    if event.get("location_address"):
        location_parts.append(event["location_address"])
    if event.get("location_city"):
        location_parts.append(event["location_city"])
    if event.get("location_department"):
        location_parts.append(event["location_department"])
    
    if location_parts:
        parts.append(f"Lieu : {', '.join(location_parts)}")
    
    conditions = event.get("conditions", "")
    if conditions:
        parts.append(f"Conditions : {conditions}")
    
    keywords = event.get("keywords", [])
    if keywords:
        parts.append(f"Mots-clés : {', '.join(keywords)}")
    
    age_min = event.get("age_min")
    age_max = event.get("age_max")
    if age_min is not None or age_max is not None:
        age_str = "Public : "
        if age_min is not None and age_max is not None:
            age_str += f"de {age_min} à {age_max} ans"
        elif age_min is not None:
            age_str += f"à partir de {age_min} ans"
        elif age_max is not None:
            age_str += f"jusqu'à {age_max} ans"
        parts.append(age_str)
    
    return "\n".join(parts)


def build_chunk_header(event: dict) -> str:
    """
    Construit un en-tête court avec titre + lieu + dates.
    Cet en-tête est ajouté en début de CHAQUE chunk d'un même événement
    pour que le contexte essentiel ne soit jamais perdu.
    """
    parts = []
    
    title = event.get("title", "")
    if title:
        parts.append(f"Événement : {title}")
    
    city = event.get("location_city", "")
    name = event.get("location_name", "")
    if city or name:
        lieu = ", ".join(filter(None, [name, city]))
        parts.append(f"Lieu : {lieu}")
    
    daterange = event.get("daterange", "")
    if daterange:
        parts.append(f"Dates : {daterange}")
    
    return "\n".join(parts)


def chunk_text(text: str, header: str = "", max_size: int = MAX_CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    """
    Découpe un texte en chunks avec chevauchement.
    Si un header est fourni, il est ajouté en début de chaque chunk
    (sauf le premier qui contient déjà ces infos).
    """
    if len(text) <= max_size:
        return [text]
    
    chunks = []
    start = 0
    # Le premier chunk prend toute la taille, les suivants réservent de la place pour le header
    effective_max = max_size
    
    while start < len(text):
        end = start + effective_max
        
        if end < len(text):
            last_newline = text.rfind('\n', start, end)
            last_period = text.rfind('. ', start, end)
            cut_point = max(last_newline, last_period)
            if cut_point > start:
                end = cut_point + 1
        
        chunk = text[start:end].strip()
        if chunk:
            # Ajouter le header aux chunks suivants (pas le premier)
            if chunks and header:
                chunk = header + "\n---\n" + chunk
            chunks.append(chunk)
        
        start = end - overlap
        # Après le premier chunk, réserver de la place pour le header
        if not chunks:
            effective_max = max_size
        else:
            effective_max = max_size - len(header) - 10
    
    return chunks


def prepare_documents(events: list = None) -> list:
    """
    Pipeline complet de pré-processing.
    """
    if events is None:
        print(f"📂 Chargement depuis {CLEAN_DATA_PATH}...")
        with open(CLEAN_DATA_PATH, "r", encoding="utf-8") as f:
            events = json.load(f)
    
    nb_events = len(events)
    print(f"📝 Pré-processing de {nb_events} événements...")
    
    documents = []
    total_chunks = 0
    multi_chunk_events = 0
    total_chars = 0
    
    for i, event in enumerate(events):
        if (i + 1) % 500 == 0:
            print(f"   ⏳ {i + 1}/{nb_events} événements traités...")
        
        # 1. Construire le texte complet
        text = build_event_text(event)
        
        if not text.strip():
            continue
        
        # 2. Construire le header (pour les chunks secondaires)
        header = build_chunk_header(event)
        
        # 3. Découper en chunks
        chunks = chunk_text(text, header=header)
        
        if len(chunks) > 1:
            multi_chunk_events += 1
        
        # 4. Créer un document par chunk
        for j, chunk in enumerate(chunks):
            doc = {
                "text": chunk,
                "metadata": {
                    "uid": event.get("uid"),
                    "title": event.get("title", ""),
                    "url": event.get("url", ""),
                    "location_city": event.get("location_city", ""),
                    "location_department": event.get("location_department", ""),
                    "daterange": event.get("daterange", ""),
                    "first_date_begin": event.get("first_date_begin", ""),
                    "chunk_index": j,
                    "total_chunks": len(chunks),
                },
            }
            documents.append(doc)
            total_chunks += 1
            total_chars += len(chunk)
    
    avg_size = total_chars // total_chunks if total_chunks > 0 else 0
    
    print(f"\n   ✅ {total_chunks} chunks créés à partir de {nb_events} événements")
    print(f"   📄 {multi_chunk_events} événements découpés en plusieurs chunks")
    print(f"   📏 Taille moyenne des chunks : {avg_size} caractères")
    
    return documents


# === POINT D'ENTRÉE ===

if __name__ == "__main__":
    print("=" * 60)
    print("  PRÉ-PROCESSING DES ÉVÉNEMENTS (v2)")
    print("=" * 60 + "\n")
    
    documents = prepare_documents()
    
    docs_path = os.path.join(DATA_DIR, "documents.json")
    print(f"\n💾 Sauvegarde de {len(documents)} documents...")
    with open(docs_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    print(f"✅ Documents sauvegardés → {docs_path}")
    
    print("\n📋 Exemples de documents :")
    for doc in documents[:3]:
        print("-" * 40)
        print(doc["text"][:400])
        print(f"  [Métadonnées: {doc['metadata']['title'][:40]} | {doc['metadata']['location_city']}]")
