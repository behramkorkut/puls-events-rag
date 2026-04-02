"""
Collecte des événements culturels depuis OpenDataSoft (agrégateur OpenAgenda).
Périmètre : Île-de-France, événements de moins d'un an.

Source : https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/
API Doc : https://public.opendatasoft.com/api/explore/v2.1/

L'API OpenDataSoft offre un accès simplifié à l'ensemble des événements
publics publiés sur OpenAgenda, avec des filtres SQL-like puissants.
Pas besoin de clé API — le dataset est en open data.
"""

import requests
import json
import time
import os
import re
from datetime import datetime, timedelta

from src.config import (
    ODS_BASE_URL,
    ODS_DATASET,
    DATA_DIR,
    RAW_DATA_PATH,
    CLEAN_DATA_PATH,
    TARGET_REGION,
    DATE_MIN,
    DATE_MAX,
    MAX_EVENTS,
)


# ===================================================================
#  1. COLLECTE DES DONNÉES BRUTES
# ===================================================================

def fetch_events(
    region: str = TARGET_REGION,
    date_min: str = DATE_MIN,
    date_max: str = DATE_MAX,
    max_events: int = MAX_EVENTS,
    batch_size: int = 100,
) -> list:
    """
    Récupère les événements depuis l'API OpenDataSoft avec pagination.
    
    L'API supporte des requêtes SQL-like via le paramètre 'where'.
    La pagination se fait via 'offset' et 'limit'.
    Limite max par appel : 100 records.
    
    Args:
        region: Région géographique cible
        date_min: Date de début (format YYYY-MM-DD)
        date_max: Date de fin (format YYYY-MM-DD)
        max_events: Nombre maximum d'événements à récupérer
        batch_size: Nombre d'événements par appel API (max 100)
    
    Returns:
        Liste de dictionnaires (événements bruts)
    """
    url = f"{ODS_BASE_URL}/catalog/datasets/{ODS_DATASET}/records"
    
    # Filtre SQL-like :
    # - Région = Île-de-France
    # - Date de début entre date_min et date_max
    # - Titre non null (exclure les événements sans contenu FR)
    # - Description non null
    where_clause = (
        f'location_region="{region}" '
        f'AND firstdate_begin>="{date_min}" '
        f'AND firstdate_begin<="{date_max}" '
        f'AND title_fr IS NOT NULL '
        f'AND description_fr IS NOT NULL'
    )
    
    all_records = []
    offset = 0
    
    print(f"🔍 Requête : {where_clause}")
    print(f"📊 Objectif : {max_events} événements max\n")
    
    while offset < max_events:
        params = {
            "where": where_clause,
            "limit": min(batch_size, max_events - offset),
            "offset": offset,
            "order_by": "firstdate_begin DESC",
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            print(f"   ❌ Erreur API à l'offset {offset} : {e}")
            break
        
        records = data.get("results", [])
        total_count = data.get("total_count", 0)
        
        if offset == 0:
            print(f"📊 Total disponible sur OpenDataSoft : {total_count} événements")
            print(f"   (on en récupère max {min(max_events, total_count)})\n")
        
        if not records:
            break
        
        all_records.extend(records)
        offset += len(records)
        
        print(f"   📥 Batch {offset // batch_size} : +{len(records)} "
              f"(total : {len(all_records)}/{min(max_events, total_count)})")
        
        # Si on a tout récupéré
        if offset >= total_count:
            break
        
        # Pause pour ne pas surcharger l'API
        time.sleep(0.3)
    
    print(f"\n✅ {len(all_records)} événements bruts récupérés")
    return all_records


# ===================================================================
#  2. NETTOYAGE ET STRUCTURATION
# ===================================================================

def clean_html(text: str) -> str:
    """Supprime les balises HTML et nettoie le texte."""
    if not text:
        return ""
    # Supprime les balises HTML
    text = re.sub(r'<[^>]+>', ' ', text)
    # Supprime les sauts de ligne multiples
    text = re.sub(r'\n\s*\n', '\n', text)
    # Supprime les espaces multiples
    text = re.sub(r' +', ' ', text)
    return text.strip()


def extract_event(record: dict) -> dict:
    """
    Extrait et structure les données utiles d'un enregistrement brut.
    
    On transforme le format OpenDataSoft en un format propre et plat,
    plus facile à manipuler pour le chunking et la vectorisation.
    
    Args:
        record: Enregistrement brut de l'API OpenDataSoft
    
    Returns:
        Dictionnaire nettoyé avec les champs essentiels
    """
    # Coordonnées GPS
    coords = record.get("location_coordinates", {}) or {}
    
    # Nettoyage des descriptions
    title = (record.get("title_fr") or "").strip()
    description = (record.get("description_fr") or "").strip()
    long_description = clean_html(record.get("longdescription_fr") or "")
    conditions = (record.get("conditions_fr") or "").strip()
    
    # Keywords
    keywords = record.get("keywords_fr") or []
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",")]
    
    # Dates lisibles
    daterange = (record.get("daterange_fr") or "").strip()
    
    return {
        "uid": record.get("uid"),
        "title": title,
        "slug": record.get("slug", ""),
        "url": record.get("canonicalurl", ""),
        "description": description,
        "long_description": long_description,
        "conditions": conditions,
        "keywords": keywords,
        "daterange": daterange,
        "first_date_begin": record.get("firstdate_begin", ""),
        "first_date_end": record.get("firstdate_end", ""),
        "last_date_begin": record.get("lastdate_begin", ""),
        "last_date_end": record.get("lastdate_end", ""),
        "location_name": (record.get("location_name") or "").strip(),
        "location_address": (record.get("location_address") or "").strip(),
        "location_city": (record.get("location_city") or "").strip(),
        "location_department": (record.get("location_department") or "").strip(),
        "location_region": (record.get("location_region") or "").strip(),
        "location_lat": coords.get("lat"),
        "location_lng": coords.get("lon"),
        "image_url": record.get("image") or record.get("thumbnail") or "",
        "origin_agenda": (record.get("originagenda_title") or "").strip(),
        "age_min": record.get("age_min"),
        "age_max": record.get("age_max"),
    }


def clean_events(raw_records: list) -> list:
    """
    Pipeline de nettoyage complet :
    1. Extraction des champs utiles
    2. Dédoublonnage par UID
    3. Filtrage des événements incomplets
    
    Args:
        raw_records: Liste d'enregistrements bruts
    
    Returns:
        Liste d'événements nettoyés
    """
    print("\n🧹 Nettoyage des données...")
    
    seen_uids = set()
    clean = []
    skipped_duplicate = 0
    skipped_empty = 0
    
    for record in raw_records:
        uid = record.get("uid")
        
        # Dédoublonnage
        if uid in seen_uids:
            skipped_duplicate += 1
            continue
        seen_uids.add(uid)
        
        # Extraction
        event = extract_event(record)
        
        # Filtrage : on garde uniquement les événements avec titre ET description
        if not event["title"] or not event["description"]:
            skipped_empty += 1
            continue
        
        clean.append(event)
    
    print(f"   ✅ {len(clean)} événements propres")
    print(f"   🔄 {skipped_duplicate} doublons supprimés")
    print(f"   🗑️  {skipped_empty} événements incomplets supprimés")
    
    return clean


# ===================================================================
#  3. SAUVEGARDE / CHARGEMENT
# ===================================================================

def save_json(data: list, filepath: str):
    """Sauvegarde une liste en JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"💾 {len(data)} éléments sauvegardés → {filepath}")


def load_json(filepath: str) -> list:
    """Charge une liste depuis un fichier JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# ===================================================================
#  4. POINT D'ENTRÉE
# ===================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  COLLECTE DES ÉVÉNEMENTS CULTURELS")
    print("  Source : OpenDataSoft / OpenAgenda")
    print("=" * 60)
    print(f"  📍 Région      : {TARGET_REGION}")
    print(f"  📅 Depuis      : {DATE_MIN}")
    print(f"  📅 Jusqu'au    : {DATE_MAX}")
    print(f"  🎯 Max events  : {MAX_EVENTS}")
    print("=" * 60 + "\n")
    
    # Étape 1 : Collecte
    raw_events = fetch_events()
    save_json(raw_events, RAW_DATA_PATH)
    
    # Étape 2 : Nettoyage
    clean = clean_events(raw_events)
    save_json(clean, CLEAN_DATA_PATH)
    
    # Résumé
    print("\n" + "=" * 60)
    print("  📊 RÉSUMÉ")
    print("=" * 60)
    
    if clean:
        cities = set(e["location_city"] for e in clean if e["location_city"])
        departments = set(e["location_department"] for e in clean if e["location_department"])
        agendas = set(e["origin_agenda"] for e in clean if e["origin_agenda"])
        
        print(f"  📊 Total événements : {len(clean)}")
        print(f"  🏙️  Villes           : {len(cities)}")
        print(f"  🏛️  Départements     : {', '.join(sorted(departments))}")
        print(f"  📅 Agendas source   : {len(agendas)}")
        
        print("\n  📋 Exemples d'événements :")
        for e in clean[:5]:
            date_str = e['first_date_begin'][:10] if e['first_date_begin'] else 'N/A'
            print(f"     • {e['title'][:55]:55s} | {e['location_city']:15s} | {date_str}")
        
        print(f"\n  📁 Données brutes  : {RAW_DATA_PATH}")
        print(f"  📁 Données propres : {CLEAN_DATA_PATH}")
