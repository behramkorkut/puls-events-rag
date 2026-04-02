"""
Tests unitaires pour valider les données collectées.

Vérifie que :
- Les événements sont dans la région géographique cible (Île-de-France)
- Les événements sont récents (moins d'un an)
- Les données sont complètes (titre, description, lieu)
- Il n'y a pas de doublons

Usage : python -m pytest tests/test_data_validation.py -v
"""

import json
import os
import pytest
from datetime import datetime, timedelta


# === CONFIGURATION ===

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CLEAN_DATA_PATH = os.path.join(DATA_DIR, "events_clean.json")
TARGET_REGION = "Île-de-France"
MAX_AGE_DAYS = 365  # Événements de moins d'un an


# === FIXTURES ===

@pytest.fixture(scope="module")
def events():
    """Charge les événements nettoyés depuis le fichier JSON."""
    assert os.path.exists(CLEAN_DATA_PATH), (
        f"Fichier introuvable : {CLEAN_DATA_PATH}\n"
        f"Lancez d'abord : python -m src.data_collection"
    )
    with open(CLEAN_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data) > 0, "Le fichier est vide — aucun événement chargé"
    return data


# === TESTS ===

class TestDataExists:
    """Vérifie que les données existent et sont non vides."""
    
    def test_file_exists(self):
        """Le fichier events_clean.json doit exister."""
        assert os.path.exists(CLEAN_DATA_PATH), \
            f"Le fichier {CLEAN_DATA_PATH} n'existe pas."
    
    def test_minimum_events(self, events):
        """On doit avoir un nombre significatif d'événements pour le POC."""
        assert len(events) >= 100, \
            f"Seulement {len(events)} événements — trop peu pour un POC pertinent."
    
    def test_file_is_valid_json(self):
        """Le fichier doit être du JSON valide."""
        with open(CLEAN_DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)  # Lève une exception si JSON invalide
        assert isinstance(data, list), "Le JSON doit contenir une liste."


class TestRegionFilter:
    """Vérifie que les événements sont dans la bonne région géographique."""
    
    def test_all_events_in_target_region(self, events):
        """Tous les événements doivent être en Île-de-France."""
        # Variantes connues du nom de la région dans les données
        valid_regions = {"Île-de-France", "île-de-france", "Ile-de-France", "ile-de-france"}
        
        wrong_region = []
        for e in events:
            region = (e.get("location_region") or "").strip()
            if region and region not in valid_regions:
                wrong_region.append({
                    "uid": e["uid"],
                    "title": e["title"][:50],
                    "region": region,
                })
        
        assert len(wrong_region) == 0, (
            f"{len(wrong_region)} événements hors Île-de-France détectés.\n"
            f"Exemples : {wrong_region[:5]}"
        )
    
    def test_events_have_city(self, events):
        """La majorité des événements doivent avoir une ville renseignée."""
        with_city = sum(1 for e in events if e.get("location_city"))
        ratio = with_city / len(events)
        assert ratio > 0.7, (
            f"Seulement {ratio:.0%} des événements ont une ville. "
            f"Attendu : > 70%"
        )


class TestDateFilter:
    """Vérifie que les événements sont récents (moins d'un an)."""
    
    def test_all_events_within_one_year(self, events):
        """Tous les événements doivent avoir une date de début < 1 an."""
        now = datetime.now()
        cutoff = now - timedelta(days=MAX_AGE_DAYS)
        
        too_old = []
        for e in events:
            date_str = e.get("first_date_begin", "")
            if not date_str:
                continue
            
            try:
                # Les dates sont en ISO format : "2025-04-02T07:00:00+00:00"
                event_date = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                event_date_naive = event_date.replace(tzinfo=None)
                
                if event_date_naive < cutoff:
                    too_old.append({
                        "uid": e["uid"],
                        "title": e["title"][:50],
                        "date": date_str[:10],
                    })
            except (ValueError, TypeError):
                continue
        
        assert len(too_old) == 0, (
            f"{len(too_old)} événements plus vieux qu'un an détectés.\n"
            f"Date limite : {cutoff.strftime('%Y-%m-%d')}\n"
            f"Exemples : {too_old[:5]}"
        )
    
    def test_events_have_dates(self, events):
        """Tous les événements doivent avoir une date de début."""
        without_date = [e for e in events if not e.get("first_date_begin")]
        assert len(without_date) == 0, (
            f"{len(without_date)} événements sans date de début."
        )


class TestDataCompleteness:
    """Vérifie la complétude des données."""
    
    def test_all_events_have_title(self, events):
        """Tous les événements doivent avoir un titre."""
        without_title = [e for e in events if not e.get("title")]
        assert len(without_title) == 0, \
            f"{len(without_title)} événements sans titre."
    
    def test_all_events_have_description(self, events):
        """Tous les événements doivent avoir une description."""
        without_desc = [e for e in events if not e.get("description")]
        assert len(without_desc) == 0, \
            f"{len(without_desc)} événements sans description."
    
    def test_all_events_have_uid(self, events):
        """Tous les événements doivent avoir un identifiant unique."""
        without_uid = [e for e in events if not e.get("uid")]
        assert len(without_uid) == 0, \
            f"{len(without_uid)} événements sans UID."


class TestNoDuplicates:
    """Vérifie l'absence de doublons."""
    
    def test_no_duplicate_uids(self, events):
        """Il ne doit pas y avoir deux événements avec le même UID."""
        uids = [e["uid"] for e in events]
        duplicates = set(uid for uid in uids if uids.count(uid) > 1)
        assert len(duplicates) == 0, (
            f"{len(duplicates)} UIDs en doublon : {list(duplicates)[:10]}"
        )
