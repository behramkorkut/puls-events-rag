"""Configuration centralisée du projet Puls-Events RAG."""

import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

# === Clés API ===
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

# === Source de données : OpenDataSoft (agrégateur OpenAgenda) ===
ODS_BASE_URL = "https://public.opendatasoft.com/api/explore/v2.1"
ODS_DATASET = "evenements-publics-openagenda"

# === Paramètres de collecte ===
TARGET_REGION = "Île-de-France"

# Événements de moins d'un an (demande de Jérémy)
DATE_MIN = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
DATE_MAX = (datetime.now() + timedelta(days=90)).strftime("%Y-%m-%d")  # +3 mois à venir

MAX_EVENTS = 2000  # Limite raisonnable pour le POC

# === Chemins fichiers ===
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "events_raw.json")
CLEAN_DATA_PATH = os.path.join(DATA_DIR, "events_clean.json")
FAISS_INDEX_DIR = os.path.join(DATA_DIR, "faiss_index")

# === Modèle Mistral ===
MISTRAL_EMBED_MODEL = "mistral-embed"
MISTRAL_CHAT_MODEL = "mistral-small-latest"

# === Vérifications ===
if not MISTRAL_API_KEY:
    print("⚠️  MISTRAL_API_KEY non configurée dans .env")
