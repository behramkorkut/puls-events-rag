# 🎭 Puls-Events RAG — Assistant Culturel Île-de-France

Proof of Concept d'un chatbot intelligent de recommandation d'événements culturels, 
basé sur un système de Retrieval-Augmented Generation (RAG).

## Description

Ce projet implémente un assistant conversationnel capable de recommander des événements 
culturels en Île-de-France (concerts, expositions, théâtre, ateliers...) en s'appuyant sur 
des données réelles issues d'OpenAgenda.

Le système utilise :
- **FAISS** pour la recherche sémantique dans une base vectorielle
- **Mistral AI** pour la génération d'embeddings et de réponses
- **LangChain** pour l'orchestration du pipeline RAG

## 🏗️ Architecture
```bash 
Utilisateur → Question 
                ↓ 
        [LangChain orchestre] 
                ↓ 
        Recherche FAISS → Documents pertinents (événements) 
                            ↓ Contexte + Question → Mistral LLM 
                                                        ↓ Réponse augmentée et personnalisée
```


## Structure du projet
```bash
puls-events-rag/ 
├── src/ 
│   ├── config.py # Configuration et variables d'environnement 
│   ├── data_collection.py # Collecte depuis OpenDataSoft/OpenAgenda 
│   ├── preprocessing.py # Nettoyage, chunking et préparation des documents 
│   ├── vectorstore.py # Construction et gestion de l'index FAISS 
│   ├── rag_chain.py # Pipeline RAG avec LangChain + Mistral 
│   └── evaluation.py # Évaluation avec jeu de test annoté 
├── tests/ 
│   └── test_data_validation.py # Tests unitaires (région, dates, complétude) 
├── data/ # Données collectées et index FAISS 
├── docs/ # Rapport technique et présentation 
├── .env # Clés API (non versionné) 
├── .gitignore 
├── requirements.txt 
└── README.md
```


## Installation

### Prérequis
- Python 3.11+
- Un compte Mistral AI avec clé API

### Mise en place

```bash
# Cloner le repo
git clone <url-du-repo>
cd puls-events-rag

# Créer et activer l'environnement virtuel
python3.11 -m venv venv
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt

# Configurer les clés API
cp .env.example .env
# Éditer .env avec votre clé MISTRAL_API_KEY
```

## Pipeline de données
1. Collecte des données

python -m src.data_collection

Récupère ~2000 événements culturels en Île-de-France depuis OpenDataSoft (agrégateur OpenAgenda).

2. Pré-processing

python -m src.preprocessing

Transforme les événements en documents textuels et les découpe en chunks optimisés pour la vectorisation.
3. Construction de la base vectorielle

python -m src.vectorstore

Vectorise les documents via Mistral Embed et les indexe dans FAISS.
4. Lancer le chatbot

python -m src.rag_chain

5. Évaluation

python -m src.evaluation

Évalue le système sur un jeu de 10 questions annotées.

## Tests

python -m pytest tests/test_data_validation.py -v

Vérifie que les données collectées respectent les contraintes :

    Événements en Île-de-France uniquement
    Événements de moins d'un an
    Données complètes (titre, description, UID)
    Absence de doublons

### Résultats du POC
Métrique 	Score
Element Recall 	95%
Pertinence (LLM) 	4.5/5
Exactitude (LLM) 	3.5/5
Complétude (LLM) 	3.6/5
Score global 	3.9/5

## Configuration
Variable 	Description
MISTRAL_API_KEY 	Clé API Mistral AI
TARGET_REGION 	Région cible (défaut : Île-de-France)
MAX_EVENTS 	Nombre max d'événements à collecter
MISTRAL_EMBED_MODEL 	Modèle d'embeddings (défaut : mistral-embed)
MISTRAL_CHAT_MODEL 	Modèle de chat (défaut : mistral-small-latest)


## Technologies

    Python 3.11
    LangChain — orchestration du pipeline RAG
    FAISS (faiss-cpu) — base de données vectorielle
    Mistral AI — embeddings + génération de réponses
    OpenDataSoft API — source de données événementielles

📝 Auteur

Behram K. — Data Engineer

📄 Licence

Projet réalisé dans le cadre d'une formation en Data Engineering.