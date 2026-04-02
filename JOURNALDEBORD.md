# Mission RAG - Assistant de Recommandation d'Événements Culturels

## Vue d'ensemble du projet

Imagine le flux suivant :
```bash 
Utilisateur pose une question
        ↓
   [LangChain orchestre]
        ↓
   Recherche dans FAISS ──→ Documents pertinents (événements)
        ↓
   Contexte + Question envoyés à Mistral (LLM)
        ↓
   Réponse augmentée et personnalisée
   ```

RAG = Retrieval-Augmented Generation. Au lieu de demander au LLM de tout inventer (et potentiellement halluciner), on lui fournit des documents pertinents extraits de notre base vectorielle. Il génère alors une réponse fondée sur des données réelles.

Les briques technologiques :

    OpenAgenda API → source de données (événements culturels)
    FAISS (Facebook AI Similarity Search) → base de données vectorielle pour stocker et rechercher des embeddings

    Mistral AI → le LLM qui génère les réponses + le modèle d'embeddings

    LangChain → le framework qui orchestre tout le pipeline RAG

## Étape 1 : Préparation de l'environnement de travail

1.1 — Vérifions d'abord ta version de Python

Ouvre ton terminal et lance :
```bash
python3 --version
```

On a besoin de Python 3.9+ minimum (idéalement 3.10 ou 3.11 pour la compatibilité optimale avec LangChain et FAISS).

1.2 Projet entièrement en local 
MacBook Pro M1 - 16G RAM 

1.3 — Création du projet et de l'environnement virtuel

Voici les commandes à exécuter une fois que tu m'auras confirmé ta version de Python :
```bash
# Crée le dossier du projet
mkdir puls-events-rag
cd puls-events-rag

# Initialise le repo Git
git init

# Crée l'environnement virtuel
python3 -m venv venv

# Active l'environnement virtuel
source venv/bin/activate

# Vérifie que tu es bien dans le venv
which python
# Devrait afficher quelque chose comme : /Users/.../puls-events-rag/venv/bin/python
```

    Note pédagogique — Pourquoi un environnement virtuel ? Un venv isole les dépendances de ton projet du reste de ton système. Si demain tu travailles sur un autre projet qui nécessite une version différente de LangChain, pas de conflit. C'est une pratique standard en entreprise et ça rend le projet reproductible (ce que Jérémy demande explicitement).


1.4 — Installation des dépendances

Une fois le venv activé :
```bash
# Mise à jour de pip
pip install --upgrade pip

# Installation des dépendances principales
pip install \
    langchain \
    langchain-community \
    langchain-mistralai \
    faiss-cpu \
    mistralai \
    python-dotenv \
    pandas \
    requests

# Génère le fichier requirements.txt
pip freeze > requirements.txt
```

1.5 — Structure du projet

Crée cette arborescence :
```bash
mkdir -p src tests data docs
touch src/__init__.py
touch src/data_collection.py
touch src/preprocessing.py
touch src/vectorstore.py
touch src/rag_chain.py
touch src/config.py
touch tests/__init__.py
touch tests/test_data_validation.py
touch .env
touch .gitignore
touch README.md

#Ce qui donne :

puls-events-rag/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration et variables d'env
│   ├── data_collection.py     # Collecte depuis OpenAgenda
│   ├── preprocessing.py       # Nettoyage et chunking
│   ├── vectorstore.py         # Création/chargement de l'index FAISS
│   └── rag_chain.py           # Pipeline RAG avec LangChain
├── tests/
│   ├── __init__.py
│   └── test_data_validation.py  # Tests unitaires
├── data/                      # Données brutes et traitées
├── docs/                      # Rapport technique, présentation
├── .env                       # Clés API (NON versionné)
├── .gitignore
├── requirements.txt
└── README.md
```
1.6 — Git init et fichier .gitignore


1.7 — Configuration des clés API

Tu vas avoir besoin de deux clés API :

    Mistral AI → va sur console.mistral.ai, crée un compte et génère une clé API
    OpenAgenda → va sur openagenda.com, crée un compte développeur et récupère ta clé API

Une fois obtenues, mets-les dans ton fichier .env :
```bash
# .env
MISTRAL_API_KEY=ta_cle_mistral_ici
OPENAGENDA_API_KEY=ta_cle_openagenda_ici
```


## Étape 2 : Collecte et pré-processing des données OpenAgenda
2.1 — Comprendre l'API OpenAgenda

Avant de coder, voyons comment fonctionne cette API.

La source de données : https://public.opendatasoft.com/explore/assets/evenements-publics-openagenda/   

L'API OpenDataSoft (public.opendatasoft.com) agrège TOUS les événements publics OpenAgenda dans un seul dataset. Ça veut dire qu'au lieu de devoir chercher agenda par agenda , on peut requêter directement l'ensemble avec des filtres SQL-like. 

On a 14 826 événements rien que pour l'Île-de-France sur la dernière année, et pas besoin de clé API OpenAgenda — cette API est publique et gratuite.

Les avantages : un seul endpoint à interroger, des filtres puissants (SQL-like avec where), les données sont déjà en français (title_fr, description_fr), la pagination est simple (offset/limit), et il n'y a pas besoin de clé API.

Conclusion : on n'a plus besoin de la clé OpenAgenda. On garde uniquement la clé Mistral.

Voici les fichiers mis à jour :
Config mise à jour (src/config.py) et data_collection.py 

2.3 — Lance la collecte
```bash
python -m src.data_collection
```

La collecte devrait être rapide (1-2 minutes pour ~2000 événements) car on n'a qu'un seul endpoint à interroger.

    
    
Résultats : 
2000 événements propres, 275 villes, 143 agendas source, zéro doublon — c'est un excellent résultat pour le POC ! La collecte est impeccable.

résumé des étapes  :

        Source : On utilise le dataset agrégé OpenDataSoft (evenements-publics-openagenda) plutôt que l'API OpenAgenda directe. Avantages : pas de clé API requise, filtres SQL-like, données déjà pré-structurées en français.
        Volume : ~14 800 événements disponibles en Île-de-France sur 1 an. On en récupère 2000 pour le POC.
        Nettoyage : suppression des balises HTML dans les descriptions longues, dédoublonnage par UID, filtrage des événements sans titre/description.
        Format : deux fichiers JSON — events_raw.json (données brutes) et events_clean.json (données structurées prêtes pour la vectorisation).

Avant de passer à l'étape 3, il faut faire deux choses : 
- les tests unitaires (demandés par Jérémy) pour valider la qualité des données, 
- et le pré-processing pour préparer les textes à la vectorisation.

2.4 — Tests unitaires (tests/test_data_validation.py)

Jérémy demande explicitement un fichier .py pour tester que les données correspondent bien à des événements de moins d'un an dans la bonne région. Voici le fichier :


Installe pytest et lance les tests :
```bash
pip install pytest
python -m pytest tests/test_data_validation.py -v
```

2.5 — Pré-processing pour la vectorisation (src/preprocessing.py)

Maintenant, l'étape cruciale : transformer chaque événement en document textuel que le modèle d'embeddings pourra comprendre, puis découper en chunks.

    Note pédagogique — Pourquoi le chunking ? 
    Les modèles d'embeddings ont une limite de tokens en entrée (ex: mistral-embed accepte ~8000 tokens). Mais surtout, un document trop long donne un vecteur "dilué" — il essaie de résumer trop d'infos en un seul point dans l'espace vectoriel. En découpant en chunks plus petits et ciblés, chaque vecteur capture un aspect précis de l'événement, ce qui améliore la pertinence de la recherche sémantique.

    Pour notre cas, la plupart des événements sont assez courts (titre + description + lieu). On va créer un document texte par événement qui combine toutes les infos utiles. Si le texte est trop long, on le découpe. Sinon, on garde un chunk unique — c'est la stratégie la plus adaptée pour des fiches événementielles.

2.6 — Lance le pré-processing et les tests
```bash
# 1. D'abord les tests unitaires
pip install pytest
python -m pytest tests/test_data_validation.py -v

# 2. Puis le pré-processing
python -m src.preprocessing
```

Note pédagogique : Le choix du format de texte pour les chunks est une décision d'architecture. On privilégie le texte brut avec préfixes sémantiques plutôt que le Markdown, car les modèles d'embeddings performent mieux sur du langage naturel. Docling n'est pas nécessaire ici car nos données sont déjà structurées (JSON via API), contrairement à un cas où l'on ingèrerait des PDFs ou documents scannés.


Résultats Pré-processing : 
2 secondes, 2242 chunks, taille moyenne de 712 caractères — c'est exactement ce qu'on voulait. Le pré-processing est nickel.

Petit point sur les chiffres : on a 2000 événements qui ont produit 2242 chunks, ce qui signifie que 242 événements (12%) avaient un texte trop long et ont été découpés en 2+ chunks. Les 1758 autres tiennent en un seul chunk. C'est un bon ratio — la majorité des fiches événementielles sont suffisamment concises.

On peut aussi noter que events_raw.json fait 8.4 Mo, events_clean.json 3.9 Mo (on a bien réduit en nettoyant), et documents.json 2.6 Mo. C'est tout à fait raisonnable.

Maintenant, on attaque le cœur du système !

## Étape 3 : Base de données vectorielle avec FAISS
Concepts clés : 

Voici ce qui va se passer dans cette étape :
```bash
documents.json (2242 chunks de texte)
        ↓
  Mistral Embed API  →  chaque chunk devient un vecteur de 1024 dimensions
        ↓
  FAISS indexe tous ces vecteurs
        ↓
  Quand l'utilisateur pose une question :
    1. La question est aussi vectorisée
    2. FAISS trouve les K vecteurs les plus proches
    3. On récupère les textes correspondants
```

**FAISS (Facebook AI Similarity Search)** est une bibliothèque développée par Meta Research. Elle est conçue pour rechercher très rapidement des vecteurs similaires parmi des millions (voire des milliards) de vecteurs. Au lieu de comparer un vecteur à chaque autre vecteur un par un (ce qui serait très lent), FAISS utilise des structures d'index optimisées.

Pour le POC, on utilise IndexFlatL2 — l'index le plus simple, qui fait une recherche exacte par distance euclidienne L2. 
C'est parfait pour nos 2242 vecteurs. En production, avec des millions de vecteurs, on utiliserait des index approximatifs comme IndexIVFFlat ou IndexHNSW qui sont beaucoup plus rapides mais légèrement moins précis.

**mistral-embed** est le modèle d'embeddings de Mistral AI. Il transforme un texte en un vecteur de 1024 dimensions. 
Deux textes qui parlent du même sujet auront des vecteurs proches dans cet espace à 1024 dimensions, même s'ils utilisent des mots différents. C'est ça la puissance de la recherche sémantique versus une recherche par mots-clés classique.


3.1 — Vérifie ta clé Mistral

Avant de coder, assure-toi que ton .env contient ta clé Mistral :



3.2 — Script de vectorisation (src/vectorstore.py)

3.3 — Lance la vectorisation
```bash
python -m src.vectorstore
```
Ça va prendre un peu de temps (5-15 minutes) car chaque batch de 50 documents est envoyé à l'API Mistral pour être vectorisé. Tu verras la progression batch par batch.

    Ce qui se passe concrètement : Pour chaque batch de 50 textes, notre code les envoie à l'API Mistral qui retourne 50 vecteurs de 1024 nombres à virgule flottante chacun. FAISS stocke ces vecteurs dans une structure optimisée en mémoire. À la fin, quand on fait une recherche, la question est aussi transformée en vecteur de 1024 dimensions, et FAISS trouve les vecteurs les plus proches par distance euclidienne — le tout en quelques millisecondes.

    Embeddings : Modèle mistral-embed via l'API Mistral AI. Produit des vecteurs de 1024 dimensions. Chaque appel API traite un batch de 50 documents.
    
    FAISS : Index IndexFlatL2 (recherche exacte par distance euclidienne). Adapté au POC (2242 vecteurs). En production, on utiliserait IndexIVFFlat ou IndexHNSW pour des millions de vecteurs.
    
    LangChain : Le wrapper langchain_community.vectorstores.FAISS simplifie l'intégration — il gère le mapping entre les vecteurs et les métadonnées, la sérialisation sur disque, et expose une interface de recherche unifiée.
    
    Persistance : L'index est sauvegardé sur disque (data/faiss_index/). Pas besoin de re-vectoriser à chaque démarrage — c'est important car la vectorisation coûte des appels API.

**Résultats** : 
C'est excellent ! 2242 vecteurs indexés et les résultats de recherche sont déjà très pertinents:

    "concert de jazz à Paris" → ramène des concerts de jazz à Paris, parfait
    "exposition pour enfants" → des expos et activités jeunesse, cohérent
    "musée à visiter en famille" → des visites-ateliers en famille, spot on

La recherche sémantique fonctionne. Même "événement gratuit en plein air" trouve des choses pertinentes, bien que le résultat 1 soit un peu tangent (c'est un atelier sur les réseaux sociaux avec le mot "gratuit" — le modèle a capté le mot mais pas tout le contexte). 
C'est un comportement normal pour un POC, et c'est justement le rôle du LLM dans l'étape suivante : filtrer et formuler une réponse intelligente à partir des résultats bruts.

L'étape 3 est validée. On passe au cœur du système !


## Étape 4 : Pipeline RAG avec LangChain + Mistral
Concept clé — Comment le RAG orchestre tout
```bash
Question utilisateur : "Un concert de jazz à Paris ce mois-ci ?"
                ↓
         ① RETRIEVAL (FAISS)
         La question est vectorisée, FAISS trouve les 5 documents les plus proches
                ↓
         ② AUGMENTATION
         On construit un "prompt" qui contient :
         - Un rôle système (tu es un assistant culturel...)
         - Les documents récupérés (le contexte)
         - La question de l'utilisateur
                ↓
         ③ GENERATION (Mistral LLM)
         Le LLM lit le contexte + la question et génère
         une réponse naturelle, fondée sur les données réelles
                ↓
         Réponse : "Voici les concerts de jazz à Paris en avril :
                    1. Fustige 'The Very Pulse Of Existence'
                       au Sunset le 20 mai à 19h30..."
```

C'est le Retrieval-Augmented Generation. 
- Sans le "R", le LLM inventerait des événements. 
- Sans le "G", on n'aurait qu'une liste brute de résultats. 
Le RAG combine le meilleur des deux mondes.


4.1 — Le pipeline RAG (src/rag_chain.py)


4.2 — Lance le chatbot
```bash
python -m src.rag_chain
```

Une fois que tu vois ✅ Système prêt !, essaie ces questions :

    Quels concerts ont lieu à Paris ?
    Y a-t-il des expositions pour enfants ?
    Je cherche un spectacle de théâtre
    Que faire en famille ce weekend ?
    Événements gratuits à Paris ?

Résultats mitigés : 
Les causes sont identifiables et on peut améliorer. Il y a trois leviers principaux.

Levier 1 — Le chunking. Le titre tronqué "n Cariou" vient du fait qu'un événement a été découpé en 2 chunks et le 2ème chunk ne contient plus le titre complet. On va corriger ça en s'assurant que le titre est répété dans chaque chunk d'un même événement.

Levier 2 — Le nombre de documents récupérés. Avec k=5, on ne remonte que 5 chunks, dont certains peuvent être des doublons (2 chunks du même événement). On peut augmenter k et dédoublonner.

Levier 3 — Le modèle. mistral-small-latest est effectivement limité. Mais pour un POC Free Tier, c'est le bon choix. Dans le rapport technique, on recommandera mistral-large pour la production.

Appliquons les deux premiers leviers tout de suite. Modifie src/preprocessing.py — la fonction chunk_text et prepare_documents :  et Ensuite, améliore aussi src/rag_chain.py — augmente k et ajoute le dédoublonnage :

Ce qu'il faut faire maintenant

Il faut rebuilder la base vectorielle avec les nouveaux chunks améliorés :
```bash
# 1. Re-preprocessing avec les chunks améliorés
python -m src.preprocessing

# 2. Re-vectorisation (ça reprendra ~5 min)
python -m src.vectorstore

# 3. Relancer le chatbot
python -m src.rag_chain
```

Teste les mêmes questions et compare les résultats. Tu devrais voir une nette amélioration, notamment plus de titres tronqués.

    Point pédagogique : L'itération est normale dans un projet RAG. 
    Le premier test a révélé des problèmes de chunking (titres coupés) et de dédoublonnage (chunks d'un même événement qui prennent la place d'événements différents). Les corrections apportées sont : header répété en tête de chaque chunk secondaire, taille de chunk augmentée de 1000 à 1500 caractères, k augmenté de 5 à 8 avec dédoublonnage par UID dans le formateur. Ces optimisations sont typiques du cycle d'amélioration d'un système RAG.

Résultats après itérations : 
Les réponses sont vraiment bonnes maintenant — structurées, complètes, avec le bon ton. Et ton observation sur les dates "outdated" est très pertinente.

Concernant les dates, le fait qu'on voie des événements de mars 2025 ou avril 2025 (qui sont déjà passés par rapport à aujourd'hui, 2 avril 2026) vient de notre collecte. On a récupéré les événements avec firstdate_begin >= 2025-04-02, donc on a un an d'historique. Le modèle ne sait pas quelle date on est "aujourd'hui" — il présente les événements tels qu'ils sont dans la base, sans filtrer les passés vs à venir. En production, on ajouterait un filtre temporel dans le retriever pour ne remonter que les événements à venir, ou bien on injecterait la date du jour dans le prompt système pour que le LLM puisse distinguer. C'est un excellent point à mentionner dans le rapport technique comme recommandation d'amélioration.

ce qui a vraiment fait la différence dans notre v2, c'est le header répété (build_chunk_header). L'overlap conserve du contexte textuel aux frontières, mais le header garantit que chaque chunk porte toujours le titre, le lieu et la date de l'événement — même si c'est le 3ème chunk d'un long événement. C'est cette combinaison overlap + header qui a éliminé les titres tronqués comme "n Cariou".

## Etape 5 : Les livrables 
Bon, le système RAG fonctionne. On a maintenant plusieurs livrables à finaliser. Voici ce qu'il reste :

    - Jeu de données test annoté (questions/réponses) — demandé par Jérémy pour évaluer la qualité
    - Script d'évaluation — mesurer les performances du RAG
    - README.md — documentation du projet
    - Git commit — versionner proprement
    - Rapport technique (5-10 pages) — 
    - Présentation PowerPoint (10-15 slides) — idem

Attaquons le jeu de test annoté et l'évaluation. 

5.1 Crée un fichier src/evaluation.py :

5.2 Lance l'évaluation :
```bash
python -m src.evaluation
```

Ça va prendre un moment (environ 2-3 minutes avec les pauses de rate limit). Le script pose les 10 questions, récupère les réponses du RAG, puis demande au LLM de noter chaque réponse.

    Point pédagogique — Évaluation :

        Jeu de test annoté : 10 questions couvrant 5 catégories (recherche par type+lieu, par public, par lieu seul, par conditions, par temporalité). 
        
        Chaque question a une réponse attendue annotée manuellement et des éléments clés à retrouver.
        
        Double évaluation : métriques automatiques (element recall, présence d'infos structurées) + évaluation sémantique par LLM-as-judge (pertinence, exactitude, complétude sur 5).
        
        Limite identifiée : la base contient des événements passés que le système recommande comme s'ils étaient à venir. En production, il faudrait filtrer par date au moment de la recherche.

Résultats de l'évaluation : 

Les résultats sont vraiment bons pour un POC avec le Free Tier ! Faisons l'analyse ensemble :
Analyse des résultats
**Scores moyens**

Métrique 	     Score
Element Recall 	 95%
Pertinence LLM 	 4.5/5
Exactitude LLM 	 3.5/5
Complétude LLM 	 3.6/5
Score global 	 3.9/5

**Ce qui ressort**

Les points forts sont clairs. Les questions 1, 2, 3 (concerts jazz, expositions enfants, théâtre Paris) obtiennent 5/5 en pertinence et exactitude. Le système retrouve systématiquement les bons événements. 
Le format des réponses est excellent — structuré, chaleureux, avec emojis et détails utiles. Le element recall à 95% montre que FAISS retrouve bien les documents pertinents.

Les points faibles sont instructifs aussi. Les questions 7 et 8 (Boulogne-Billancourt, visites guidées) obtiennent des scores d'exactitude bas (1-2/5). Mais attention — c'est un biais de l'évaluation ! Le LLM-juge compare à nos réponses attendues qui étaient assez spécifiques. Le système a trouvé d'autres événements pertinents, simplement pas exactement ceux qu'on avait annotés. C'est une limite connue de l'évaluation par réponse de référence.

Les questions temporelles (9, 10 — "ce weekend", "ce soir") sont le point le plus faible. Le système ne connaît pas la date du jour et recommande des événements passés. C'est exactement ce que tu avais identifié.


**Recommandations pour la production (à mettre dans le rapport)**

On peut lister trois axes d'amélioration. 
- Premièrement, injecter la date du jour dans le prompt système pour que le LLM filtre les événements passés. 
- Deuxièmement, passer à mistral-large pour de meilleures capacités de raisonnement. 
- Troisièmement, rafraîchir la base vectorielle régulièrement pour n'avoir que des événements à venir.

Un score de 3.9/5 pour un POC Free Tier, c'est solide. 
C'est largement suffisant pour démontrer la faisabilité à l'équipe produit.

Maintenant, finalisons les livrables. 
Il nous reste le README, le commit Git, le rapport technique et de la présentation PowerPoint.

5.3 Le README.md






