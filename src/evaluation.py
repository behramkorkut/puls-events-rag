"""
Évaluation du système RAG Puls-Events.

Ce module :
1. Définit un jeu de données test annoté (questions + réponses attendues)
2. Interroge le système RAG avec chaque question
3. Compare les réponses générées aux réponses attendues
4. Calcule des métriques de qualité

Jérémy demande : "un jeu de données test annoté de questions/réponses
pour mesurer la qualité des réponses par rapport aux réponses annotées."
"""

import json
import os
import time
from datetime import datetime

from src.config import DATA_DIR, MISTRAL_API_KEY, MISTRAL_CHAT_MODEL
from src.rag_chain import build_rag_chain, ask
from langchain_mistralai import ChatMistralAI


# === JEU DE DONNÉES TEST ANNOTÉ ===
# Chaque entrée contient :
# - question : ce que l'utilisateur demande
# - expected_answer : la réponse de référence (annotée manuellement)
# - expected_elements : éléments clés qui DOIVENT apparaître dans la réponse
# - category : catégorie de la question (pour analyser les performances par type)

TEST_DATASET = [
    {
        "id": 1,
        "question": "Quels concerts de jazz ont lieu à Paris ?",
        "expected_answer": "Il y a des concerts de jazz au JASS CLUB, 141 Rue de Tolbiac à Paris, comme le Fabien Mary Organ Trio ou Ode To Brazil, avec des tarifs entre 15€ et 19€.",
        "expected_elements": ["jazz", "Paris", "concert"],
        "category": "recherche_type_lieu",
    },
    {
        "id": 2,
        "question": "Y a-t-il des expositions pour enfants en Île-de-France ?",
        "expected_answer": "Oui, il y a par exemple l'exposition 'Mes parents, les écrans et moi' à la Médiathèque Le Nautilus de Villepreux, du 31 mars au 29 avril.",
        "expected_elements": ["exposition", "enfants"],
        "category": "recherche_public",
    },
    {
        "id": 3,
        "question": "Je cherche un spectacle de théâtre à Paris",
        "expected_answer": "Il y a par exemple 'Bovary Madame' au Théâtre de la Ville (Théâtre Sarah Bernhardt) du 20 mars au 16 avril, ou 'Alexeï et Yulia' au Théâtre du Gymnase.",
        "expected_elements": ["théâtre", "Paris", "spectacle"],
        "category": "recherche_type_lieu",
    },
    {
        "id": 4,
        "question": "Quels événements sont prévus à Versailles ?",
        "expected_answer": "Des événements culturels sont programmés à Versailles, incluant des visites, expositions et spectacles dans les lieux culturels de la ville.",
        "expected_elements": ["Versailles"],
        "category": "recherche_lieu",
    },
    {
        "id": 5,
        "question": "Y a-t-il des activités gratuites pour les familles ?",
        "expected_answer": "Oui, plusieurs événements gratuits sont disponibles pour les familles, comme des ateliers créatifs et des expositions à entrée libre.",
        "expected_elements": ["gratuit", "famille"],
        "category": "recherche_conditions",
    },
    {
        "id": 6,
        "question": "Quels ateliers créatifs sont disponibles pour les enfants ?",
        "expected_answer": "Il y a des ateliers créatifs pour enfants, comme les ateliers de la Micro-Folie d'Issy-les-Moulineaux ou des ateliers artistiques dans divers lieux culturels.",
        "expected_elements": ["atelier", "enfants"],
        "category": "recherche_type_public",
    },
    {
        "id": 7,
        "question": "Recommande-moi une sortie culturelle à Boulogne-Billancourt",
        "expected_answer": "À Boulogne-Billancourt, vous pouvez découvrir une visite-atelier en famille sur le mobilier Art déco.",
        "expected_elements": ["Boulogne-Billancourt"],
        "category": "recherche_lieu",
    },
    {
        "id": 8,
        "question": "Est-ce qu'il y a des visites guidées de musées ?",
        "expected_answer": "Oui, il y a des visites guidées disponibles, comme la visite de la Maison d'Elsa Triolet et d'Aragon à Saint-Arnoult-en-Yvelines.",
        "expected_elements": ["visite", "musée"],
        "category": "recherche_type",
    },
    {
        "id": 9,
        "question": "Quels événements ont lieu ce weekend en Île-de-France ?",
        "expected_answer": "Plusieurs événements sont programmés ce weekend en Île-de-France, incluant des concerts, spectacles et expositions dans différentes villes de la région.",
        "expected_elements": ["weekend", "Île-de-France"],
        "category": "recherche_temporelle",
    },
    {
        "id": 10,
        "question": "Je cherche un événement musical pour ce soir",
        "expected_answer": "Des concerts et événements musicaux sont disponibles dans divers lieux d'Île-de-France, notamment au JASS CLUB à Paris.",
        "expected_elements": ["musique", "concert"],
        "category": "recherche_temporelle",
    },
]


def evaluate_response(generated: str, expected: dict) -> dict:
    """
    Évalue une réponse générée par rapport à la référence.
    
    Métriques calculées :
    - element_recall : proportion d'éléments attendus trouvés dans la réponse
    - response_length : longueur de la réponse (indicateur de complétude)
    - has_event_info : la réponse contient-elle des infos structurées (lieu, date)
    """
    generated_lower = generated.lower()
    
    # 1. Element Recall : combien d'éléments attendus sont présents ?
    elements = expected["expected_elements"]
    found = sum(1 for elem in elements if elem.lower() in generated_lower)
    element_recall = found / len(elements) if elements else 0
    
    # 2. La réponse contient-elle des informations structurées ?
    has_lieu = any(marker in generated_lower for marker in ["lieu", "📍", "où"])
    has_date = any(marker in generated_lower for marker in ["date", "📅", "quand"])
    has_event_info = has_lieu or has_date
    
    # 3. La réponse n'est pas un refus ?
    is_refusal = any(phrase in generated_lower for phrase in [
        "je n'ai pas trouvé",
        "aucun événement",
        "pas d'événement",
        "je ne dispose pas",
        "pas d'information",
    ])
    
    return {
        "element_recall": element_recall,
        "response_length": len(generated),
        "has_event_info": has_event_info,
        "is_refusal": is_refusal,
    }


def evaluate_with_llm(question: str, generated: str, expected: str, llm) -> dict:
    """
    Utilise le LLM comme juge pour évaluer la qualité sémantique.
    
    Le LLM compare la réponse générée à la réponse attendue et attribue
    un score de 1 à 5 sur plusieurs critères.
    """
    eval_prompt = f"""Tu es un évaluateur de système de question-réponse.

Compare la réponse générée à la réponse attendue pour la question donnée.
Attribue un score de 1 à 5 pour chaque critère :

- **Pertinence** (1-5) : La réponse répond-elle à la question ?
- **Exactitude** (1-5) : Les informations sont-elles correctes par rapport à la référence ?
- **Complétude** (1-5) : La réponse couvre-t-elle les points importants ?

Question : {question}
Réponse attendue : {expected}
Réponse générée : {generated}

Réponds UNIQUEMENT avec un JSON de ce format exact, sans autre texte :
{{"pertinence": X, "exactitude": X, "completude": X, "commentaire": "..."}}"""

    try:
        result = llm.invoke(eval_prompt)
        # Extraire le JSON de la réponse
        content = result.content.strip()
        # Chercher le JSON dans la réponse
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            scores = json.loads(content[start:end])
            return scores
    except Exception as e:
        print(f"      ⚠️  Erreur évaluation LLM : {e}")
    
    return {"pertinence": 0, "exactitude": 0, "completude": 0, "commentaire": "Erreur d'évaluation"}


def run_evaluation():
    """
    Lance l'évaluation complète du système RAG.
    """
    print("=" * 60)
    print("  📊 ÉVALUATION DU SYSTÈME RAG")
    print("=" * 60 + "\n")
    
    # Initialiser le RAG
    print("🔧 Initialisation du système RAG...")
    chain = build_rag_chain()
    print("✅ RAG prêt\n")
    
    # Initialiser le LLM juge
    llm_judge = ChatMistralAI(
        model=MISTRAL_CHAT_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=0,
    )
    
    results = []
    
    for i, test in enumerate(TEST_DATASET):
        print(f"\n{'─' * 50}")
        print(f"  Question {test['id']}/{len(TEST_DATASET)} [{test['category']}]")
        print(f"  Q: {test['question']}")
        print(f"{'─' * 50}")
        
        # Générer la réponse
        try:
            response = chain.invoke(test["question"])
            print(f"  R: {response[:150]}...")
        except Exception as e:
            print(f"  ❌ Erreur : {e}")
            response = f"ERREUR: {e}"
            time.sleep(30)
            continue
        
        time.sleep(5)  # Rate limit Free Tier
        
        # Évaluation automatique (métriques simples)
        auto_scores = evaluate_response(response, test)
        
        # Évaluation par LLM
        print("  📊 Évaluation LLM en cours...")
        llm_scores = evaluate_with_llm(
            test["question"], response, test["expected_answer"], llm_judge
        )
        
        time.sleep(5)  # Rate limit Free Tier
        
        result = {
            "id": test["id"],
            "question": test["question"],
            "category": test["category"],
            "expected_answer": test["expected_answer"],
            "generated_answer": response,
            "auto_scores": auto_scores,
            "llm_scores": llm_scores,
        }
        results.append(result)
        
        # Affichage
        print(f"  📈 Element Recall : {auto_scores['element_recall']:.0%}")
        print(f"  📈 LLM Pertinence : {llm_scores.get('pertinence', '?')}/5")
        print(f"  📈 LLM Exactitude : {llm_scores.get('exactitude', '?')}/5")
        print(f"  📈 LLM Complétude : {llm_scores.get('completude', '?')}/5")
        if llm_scores.get("commentaire"):
            print(f"  💬 {llm_scores['commentaire'][:100]}")
    
    # === RÉSUMÉ ===
    print("\n\n" + "=" * 60)
    print("  📊 RÉSUMÉ DE L'ÉVALUATION")
    print("=" * 60)
    
    if results:
        # Métriques moyennes
        avg_recall = sum(r["auto_scores"]["element_recall"] for r in results) / len(results)
        avg_pertinence = sum(r["llm_scores"].get("pertinence", 0) for r in results) / len(results)
        avg_exactitude = sum(r["llm_scores"].get("exactitude", 0) for r in results) / len(results)
        avg_completude = sum(r["llm_scores"].get("completude", 0) for r in results) / len(results)
        
        refusals = sum(1 for r in results if r["auto_scores"]["is_refusal"])
        with_info = sum(1 for r in results if r["auto_scores"]["has_event_info"])
        
        print(f"\n  📋 Questions évaluées      : {len(results)}/{len(TEST_DATASET)}")
        print(f"  🎯 Element Recall moyen    : {avg_recall:.0%}")
        print(f"  🤖 Pertinence LLM moyenne  : {avg_pertinence:.1f}/5")
        print(f"  🤖 Exactitude LLM moyenne  : {avg_exactitude:.1f}/5")
        print(f"  🤖 Complétude LLM moyenne  : {avg_completude:.1f}/5")
        print(f"  ✅ Réponses avec infos      : {with_info}/{len(results)}")
        print(f"  ❌ Refus de réponse         : {refusals}/{len(results)}")
        
        # Score global
        global_score = (avg_pertinence + avg_exactitude + avg_completude) / 3
        print(f"\n  ⭐ SCORE GLOBAL            : {global_score:.1f}/5")
    
    # Sauvegarde des résultats
    eval_path = os.path.join(DATA_DIR, "evaluation_results.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump({
            "date": datetime.now().isoformat(),
            "nb_questions": len(TEST_DATASET),
            "nb_evaluated": len(results),
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n  💾 Résultats sauvegardés → {eval_path}")


# === POINT D'ENTRÉE ===

if __name__ == "__main__":
    run_evaluation()
