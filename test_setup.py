"""Script de vérification de l'environnement de développement."""

def test_imports():
    """Teste que toutes les bibliothèques sont importables."""
    print("🔍 Test des imports...")
    
    import langchain
    print(f"  ✅ langchain {langchain.__version__}")
    
    import langchain_mistralai
    print(f"  ✅ langchain-mistralai OK")
    
    import faiss
    print(f"  ✅ faiss OK")
    
    import mistralai
    print(f"  ✅ mistralai OK")
    
    import pandas
    print(f"  ✅ pandas {pandas.__version__}")
    
    import requests
    print(f"  ✅ requests {requests.__version__}")
    
    from dotenv import load_dotenv
    print(f"  ✅ python-dotenv OK")
    
    print("\n🎉 Tous les imports sont fonctionnels !")

def test_env_variables():
    """Teste que les variables d'environnement sont configurées."""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    print("\n🔍 Test des variables d'environnement...")
    
    mistral_key = os.getenv("MISTRAL_API_KEY")
    if mistral_key and mistral_key != "ta_cle_mistral_ici":
        print(f"  ✅ MISTRAL_API_KEY configurée ({mistral_key[:8]}...)")
    else:
        print("  ⚠️  MISTRAL_API_KEY non configurée — à faire avant l'étape 3")
    
    oa_key = os.getenv("OPENAGENDA_API_KEY")
    if oa_key and oa_key != "ta_cle_openagenda_ici":
        print(f"  ✅ OPENAGENDA_API_KEY configurée ({oa_key[:8]}...)")
    else:
        print("  ⚠️  OPENAGENDA_API_KEY non configurée — à faire avant l'étape 2")

def test_faiss_basic():
    """Teste le fonctionnement basique de FAISS."""
    import numpy as np
    import faiss
    
    print("\n🔍 Test basique de FAISS...")
    
    # Crée quelques vecteurs aléatoires de dimension 128
    dimension = 128
    nb_vectors = 100
    vectors = np.random.random((nb_vectors, dimension)).astype('float32')
    
    # Crée un index FAISS
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    
    # Recherche les 5 plus proches voisins du premier vecteur
    distances, indices = index.search(vectors[:1], 5)
    
    print(f"  ✅ Index FAISS créé avec {index.ntotal} vecteurs")
    print(f"  ✅ Recherche de similarité fonctionnelle")
    print(f"     → Plus proches voisins du vecteur 0 : {indices[0]}")

if __name__ == "__main__":
    print("=" * 50)
    print("  VÉRIFICATION DE L'ENVIRONNEMENT")
    print("=" * 50)
    test_imports()
    test_env_variables()
    test_faiss_basic()
    print("\n" + "=" * 50)
    print("  ENVIRONNEMENT PRÊT ✅")
    print("=" * 50)
