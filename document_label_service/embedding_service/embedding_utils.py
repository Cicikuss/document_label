import chromadb
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity,euclidean_distances

import numpy as np
import nltk
from nltk.corpus import stopwords
import stanza


client = chromadb.HttpClient(host="localhost", port=8000)
collection = client.get_or_create_collection("documents")
stanza.download("tr")
nlp = stanza.Pipeline(lang="tr", processors="tokenize,pos,lemma,ner,depparse", use_gpu=True)

embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
nltk.download('stopwords')
stopWords = set(stopwords.words('turkish'))

def create_embedding(text: str):
    return embedding_model.encode(text).tolist()

def is_duplicate(content: str, threshold=0.95):
    """Check if content embedding is similar to existing docs."""
    embedding = create_embedding(content)
    if collection.count() == 0:
        return False

    results = collection.query(query_embeddings=[embedding], n_results=1)

    if results["distances"] and len(results["distances"][0]) > 0:
        # Chroma distances are L2, convert to cosine similarity manually if needed
        # For simplicity, treat 1 - distance as similarity approximation
        distance = results["distances"][0][0]
        similarity = 1 - distance if distance <= 1 else 0
        return similarity >= threshold
    return False

def save_document_embedding(document_id: int,title: str, content: str, summary: str, labels: list[str]):
    embedding = create_embedding(content)

    metadata = {
        "document_id": document_id,
        "title": title,
        "summary": summary,
        "labels": ", ".join(labels) if labels else ""
    }

    collection.add(
        ids=[str(document_id)],
        embeddings=[embedding],
        documents=[content],
        metadatas=[metadata]
    )
    print(f"Saved embedding for document {document_id}")

def normalize_text(text:str)->str:
    text = text.strip().lower()
    text = " ".join([word for word in text.split() if word not in stopWords])
    doc = nlp(text)
    lemmatized = []
    for sent in doc.sentences:
        for word in sent.words:
            if word.upos != "PUNCT":
                lemma = word.lemma 
                if lemma and lemma not in stopWords:
                    lemmatized.append(lemma)
    return " ".join(lemmatized)

def debug_normalize(text):
    print(f"Original: '{text}'")
    
    # Adım adım izle
    text_lower = text.strip().lower()
    print(f"After lower: '{text_lower}'")
    
    after_stopwords = " ".join([word for word in text_lower.split() if word not in stopWords])
    print(f"After stopwords: '{after_stopwords}'")
    
    doc = nlp(after_stopwords)
    lemmatized = []
    for sent in doc.sentences:
        for word in sent.words:
            print(f"Word: '{word.text}' -> Lemma: '{word.lemma}' -> UPOS: '{word.upos}'")
            if word.upos != "PUNCT":
                lemma = word.lemma 
                if lemma and lemma not in stopWords:
                    lemmatized.append(lemma)
                else:
                    print(f"  FILTERED: '{lemma}' (in stopwords: {lemma in stopWords})")
    
    final = " ".join(lemmatized)
    print(f"Final: '{final}'")
    return final


def debug_embedding_single(text: str, show_vector=False):
    """Tek bir text için embedding debug"""
    print(f"🔍 DEBUG: '{text}'")
    print("-" * 50)
    
    # 1. Normalization kontrolü
    original = text
    normalized = normalize_text(text)
    print(f"Original text: '{original}'")
    print(f"Normalized text: '{normalized}'")
    print(f"Text length change: {len(original)} -> {len(normalized)}")
    
    # 2. Embedding oluştur
    embedding = create_embedding(normalized)
    
    # 3. Embedding bilgileri
    print(f"\nEmbedding info:")
    print(f"  Shape: {embedding.shape}")
    print(f"  Type: {type(embedding)}")
    print(f"  Min value: {np.min(embedding):.4f}")
    print(f"  Max value: {np.max(embedding):.4f}")
    print(f"  Mean: {np.mean(embedding):.4f}")
    print(f"  Std: {np.std(embedding):.4f}")
    print(f"  Norm (L2): {np.linalg.norm(embedding):.4f}")
    
    # 4. Embedding vektörünü göster (isteğe bağlı)
    if show_vector:
        print(f"\nFirst 10 values: {embedding[:10]}")
        print(f"Last 10 values: {embedding[-10:]}")
    
    return embedding

def debug_embedding_comparison(texts: list, query_text: str = None):
    """Birden fazla text'in embedding'lerini karşılaştır"""
    print("📊 EMBEDDING COMPARISON DEBUG")
    print("=" * 60)
    
    embeddings = []
    normalized_texts = []
    
    # Her text için embedding oluştur
    for i, text in enumerate(texts):
        print(f"\n🔸 Text {i+1}: '{text[:50]}...' " if len(text) > 50 else f"\n🔸 Text {i+1}: '{text}'")
        
        normalized = normalize_text(text)
        normalized_texts.append(normalized)
        print(f"   Normalized: '{normalized}'")
        
        embedding = create_embedding(normalized)
        embeddings.append(embedding)
        print(f"   Embedding norm: {np.linalg.norm(embedding):.4f}")
    
    # Query ile karşılaştır (varsa)
    if query_text:
        print(f"\n🎯 QUERY: '{query_text}'")
        query_normalized = normalize_text(query_text)
        query_embedding = create_embedding(query_normalized)
        print(f"   Query normalized: '{query_normalized}'")
        print(f"   Query embedding norm: {np.linalg.norm(query_embedding):.4f}")
        
        print("\n📏 SIMILARITY SCORES:")
        print("-" * 40)
        
        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            # Cosine similarity
            cos_sim = cosine_similarity([query_embedding], [embedding])[0][0]
            
            # Euclidean distance
            eucl_dist = euclidean_distances([query_embedding], [embedding])[0][0]
            eucl_sim = 1 / (1 + eucl_dist)
            
            # ChromaDB style cosine distance
            cos_distance = 1 - cos_sim
            
            print(f"Text {i+1}:")
            print(f"  Cosine similarity: {cos_sim:.4f}")
            print(f"  Cosine distance: {cos_distance:.4f}")
            print(f"  Euclidean distance: {eucl_dist:.4f}")
            print(f"  Euclidean similarity: {eucl_sim:.4f}")
            print(f"  Text preview: '{text[:60]}...'")
            print()
    
    return embeddings, normalized_texts
def debug_normalize_manual():
    print("="*60)
    print("🔍 NORMALIZATION DEBUG TESTS")
    print("="*60)

    # Test 1: Ana query
    print("\n1️⃣ TEST 1: Query 'stajyer'")
    print("-" * 40)
    result1 = debug_normalize("stajyer")

    # Test 2: SGK belgesinden parça
    print("\n2️⃣ TEST 2: 'stajyer öğrenci'")
    print("-" * 40)
    result2 = debug_normalize("stajyer öğrenci")

    # Test 3: SGK belgesinden daha uzun parça
    print("\n3️⃣ TEST 3: 'ahmet engin stajyer öğrenci'")
    print("-" * 40)
    result3 = debug_normalize("ahmet engin stajyer öğrenci")

    # Test 4: Büyük/küçük harf karışık
    print("\n4️⃣ TEST 4: 'Ahmet Engin STAJYER Öğrenci'")
    print("-" * 40)
    result4 = debug_normalize("Ahmet Engin STAJYER Öğrenci")

    # Test 5: Fatura belgesi
    print("\n5️⃣ TEST 5: 'kayali sirket grup fatura'")
    print("-" * 40)
    result5 = debug_normalize("kayali sirket grup fatura")

    print("\n" + "="*60)
    print("📊 SONUÇ ÖZETİ")
    print("="*60)
    print(f"1. 'stajyer' -> '{result1}'")
    print(f"2. 'stajyer öğrenci' -> '{result2}'")
    print(f"3. 'ahmet engin stajyer öğrenci' -> '{result3}'")
    print(f"4. 'Ahmet Engin STAJYER Öğrenci' -> '{result4}'")
    print(f"5. 'kayali sirket grup fatura' -> '{result5}'")

    # Kritik kontroller
    print("\n🚨 KRİTİK KONTROLLER:")
    if "stajyer" not in result1:
        print("❌ 'stajyer' kelimesi kayboldu!")
    else:
        print("✅ 'stajyer' kelimesi korundu")

    if "stajyer" not in result2:
        print("❌ 'stajyer öğrenci'de 'stajyer' kayboldu!")
    else:
        print("✅ 'stajyer öğrenci'de 'stajyer' korundu")

    if "stajyer" not in result3:
        print("❌ Uzun metinde 'stajyer' kayboldu!")
    else:
        print("✅ Uzun metinde 'stajyer' korundu")

    # Lemmatization kontrol
    print(f"\nLEMMA DEĞİŞİKLİKLERİ:")
    if result2 != result3.strip():
        print(f"⚠️ Lemmatization farkı var:")
        print(f"   'stajyer öğrenci' -> '{result2}'")  
        print(f"   Context'li -> '{result3}'")

    return {
        "result1": result1,
        "result2": result2,
        "result3": result3,
        "result4": result4,
        "result5": result5
    }

def debug_chromadb_vs_manual(query: str, top_k: int = 3):
    """ChromaDB sonuçları ile manuel hesaplama karşılaştırması"""
    
    # 1️⃣ Query normalize et ve embedding oluştur
    query_normalized = normalize_text(query)
    query_embedding = create_embedding(query_normalized)
    # Cosine similarity için normalize et
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    
    # 2️⃣ ChromaDB sonuçlarını al
    chromadb_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )
    
    results = []
    
    # 3️⃣ Her bir döküman için karşılaştırma yap
    for i in range(len(chromadb_results['ids'][0])):
        doc_id = chromadb_results['ids'][0][i]
        chroma_distance = chromadb_results['distances'][0][i]
        content = chromadb_results['documents'][0][i]
        
        # Document embedding manuel hesaplama
        doc_normalized = normalize_text(content)
        doc_embedding = create_embedding(doc_normalized)
        doc_embedding = doc_embedding / np.linalg.norm(doc_embedding)
        
        manual_cos_sim = cosine_similarity([query_embedding], [doc_embedding])[0][0]
        manual_cos_dist = 1 - manual_cos_sim
        manual_eucl_dist = euclidean_distances([query_embedding], [doc_embedding])[0][0]
        
        results.append({
            "doc_id": doc_id,
            "chroma_distance": chroma_distance,
            "manual_cosine_distance": manual_cos_dist,
            "manual_euclidean_distance": manual_eucl_dist,
            "difference_cosine": abs(chroma_distance - manual_cos_dist),
            "content_preview": content[:80]
        })
    
    return {
        "query": query,
        "query_normalized": query_normalized,
        "comparison_details": results
    }

def debug_model_tokenization(texts: list):
    """SentenceTransformer tokenization debug"""
    print("🔤 TOKENIZATION DEBUG")
    print("=" * 40)
    
    for text in texts:
        normalized = normalize_text(text)
        print(f"\nOriginal: '{text}'")
        print(f"Normalized: '{normalized}'")
        
        # Model'in tokenizer'ını kullan
        tokens = embedding_model.tokenizer.encode(normalized)
        decoded = embedding_model.tokenizer.decode(tokens)
        
        print(f"Tokens: {tokens}")
        print(f"Token count: {len(tokens)}")
        print(f"Decoded: '{decoded}'")
        
        # Vocabulary'de var mı kontrol et
        vocab_size = embedding_model.tokenizer.vocab_size
        oov_tokens = [t for t in tokens if t >= vocab_size]
        if oov_tokens:
            print(f"Out-of-vocabulary tokens: {oov_tokens}")
        else:
            print("All tokens in vocabulary ✓")


def semantic_search(query: str, top_k=3):
    """ChromaDB'nin kendi distance metric'ini kullanarak semantic search."""
    # 1️⃣ Normalize ve embedding oluştur
    query_normalized = normalize_text(query)
    query_embedding = create_embedding(query_normalized)

    # 2️⃣ ChromaDB sorgusu
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    documents = []

    if results["ids"] and len(results["ids"][0]) > 0:
        for i in range(len(results["ids"][0])):
            metadata = results["metadatas"][0][i]
            document_data = {
                "document_id": int(metadata["document_id"]),
                "title": metadata.get("title", "Untitled Document"),  # Default değer ekle
                "content": results["documents"][0][i],
                "summary": metadata.get("summary", ""),  # Default değer ekle
                "labels": metadata.get("labels", "").split(", ") if metadata.get("labels") else [],
                "score": results["distances"][0][i],  # Distance'ı similarity score'a çevir
            }
            documents.append(document_data)
            #dökümanları sıralama

            documents.sort(key=lambda x: x["score"], reverse=True)

    return documents





def delete_document_embedding(document_id: int):
    collection.delete(where = {"document_id": document_id})
    print(f"Deleted embedding for document {document_id}")

def delete_all_document_embeddings():
    all_data = collection.get()
    if all_data['ids']:
        collection.delete(ids=all_data['ids'])
        print(f"{len(all_data['ids'])} döküman silindi")
    print("Deleted all document embeddings")