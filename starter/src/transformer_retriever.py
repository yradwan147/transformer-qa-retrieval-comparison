"""
Transformer-based Retrieval using Sentence Embeddings
"""
import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import torch


class TransformerRetriever:
    """Semantic retrieval using transformer-based sentence embeddings."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize with a sentence transformer model.
        
        Args:
            model_name: HuggingFace model name for sentence embeddings
        """
        print(f"🤖 Loading transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.corpus_embeddings = None
        self.corpus = None
        print(f"✅ Model loaded: {model_name}")
        
    def build_index(self, corpus_texts: List[str]):
        """Build semantic index by encoding corpus texts."""
        print("🧠 Building semantic index...")
        self.corpus = corpus_texts
        
        self.corpus_embeddings = self.model.encode(
            corpus_texts,
            batch_size=64,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        
        print(f"✅ Semantic index built for {len(corpus_texts):,} documents")
        if len(corpus_texts) > 0 and self.corpus_embeddings is not None:
            print(f"   Embedding dimension: {self.corpus_embeddings.shape[1]}")
        
    def retrieve(self, query_texts: List[str], k: int = 20) -> Dict[int, List[int]]:
        """Retrieve top-k documents using semantic similarity."""
        if self.corpus_embeddings is None:
            raise ValueError("Index not built. Call build_index() first.")
            
        print(f"🔍 Running semantic retrieval for {len(query_texts)} queries...")
        
        query_embeddings = self.model.encode(
            query_texts,
            batch_size=64,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        # Cosine similarity = dot product, since both are L2-normalised.
        sims = query_embeddings @ self.corpus_embeddings.T
        results = {}
        for i in range(len(query_texts)):
            top_idx = np.argpartition(-sims[i], range(min(k, sims.shape[1])))[:k]
            top_idx = top_idx[np.argsort(-sims[i, top_idx])]
            results[i] = top_idx.tolist()
        
        print(f"✅ Retrieved top-{k} documents using semantic similarity")
        return results
