import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from sklearn.metrics.pairwise import cosine_similarity

class UncertaintyHandler:
    def __init__(self, dataset_path, model_path="/content/drive/MyDrive/UNCERTANITY/fine_tuned_sentence_transformer"):
        self.dataset_path = dataset_path
        self.model = SentenceTransformer(model_path)
        self.load_dataset()
        self.build_context_index()

    def load_dataset(self):
        with open(self.dataset_path, 'r') as f:
            self.dataset = json.load(f)
        self.retrieval_corpus = self.dataset.get('retrieval_corpus', [])
        self.context_mapping = {item['context_id']: item['context'] for item in self.retrieval_corpus}

    def build_context_index(self):
        self.context_embeddings = []
        valid_contexts = []
        for item in self.retrieval_corpus:
            if not item.get('context'):
                continue
            embedding = self.model.encode(item['context'], convert_to_tensor=False)
            self.context_embeddings.append(embedding)
            valid_contexts.append(item)
        self.retrieval_corpus = valid_contexts
        if not self.context_embeddings:
            raise ValueError("No valid contexts found in retrieval_corpus")
        embedding_dim = self.context_embeddings[0].shape[0]
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.index.add(np.array(self.context_embeddings).astype(np.float32))

    def compute_uncertainty(self, query_embedding):
        similarities = cosine_similarity([query_embedding], self.context_embeddings)[0]
        aleatoric_uncertainty = 1 - np.max(similarities)
        epistemic_uncertainty = np.var(similarities)
        return aleatoric_uncertainty, epistemic_uncertainty

    def retrieve_contexts(self, query_embedding, k=3):
        distances, indices = self.index.search(np.array([query_embedding]).astype(np.float32), k)
        contexts = [
            {
                'context_id': self.retrieval_corpus[idx]['context_id'],
                'text': self.retrieval_corpus[idx]['context'][:100] + "...",
                'score': float(distances[0][i])
            }
            for i, idx in enumerate(indices[0])
        ]
        return contexts

    def handle_uncertain_query(self, query, k=3):
        query_embedding = self.model.encode(query, convert_to_tensor=False)
        aleatoric_uncertainty, epistemic_uncertainty = self.compute_uncertainty(query_embedding)
        uncertainty_threshold = 0.3
        contexts = self.retrieve_contexts(query_embedding, k=k)
        if aleatoric_uncertainty > uncertainty_threshold:
            return {
                'action': {'type': 'retrieve_and_generate', 'model': 'mistral-7b'},
                'contexts': contexts,
                'aleatoric_uncertainty': float(aleatoric_uncertainty),
                'epistemic_uncertainty': float(epistemic_uncertainty)
            }
        return {
            'action': {'type': 'generate', 'model': 'mistral-7b'},
            'contexts': contexts,
            'aleatoric_uncertainty': float(aleatoric_uncertainty),
            'epistemic_uncertainty': float(epistemic_uncertainty)
        }