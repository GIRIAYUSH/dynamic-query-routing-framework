import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer, util
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE, RandomOverSampler
from collections import Counter

class RobustQueryRouter:
    def __init__(self, model_path, dataset_path):
        try:
            self.model = SentenceTransformer(model_path)
            print("RobustQueryRouter: Model loaded")
        except Exception as e:
            raise ValueError(f"Failed to load model from {model_path}: {str(e)}")

        try:
            with open(dataset_path, 'r') as f:
                self.dataset = json.load(f)
            print("RobustQueryRouter: Dataset loaded")
        except FileNotFoundError:
            raise ValueError(f"Dataset file {dataset_path} not found")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON format in {dataset_path}")

        self.query_types = {
            'market_data': [
                'news on tesla stock', 'ibm stock price', 'apple stock news',
                'nvidia shares performance', 'microsoft stock update'
            ],
            'user_data': [
                'when did user 1 perform its last transaction',
                'user 2 account details', 'user 3 transaction history',
                'user profile 4', 'user 5 last login'
            ]
        }
        self.query_embeddings = []
        self.labels = []
        self.label_encoder = LabelEncoder()

        self.company_keywords = {'tesla', 'ibm', 'apple', 'nvidia', 'microsoft', 'amazon', 'google', 'meta', 'paypal', 'cisco', 'salesforce', 'alphabet'}
        self.stock_keywords = {'stock', 'shares', 'news', 'price'}
        self.user_data_keywords = {'user', 'account', 'transaction', 'balance', 'login', 'profile', 'history'}
        self.market_keywords = {'market', 'markets', 'performance', 'index', 'economy'}

        self.qa_splits_queries = []
        self.qa_splits_embeddings = []
        self.qa_splits_responses = []

        for split in ['train', 'validation', 'test']:
            for qa in self.dataset['qa_splits'].get(split, []):
                query = qa['query'].lower()
                embedding = self.model.encode(query, convert_to_tensor=True).cpu().numpy()
                self.qa_splits_queries.append(query)
                self.qa_splits_embeddings.append(embedding)
                self.qa_splits_responses.append(qa.get('response', 'No answer found.'))

        for category in self.query_types:
            for query in self.query_types[category]:
                embedding = self.model.encode(query, convert_to_tensor=True).cpu().numpy()
                self.query_embeddings.append(embedding)
                self.labels.append(category)

        self.query_embeddings = np.array(self.query_embeddings)
        self.labels = np.array(self.labels)
        self.qa_splits_embeddings = np.array(self.qa_splits_embeddings)

        class_counts = Counter(self.labels)
        min_samples = 6
        if any(count < min_samples for count in class_counts.values()):
            print("RobustQueryRouter: Using RandomOverSampler due to small classes")
            oversampler = RandomOverSampler(random_state=42)
        else:
            oversampler = SMOTE(random_state=42, k_neighbors=3)

        self.query_embeddings, self.labels = oversampler.fit_resample(self.query_embeddings, self.labels)
        self.labels = self.label_encoder.fit_transform(self.labels)

        base_classifier = RandomForestClassifier(
            n_estimators=200,
            class_weight='balanced_subsample',
            random_state=42
        )
        self.classifier = CalibratedClassifierCV(base_classifier, cv=5, method='sigmoid')
        self.classifier.fit(self.query_embeddings, self.labels)

        self.training_embeddings = self.query_embeddings
        self.similarity_threshold = 0.4
        self.confidence_threshold = 0.5
        print("RobustQueryRouter: Initialized successfully")

    def clean_query(self, query):
        query = query.lower().strip()
        query = re.sub(r'[^a-z0-9\s]', '', query)
        query = re.sub(r'\s+', ' ', query)
        fillers = ['hey', 'bro', 'kindly', 'yo', 'may i know', 'would you', 'please']
        for filler in fillers:
            query = query.replace(filler, '').strip()
        return query

    def keyword_overlap(self, query, target):
        query_words = set(query.split())
        target_words = set(target.split())
        intersection = len(query_words.intersection(target_words))
        union = len(query_words.union(target_words))
        return intersection / max(union, 1)

    def route_query(self, query):
        cleaned_query = self.clean_query(query)
        query_words = set(cleaned_query.split())

        best_keyword_overlap = 0.0
        keyword_match_idx = None
        best_match_query = None
        for idx, qa_query in enumerate(self.qa_splits_queries):
            cleaned_qa_query = self.clean_query(qa_query)
            overlap = self.keyword_overlap(cleaned_query, cleaned_qa_query)
            if overlap > best_keyword_overlap:
                best_keyword_overlap = overlap
                keyword_match_idx = idx
                best_match_query = qa_query

        print(f"Query: {query}")
        print(f"Cleaned Query: {cleaned_query}")
        print(f"Best qa_splits match: {best_match_query}")
        print(f"Keyword Overlap: {best_keyword_overlap:.4f}")

        if best_keyword_overlap > 0.85:
            response = self.qa_splits_responses[keyword_match_idx]
            print(f"Routing to response_generation for query: {query} (overlap: {best_keyword_overlap:.4f})")
            return {
                'query': query,
                'cleaned_query': cleaned_query,
                'category': 'qa_splits',
                'module': 'response_generation',
                'confidence': best_keyword_overlap,
                'action': {
                    'type': 'generate',
                    'answer': response,
                    'model': 'mistral-7b'
                },
                'query_embedding': self.model.encode(cleaned_query, convert_to_tensor=True).cpu().numpy().tolist()
            }

        if self.market_keywords.intersection(query_words) and not self.company_keywords.intersection(query_words):
            print(f"Routing to uncertainty_handler for query: {query} (market query without company)")
            return {
                'query': query,
                'cleaned_query': cleaned_query,
                'category': 'unknown',
                'module': 'uncertainty_handler',
                'confidence': 0.4,
                'action': {
                    'type': 'retrieve_and_generate',
                    'contexts': [],
                    'model': 'mistral-7b'
                },
                'query_embedding': self.model.encode(cleaned_query, convert_to_tensor=True).cpu().numpy().tolist()
            }

        query_embedding = self.model.encode(cleaned_query, convert_to_tensor=True).cpu().numpy()
        query_embedding_2d = query_embedding.reshape(1, -1)

        cos_scores = util.cos_sim(query_embedding_2d, self.training_embeddings)[0]
        max_similarity = float(cos_scores.max())

        probs = self.classifier.predict_proba(query_embedding_2d)[0]
        predicted_label = self.classifier.predict(query_embedding_2d)[0]
        category = self.label_encoder.inverse_transform([predicted_label])[0]
        confidence = probs[predicted_label]

        print(f"Class Probabilities: {dict(zip(self.label_encoder.classes_, probs))}")

        if self.user_data_keywords.intersection(query_words):
            print(f"Routing to user_data_module for query: {query} (user-related keywords)")
            return {
                'query': query,
                'cleaned_query': cleaned_query,
                'category': 'user_data',
                'module': 'user_data_module',
                'confidence': 1.0,
                'action': {
                    'type': 'generate',
                    'answer': '',
                    'model': 'mistral-7b'
                },
                'query_embedding': query_embedding.tolist()
            }

        if self.company_keywords.intersection(query_words) and self.stock_keywords.intersection(query_words):
            print(f"Routing to market_data_module for query: {query} (company and stock keywords)")
            return {
                'query': query,
                'cleaned_query': cleaned_query,
                'category': 'market_data',
                'module': 'market_data_module',
                'confidence': 0.9,
                'action': {
                    'type': 'retrieve_and_generate',
                    'contexts': [],
                    'model': 'mistral-7b'
                },
                'query_embedding': query_embedding.tolist()
            }

        if max_similarity < self.similarity_threshold or confidence < self.confidence_threshold:
            print(f"Routing to uncertainty_handler for query: {query} (low similarity: {max_similarity:.4f}, confidence: {confidence:.4f})")
            return {
                'query': query,
                'cleaned_query': cleaned_query,
                'category': 'unknown',
                'module': 'uncertainty_handler',
                'confidence': max(max_similarity, confidence),
                'action': {
                    'type': 'retrieve_and_generate',
                    'contexts': [],
                    'model': 'mistral-7b'
                },
                'query_embedding': query_embedding.tolist()
            }

        print(f"Routing to {category}_module for query: {query} (classifier prediction)")
        return {
            'query': query,
            'cleaned_query': cleaned_query,
            'category': category,
            'module': f'{category}_module',
            'confidence': float(confidence),
            'action': {
                'type': 'generate',
                'answer': '',
                'model': 'mistral-7b'
            },
            'query_embedding': query_embedding.tolist()
        }