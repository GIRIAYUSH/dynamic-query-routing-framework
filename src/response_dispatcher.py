import json
import re
from fuzzywuzzy import process
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

class ResponseDispatcher:
    def __init__(self, dataset_path, model_path, hf_token):
        self.dataset_path = dataset_path
        self.model = SentenceTransformer(model_path)
        self.hf_client = InferenceClient(model="xAI/grok-3b", token=hf_token)
        self.load_dataset()
        self.company_mapping = {
            'tesla': 'TSLA', 'tsla': 'TSLA', 'amazon': 'AMZN', 'amzn': 'AMZN',
            'meta': 'META', 'netflix': 'NFLX', 'nvidia': 'NVDA', 'alibaba': 'BABA',
            'intel': 'INTC', 'amd': 'AMD', 'paypal': 'PYPL', 'salesforce': 'CRM',
            'cisco': 'CSCO', 'oracle': 'ORCL', 'ibm': 'IBM', 'apple': 'AAPL',
            'google': 'GOOGL', 'alphabet': 'GOOGL', 'microsoft': 'MSFT'
        }
        self.company_names = list(self.company_mapping.keys())

    def load_dataset(self):
        """Load dataset from unified_final.json with error handling."""
        try:
            with open(self.dataset_path, 'r') as f:
                self.dataset = json.load(f)
            logger.debug("Dataset loaded successfully from %s", self.dataset_path)
        except Exception as e:
            logger.error("Failed to load dataset: %s", e)
            self.dataset = {'qa_splits': {}, 'market_data': {}, 'user_data': {}}

    def extract_stock_symbol(self, query: str) -> str:
        """Extract stock symbol from query with enhanced matching."""
        query_lower = query.lower()
        # Direct match for company names, possessive forms, or stock references
        for company, symbol in self.company_mapping.items():
            if re.search(rf"\b{company}\b", query_lower) or \
               re.search(rf"\b{company}'s\b", query_lower) or \
               re.search(rf"\b{company}\s*(stock|stocks|share|shares)\b", query_lower):
                return symbol
        # Explicit stock symbols
        for symbol in self.company_mapping.values():
            if re.search(rf"\b{symbol.lower()}\b", query_lower):
                return symbol
        # Fuzzy matching fallback
        best_match, score = process.extractOne(query_lower, self.company_names)
        if score > 80:
            return self.company_mapping[best_match]
        return None

    def extract_user_id(self, query: str) -> str:
        """Extract user ID from query with comprehensive patterns."""
        patterns = [
            r'user\s*(\d+)',              # e.g., "user 1"
            r'user\s*id\s*(\d+)',         # e.g., "user id 1"
            r'account\s*for\s*(\d+)',     # e.g., "account for 1"
            r'(\d+)\s*account',           # e.g., "1 account"
            r'user\s*number\s*(\d+)',     # e.g., "user number 1"
            r'(\d+)\s*profile',           # e.g., "1 profile"
            r'user\s*(\d+)\s*info'        # e.g., "user 1 info"
        ]
        query_lower = query.lower()
        for pattern in patterns:
            match = re.search(pattern, query_lower)
            if match:
                return match.group(1)
        # Fallback to any standalone number
        match = re.search(r'\b(\d+)\b', query_lower)
        return match.group(1) if match else None

    def fetch_market_data(self, stock_symbol: str, query: str) -> list:
        """Fetch all market data and news for a stock symbol from dataset."""
        contexts = []
        market_data = self.dataset.get('market_data', {}).get(stock_symbol, {})
        if market_data:
            context_text = f"Stock Information for {stock_symbol}:\n"
            for key, value in market_data.items():
                if key != 'news':  # News handled separately
                    context_text += f"- {key.replace('_', ' ').capitalize()}: {value}\n"
            contexts.append({'text': context_text, 'score': 1.0})
            news = market_data.get('news', [])
            if news and ('news' in query_lower or 'update' in query_lower):
                news_text = "Recent News:\n"
                for news_item in news[:3]:  # Limit to 3 news items
                    news_text += f"- {news_item.get('title', 'N/A')} ({news_item.get('publication_date', 'N/A')}): "
                    news_text += f"{news_item.get('summary', 'N/A')} (Source: {news_item.get('url', 'N/A')})\n"
                contexts.append({'text': news_text, 'score': 0.9})
        if not contexts:
            contexts.append({'text': f"No market data or news found for {stock_symbol} in the dataset.", 'score': 0.5})
        return contexts

    def fetch_user_data(self, user_id: str, query: str) -> list:
        """Fetch all user data for a given user ID from dataset."""
        contexts = []
        # Try user_id as string, integer, or formatted key
        user_data = self.dataset.get('user_data', {}).get(user_id, {}) or \
                    self.dataset.get('user_data', {}).get(str(int(user_id)), {}) or \
                    self.dataset.get('user_data', {}).get(f"user_{user_id}", {})
        if user_data:
            context_text = f"Account Information for User {user_id}:\n"
            for key, value in user_data.items():
                context_text += f"- {key.replace('_', ' ').capitalize()}: {value}\n"
            contexts.append({'text': context_text, 'score': 1.0})
        else:
            contexts.append({'text': f"No account information found for User {user_id} in the dataset.", 'score': 0.5})
        return contexts

    def generate_with_grok(self, query: str, contexts: list = None, matched_response: str = None) -> str:
        """Generate response using Grok with strict context adherence."""
        context_texts = [c['text'] for c in contexts] if contexts else ["No relevant context available."]
        context_str = "\n".join(context_texts)
        prompt = f"Query: {query}\nContext: {context_str}\n"
        if matched_response:
            prompt += f"Reference Response: {matched_response}\n"
        prompt += "Answer the query directly and concisely using only the provided context. Do not fabricate information or use external data. If the context is insufficient, state so clearly."

        logger.debug("Prompt sent to Grok: %s", prompt)
        try:
            response = self.hf_client.text_generation(
                prompt,
                max_new_tokens=250,
                temperature=0.7,
                top_p=0.9
            )
            logger.debug("Grok response: %s", response)
            return response.strip()
        except Exception as e:
            logger.error("Grok generation failed: %s", e)
            return "Error generating response. Please try again later."

    def dispatch_response(self, query: str, routing_result: dict, uncertainty_result: dict = None) -> str:
        """Dispatch query to appropriate module and generate response."""
        module = routing_result.get('module')
        action = routing_result.get('action', {})

        if module == 'response_generation':
            matched_response = action.get('answer')
            return self.generate_with_grok(
                query=query,
                contexts=None,
                matched_response=matched_response
            )

        if module == 'uncertainty_handler' and uncertainty_result:
            contexts = uncertainty_result.get('contexts', [])
            if not contexts:
                contexts = [{'text': f"Uncertain query: {query}", 'score': 0.5}]
            return self.generate_with_grok(
                query=query,
                contexts=contexts
            )

        if module == 'market_data_module':
            stock_symbol = self.extract_stock_symbol(query)
            if stock_symbol:
                contexts = self.fetch_market_data(stock_symbol, query)
                return self.generate_with_grok(
                    query=query,
                    contexts=contexts
                )
            return self.generate_with_grok(
                query=query,
                contexts=[{'text': f"Unable to identify company in query: {query}", 'score': 0.5}]
            )

        if module == 'user_data_module':
            user_id = self.extract_user_id(query)
            if user_id:
                contexts = self.fetch_user_data(user_id, query)
                return self.generate_with_grok(
                    query=query,
                    contexts=contexts
                )
            return self.generate_with_grok(
                query=query,
                contexts=[{'text': f"Unable to identify user in query: {query}", 'score': 0.5}]
            )

        logger.warning("Unknown module: %s", module)
        return "Sorry, I’m unable to process this query at the moment."