import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocess import NLPPreprocessor

class ContentBasedRecommender:
    """
    Core Machine Learning Recommendation Engine.
    Combines text content Cosine Similarity with an interactive 
    political polarization filter to balance reader feeds.
    """
    def __init__(self, articles_df: pd.DataFrame):
        self.df = articles_df.copy()
        self.nlp = NLPPreprocessor()
        # Initialize a dedicated feature vector space for article content
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self._prepare_vectors()

    def _prepare_vectors(self):
        """Preprocesses textual fields and computes the primary TF-IDF matrix."""
        # Combine string fields to maximize vocabulary vector properties
        self.df['cleaned_content'] = (
            self.df['title'].astype(str) + " " + 
            self.df['text'].astype(str) + " " + 
            self.df['category'].astype(str)
        ).apply(self.nlp.clean_text)
        
        # Build the vector space matrix
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['cleaned_content'])
        # Compute multi-dimensional Cosine Similarity distances
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    def get_similar_recommendations(self, article_id: int, top_n: int = 5) -> pd.DataFrame:
        """
        Standard content-based filtering mechanism.
        Finds nearest vector neighbors using raw cosine similarity values.
        """
        if article_id not in self.df['id'].values:
            return pd.DataFrame()
            
        idx = self.df[self.df['id'] == article_id].index[0]
        sim_scores = sorted(list(enumerate(self.cosine_sim[idx])), key=lambda x: x[1], reverse=True)
        # Filter out the query article itself to prevent redundant self-matching
        sim_scores = [s for s in sim_scores if s[0] != idx][:top_n]
        
        recs = self.df.iloc[[s[0] for s in sim_scores]].copy()
        recs['similarity_score'] = [s[1] for s in sim_scores]
        return recs

    def get_diversified_recommendations(self, user_bias: float, bubble_buster_factor: float, top_n: int = 5) -> pd.DataFrame:
        """
        Advanced Multi-Perspective Curation Engine.
        Balances content preference matching with viewpoint diversification.
        Formula: Score = (1 - d) * Alignment + d * Viewpoint_Distance
        """
        scores = []
        for idx, row in self.df.iterrows():
            # Alignment maps how close the article bias is to the user profile
            bias_distance = abs(row['bias_score'] - user_bias)
            alignment = 1.0 - (bias_distance / 2.0) # Normalized spectrum metric [0, 1]
            
            # Viewpoint distance rewards articles with opposing political leanings
            is_opposing = np.sign(row['bias_score']) != np.sign(user_bias) if user_bias != 0 else True
            opposing_score = bias_distance if is_opposing else 0.0
            
            # Apply dynamic mathematical interpolation based on the user's slider setting
            final_metric = ((1.0 - bubble_buster_factor) * alignment) + (bubble_buster_factor * opposing_score)
            scores.append((idx, final_metric))
        
        # Rank descending and capture top recommendations
        scores = sorted(scores, key=lambda x: x[1], reverse=True)[:top_n]
        recs = self.df.iloc[[item[0] for item in scores]].copy()
        recs['final_rank_metric'] = [item[1] for item in scores]
        
        # FIXED: Corrected return parameter to recs (resolved 'recss' NameError)
        return recs