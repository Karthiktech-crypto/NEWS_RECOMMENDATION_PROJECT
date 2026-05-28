import re
import string
import nltk
from nltk.stem import PorterStemmer

# Safe automated check and silent download for mandatory NLTK linguistic corpora
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Bulletproof internal fallback dictionary for English stopwords to prevent crash if offline
try:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words('english'))
except Exception:
    STOPWORDS = set([
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
        "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
        "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
        "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
        "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
        "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
        "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
        "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
        "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
        "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
        "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", 
        "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
    ])

class NLPPreprocessor:
    """
    A robust text preprocessing pipeline designed for text mining and vectorization.
    Transforms messy, raw web/news string inputs into highly structured tokens.
    """
    def __init__(self):
        self.stemmer = PorterStemmer()

    def clean_text(self, text: str) -> str:
        """
        Executes sequential NLP data cleaning:
        Lowercasing -> URL & HTML Stripping -> Punctuation Removal -> Stopword Filtering -> Stemming
        """
        if not text or not isinstance(text, str):
            return ""
        
        # 1. Convert all characters to lowercase to achieve uniform data spacing
        text = text.lower()
        
        # 2. Regular Expression (Regex) patterns to safely strip web URLs, links, and HTML tags
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'<.*?>+', '', text)
        
        # 3. Strip structural punctuation formatting characters using translation mappings
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # 4. Remove numeric digits to isolate pure language elements
        text = re.sub(r'\d+', '', text)
        
        # 5. Tokenize text block into words, filter out non-essential vocabulary, and apply Stemming
        tokens = text.split()
        cleaned_tokens = [
            self.stemmer.stem(word) 
            for word in tokens 
            if word not in STOPWORDS and len(word) > 2
        ]
        
        # 6. Reconstruct individual parsed semantic components back into normalized space strings
        return " ".join(cleaned_tokens)