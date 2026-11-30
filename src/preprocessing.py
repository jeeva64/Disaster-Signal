"""
NLP Preprocessing Pipeline for Disaster Tweet Classification.

Uses NLTK for tokenization, stopword handling, and text normalization.
Designed to preserve disaster-relevant terms and negations.
"""

import re
import html
from typing import List, Optional, Set
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (run once)
def download_nltk_data():
    """Download required NLTK datasets (idempotent)."""
    resources = {
        'tokenizers/punkt': 'punkt',
        'tokenizers/punkt_tab': 'punkt_tab',  # required by NLTK >= 3.9
        'corpora/stopwords': 'stopwords',
        'corpora/wordnet': 'wordnet',
        'corpora/omw-1.4': 'omw-1.4',
    }
    for path, name in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


# Disaster-relevant terms to preserve (never remove as stopwords)
DISASTER_TERMS = {
    'earthquake', 'quake', 'tremor', 'aftershock', 'magnitude', 'epicenter',
    'flood', 'flooding', 'inundation', 'deluge', 'flashflood',
    'disaster', 'emergency', 'crisis', 'calamity', 'catastrophe',
    'rescue', 'evacuation', 'evacuate', 'shelter', 'relief', 'aid',
    'casualty', 'casualties', 'death', 'deaths', 'dead', 'injured', 'injury',
    'missing', 'trapped', 'buried', 'collapsed', 'destroyed', 'damaged',
    'help', 'assistance', 'support', 'donation', 'donate', 'volunteer',
    'medical', 'medicine', 'hospital', 'clinic', 'doctor', 'nurse',
    'food', 'water', 'ration', 'supplies', 'blanket', 'tent',
    'infrastructure', 'road', 'bridge', 'power', 'electricity', 'building',
    'landslide', 'mudslide', 'avalanche', 'tsunami', 'cyclone', 'hurricane',
    'storm', 'rainfall', 'precipitation', 'monsoon', 'drought',
    'alert', 'warning', 'watch', 'advisory', 'bulletin', 'update',
    'ndrf', 'army', 'navy', 'airforce', 'police', 'firefighter',
    'seismic', 'zone', 'intensity', 'richter', 'mercalli'
}

# Negation words to preserve (critical for sentiment/meaning)
NEGATION_TERMS = {
    'not', 'no', 'never', 'none', 'nothing', 'nowhere', 'neither', 'nor',
    'cannot', 'cant', 'cant', 'wont', 'wouldnt', 'shouldnt', 'couldnt',
    'dont', 'doesnt', 'didnt', 'isnt', 'arent', 'wasnt', 'werent',
    'without', 'lack', 'lacking', 'absent', 'missing'
}

# Combined preservation set
PRESERVE_TERMS = DISASTER_TERMS | NEGATION_TERMS


class TextPreprocessor:
    """
    Text preprocessing pipeline for disaster tweets.
    
    Handles:
    - HTML entity decoding (& → &, etc.)
    - Lowercasing
    - Tokenization (NLTK)
    - Stopword removal (preserving disaster/negation terms)
    - Lemmatization
    - Special character handling
    """
    
    def __init__(
        self,
        lowercase: bool = True,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        preserve_terms: Optional[Set[str]] = None,
        min_token_length: int = 2,
        max_token_length: int = 50
    ):
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.preserve_terms = preserve_terms or PRESERVE_TERMS
        self.min_token_length = min_token_length
        self.max_token_length = max_token_length
        
        # Initialize NLTK components
        download_nltk_data()
        self.stop_words = set(stopwords.words('english'))
        # Remove preserved terms from stopwords
        self.stop_words = self.stop_words - self.preserve_terms
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None
        
        # Special patterns in this dataset
        self.dataset_patterns = {
            r'andamp': '&',
            r'multi\s+stop': '...',
        }
    
    def decode_html_entities(self, text: str) -> str:
        """Decode HTML entities in text."""
        # First handle dataset-specific patterns
        for pattern, replacement in self.dataset_patterns.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # Then use html.unescape for standard entities
        text = html.unescape(text)
        
        return text
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning without tokenization."""
        if not isinstance(text, str):
            return ""
        
        # Decode HTML entities
        text = self.decode_html_entities(text)
        
        # Lowercase
        if self.lowercase:
            text = text.lower()

        # Drop URLs (no signal for this classification task)
        text = re.sub(r'http\S+|www\.\S+', ' ', text)

        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text using NLTK."""
        if not isinstance(text, str):
            return []
        
        # Clean first
        text = self.clean_text(text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Filter tokens
        filtered = []
        for token in tokens:
            # Length filter
            if len(token) < self.min_token_length or len(token) > self.max_token_length:
                continue
            
            # Keep tokens containing at least one letter or digit
            if not any(c.isalnum() for c in token):
                continue
            
            filtered.append(token)
        
        return filtered
    
    def remove_stopwords_from_tokens(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from token list, preserving important terms."""
        if not self.remove_stopwords:
            return tokens
        
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens using WordNet lemmatizer."""
        if not self.lemmatize or self.lemmatizer is None:
            return tokens
        
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text: str, return_tokens: bool = False) -> str | List[str]:
        """
        Full preprocessing pipeline.
        
        Args:
            text: Input text
            return_tokens: If True, return list of tokens; else return cleaned string
        
        Returns:
            Processed text (string) or tokens (list)
        """
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove stopwords
        tokens = self.remove_stopwords_from_tokens(tokens)
        
        # Lemmatize
        tokens = self.lemmatize_tokens(tokens)
        
        if return_tokens:
            return tokens
        
        return ' '.join(tokens)
    
    def preprocess_series(self, series: pd.Series, return_tokens: bool = False) -> pd.Series:
        """Apply preprocessing to a pandas Series."""
        return series.apply(lambda x: self.preprocess(x, return_tokens=return_tokens))


def compare_preprocessing(
    texts: List[str],
    preprocessor: TextPreprocessor
) -> pd.DataFrame:
    """
    Compare raw vs preprocessed text for inspection.
    
    Returns DataFrame with raw, cleaned, and tokenized versions.
    """
    rows = []
    for text in texts:
        cleaned = preprocessor.clean_text(text)
        tokens = preprocessor.preprocess(text, return_tokens=True)
        processed = ' '.join(tokens)
        rows.append({
            'raw': text,
            'cleaned': cleaned,
            'tokens': tokens,
            'processed': processed,
            'token_count': len(tokens)
        })
    return pd.DataFrame(rows)


def analyze_vocabulary(
    texts: List[str],
    preprocessor: TextPreprocessor,
    top_n: int = 50
) -> pd.DataFrame:
    """
    Analyze vocabulary distribution after preprocessing.
    
    Returns DataFrame with token frequencies.
    """
    from collections import Counter
    
    all_tokens = []
    for text in texts:
        tokens = preprocessor.preprocess(text, return_tokens=True)
        all_tokens.extend(tokens)
    
    freq = Counter(all_tokens)
    vocab_df = pd.DataFrame(freq.most_common(top_n), columns=['token', 'frequency'])
    vocab_df['cumulative_pct'] = (vocab_df['frequency'].cumsum() / len(all_tokens) * 100).round(2)
    
    return vocab_df


# Quick test function
def demo_preprocessing():
    """Demonstrate preprocessing on sample disaster tweets."""
    sample_tweets = [
        "earlier rubyreminders rubyph take care always guyz faith",
        "chiniot flood relief camps mr khademe ala how long you continue photo sessions your relief camp cont",
        "reporting from kathmandu the clock says it all earthquake struck at am local time",
        "people retrieved rubble quake hit raipur chhattisgarh",
        "please donate clothes not expired medicine manipur camp ukhrul",
        "magnitude quake epicentre pokhara kathmandu felt far away delhi dhaka",
        "om namah shivaya uttarakhand earthquake victim",
    ]
    
    preprocessor = TextPreprocessor()
    
    print("=== Preprocessing Demo ===\n")
    for tweet in sample_tweets:
        processed = preprocessor.preprocess(tweet)
        tokens = preprocessor.preprocess(tweet, return_tokens=True)
        print(f"Raw:      {tweet}")
        print(f"Processed: {processed}")
        print(f"Tokens:   {tokens}")
        print()


if __name__ == "__main__":
    demo_preprocessing()