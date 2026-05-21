import re

import contractions
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin

# Download required NLTK resources
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


class CustomTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.apply(self._clean_text)

    def _clean_text(self, text):
        if pd.isna(text):
            return ""

        text = str(text).lower()
        text = contractions.fix(text)

        # Remove URLs, mentions, and hashtags
        text = re.sub(r"http[s]?://\\S+|@\\w+|#", "", text)

        # Keep only letters, numbers, and spaces
        text = re.sub(r"[^a-z0-9\\s]", " ", text)

        # Normalize whitespace
        text = re.sub(r"\\s+", " ", text).strip()

        words = text.split()

        # Remove stopwords
        words = [word for word in words if word not in self.stop_words]

        # Lemmatize
        words = [self.lemmatizer.lemmatize(word) for word in words]

        return " ".join(words)
