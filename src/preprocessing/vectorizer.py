from sklearn.feature_extraction.text import TfidfVectorizer

class TextVectorizer:
    def __init__(self, max_features=20000, ngram_range=(1, 3), min_df=1, max_df=0.9):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df
        )
    
    def fit_transform(self, texts):
        print("Fitting and transforming text data...")
        return self.vectorizer.fit_transform(texts)
    
    def transform(self, texts):
        print("Transforming text data...")
        return self.vectorizer.transform(texts)