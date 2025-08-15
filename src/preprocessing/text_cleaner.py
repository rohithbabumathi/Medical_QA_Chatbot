import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

def clean_text(text):
    """Clean and preprocess text data"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters but keep medical terms with hyphens
    text = re.sub(r'[^a-zA-Z\s\-]', ' ', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove stopwords (but keep medical stopwords that might be important)
    stop_words = set(stopwords.words('english'))
    medical_stopwords_to_keep = {'not', 'no', 'without', 'with', 'before', 'after', 'during'}
    stop_words = stop_words - medical_stopwords_to_keep
    
    words = text.split()
    words = [word for word in words if word not in stop_words and len(word) > 2]
    
    # Lemmatize words
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(word) for word in words]
    
    return ' '.join(words)