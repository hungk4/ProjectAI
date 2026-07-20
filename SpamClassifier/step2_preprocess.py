import re
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words('english'))
# {'the', 'a', 'is', 'in', 'it', ...}

stemmer = PorterStemmer()


def clean_text(text):
    # lowercase
    text = text.lower()

    # Xóa ký tự đặc biệt bằng regex
    text = re.sub(r'[^a-z\s]', '', text)

    # Tách thành tokens, xóa stopwords
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]

    # Stemming đưa về dạng gốc
    tokens = [stemmer.stem(w) for w in tokens]

    return ' '.join(tokens)


def load_data(path="spam.csv"):
    df = pd.read_csv(path, encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'text']

    df['cleaned'] = df['text'].apply(clean_text)
    return df
