import pandas as pd
import re
import string
from stop_words import get_stop_words
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB


def map_review(x):
    if x < 3:
        return 'Negative'
    elif x == 3:
        return 'Neutral'
    return 'Positive'


def build_stopword_set():
    stopwords = get_stop_words('english')
    total_stopwords = set(stopwords)
    negative_stop_words = set(word for word in total_stopwords if "n't" in word or word == 'no')
    final_stopwords = total_stopwords - negative_stop_words
    final_stopwords.add('one')
    return final_stopwords


def text_preprocessor(review, stopwords, stemmer):
    if not isinstance(review, str):
        review = str(review)
    review = re.sub(r'<.*?>', '', review)
    review = review.translate(str.maketrans('', '', string.punctuation))
    review = review.translate(str.maketrans('', '', string.digits))
    review = review.lower().strip()
    words = [word for word in review.split() if word not in stopwords]
    return ' '.join(stemmer.stem(word) for word in words)


def train_and_eval(model, trainX, trainY, testX, testY):
    model.fit(trainX, trainY)
    y_preds_train = model.predict(trainX)
    y_preds_test = model.predict(testX)
    print(f"Model: {model.__class__.__name__} ({getattr(model, 'C', getattr(model, 'alpha', 'n/a'))})")
    print(f"  Train accuracy: {accuracy_score(trainY, y_preds_train):.4f}")
    print(f"  Test  accuracy: {accuracy_score(testY, y_preds_test):.4f}")
    return y_preds_test


if __name__ == '__main__':
    data = pd.read_csv('amazon_data.csv')
    print('Loaded dataset:', data.shape)

    if 'text' not in data.columns or 'score' not in data.columns:
        raise ValueError('Expected columns `text` and `score` in amazon_data.csv')

    data1 = data[['text', 'score']].dropna().copy()
    data1['Review'] = data1['score'].apply(map_review)
    print('Review distribution:')
    print(data1['Review'].value_counts())

    stopword_set = build_stopword_set()
    stemmer = PorterStemmer()
    data1['clean_text'] = data1['text'].astype(str).apply(lambda x: text_preprocessor(x, stopword_set, stemmer))

    X = data1['clean_text']
    y = data1['Review']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=1, stratify=y)

    print('Train/test split:', X_train.shape, X_test.shape)

    bow_vectorizer = CountVectorizer(max_features=10000)
    bow_vectorizer.fit(X_train)
    bow_X_train = bow_vectorizer.transform(X_train)
    bow_X_test = bow_vectorizer.transform(X_test)

    tfidf_vectorizer = TfidfVectorizer(max_features=10000)
    tfidf_vectorizer.fit(X_train)
    tfidf_X_train = tfidf_vectorizer.transform(X_train)
    tfidf_X_test = tfidf_vectorizer.transform(X_test)

    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)
    print('Labels:', label_encoder.classes_.tolist())

    print('\nTraining Logistic Regression on BOW:')
    train_and_eval(LogisticRegression(C=1, max_iter=500, random_state=1), bow_X_train, y_train_enc, bow_X_test, y_test_enc)

    print('\nTraining MultinomialNB on BOW:')
    train_and_eval(MultinomialNB(alpha=1.0), bow_X_train, y_train_enc, bow_X_test, y_test_enc)

    print('\nTraining Logistic Regression on TF-IDF:')
    train_and_eval(LogisticRegression(C=1, max_iter=500, random_state=1), tfidf_X_train, y_train_enc, tfidf_X_test, y_test_enc)

    print('\nConfusion matrix for TF-IDF Logistic Regression:')
    best_model = LogisticRegression(C=1, max_iter=500, random_state=1)
    best_model.fit(tfidf_X_train, y_train_enc)
    y_pred = best_model.predict(tfidf_X_test)
    cm = confusion_matrix(y_test_enc, y_pred, normalize='true')
    print(cm)
