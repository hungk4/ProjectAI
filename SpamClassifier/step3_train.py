from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import pickle


def split_data(df):
    X = df['cleaned']
    y = (df['label'] == 'spam').astype(int)  # label — spam=1, ham=0

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y  # giữ nguyên tỉ lệ spam/ham ở cả 2 tập
    )
    return X_train, X_test, y_train, y_test


def vectorize(X_train, X_test):
    tfidf = TfidfVectorizer(max_features=3000)
    # max_features=3000: chỉ giữ 3000 từ phổ biến nhất

    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    print("Kích thước train:", X_train_vec.shape)
    print("Kích thước test:", X_test_vec.shape)
    return tfidf, X_train_vec, X_test_vec


def train_models(X_train_vec, y_train):
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=1000),
    }
    for model in models.values():
        model.fit(X_train_vec, y_train)
    return models


def evaluate(models, X_test_vec, y_test):
    for name, model in models.items():
        y_pred = model.predict(X_test_vec)

        print(f"\n=== {name} ===")
        print("\nclassification_report ------")
        print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))
        #               Predicted Ham   Predicted Spam
        # Actual Ham   [  True Neg    |   False Pos  ]
        # Actual Spam  [  False Neg   |   True Pos   ]

        print("\n----- confusion_matrix ------")
        print(confusion_matrix(y_test, y_pred))


def show_top_words(lr_model, tfidf, k=10):
    feature_names = tfidf.get_feature_names_out()
    weights = lr_model.coef_[0]

    top_spam = weights.argsort()[-k:][::-1]
    top_ham = weights.argsort()[:k]

    print(f"\nTop {k} từ → SPAM:", [feature_names[i] for i in top_spam])
    print(f"Top {k} từ → HAM: ", [feature_names[i] for i in top_ham])

def save_model(model, tfidf):
    pickle.dump(model, open('model.pkl', 'wb'))
    pickle.dump(tfidf, open('tfidf.pkl', 'wb'))
    print("✅ Đã lưu model.pkl và tfidf.pkl")