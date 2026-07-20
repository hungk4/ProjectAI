from step2_preprocess import load_data
from step3_train import split_data, vectorize, train_models, evaluate, show_top_words, save_model
from step4_predict import predict_messages
from step5_error_analysis import analyze_errors


def main():
    # 1. Load + làm sạch dữ liệu
    df = load_data("spam.csv")

    # 2. Chia train/test
    X_train, X_test, y_train, y_test = split_data(df)
    print("Tỉ lệ spam/ham train:\n", y_train.value_counts())
    print("Tỉ lệ spam/ham test:\n", y_test.value_counts())

    # 3. Vector hóa TF-IDF
    tfidf, X_train_vec, X_test_vec = vectorize(X_train, X_test)

    # 4. Train + đánh giá
    models = train_models(X_train_vec, y_train)
    save_model(models['Naive Bayes'], tfidf)
    
    evaluate(models, X_test_vec, y_test)

    nb_model = models['Naive Bayes']
    analyze_errors(nb_model, tfidf, df, X_test_vec, X_test, y_test)

    # # 5. Xem từ khóa quan trọng nhất của Logistic Regression
    # lr_model = models['Logistic Regression']
    # show_top_words(lr_model, tfidf)

    # # 6. Predict tin nhắn mới
    # new_messages = [
    #     "Hey bro, are we still meeting for lunch today?",  # Ham
    #     "URGENT! You have won a 1 week FREE membership in our $100,000 Prize Jackpot! Txt CLAIM to 81010",  # Spam
    #     "Please review the attached document and let me know your thoughts.",  # Ham
    # ]
    # predict_messages(lr_model, tfidf, new_messages)


if __name__ == "__main__":
    main()
