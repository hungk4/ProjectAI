def analyze_errors(model, tfidf, df, X_test_vec, X_test, y_test):
    y_pred = model.predict(X_test_vec)
    errors = df.loc[X_test.index].copy()

    errors['actual'] = y_test.values
    errors['pred'] = y_pred
    print("-----errors------:\n", errors[:5])
    print("---------\n")

    # Spam bị bỏ sót — actual=1, predicted=0
    false_negatives = errors[(errors['actual'] == 1) & (errors['pred'] == 0)]

    # Ham bị oan — actual=0, predicted=1
    false_positives = errors[(errors['actual'] == 0) & (errors['pred'] == 1)]

    # Số lượng mỗi loại lỗi
    print("Spam bị bỏ sót (False Negatives):", len(false_negatives))
    print("Ham bị nhầm (False Positives):", len(false_positives))

    # 5 ví dụ tin nhắn spam bị bỏ sót (text gốc)
    print("\n--- 5 spam bị bỏ sót ---")
    n_fn = min(5, len(false_negatives))
    for idx, row in false_negatives.sample(n_fn, random_state=42).iterrows():
        print(row['text'])

    # 5 ví dụ tin nhắn ham bị oan (text gốc)
    print("\n--- 5 ham bị oan ---")
    n_fp = min(5, len(false_positives))
    for idx, row in false_positives.sample(n_fp, random_state=42).iterrows():
        print(row['text'])

    # Độ dài trung bình của spam bị bỏ sót so với spam bị bắt đúng
    print("\nĐộ dài trung bình của spam bị bỏ sót:", false_negatives['text'].apply(len).mean())
    
    true_positives = errors[(errors['actual'] == 1) & (errors['pred'] == 1)]
    print("Độ dài trung bình của spam bắt đúng:", true_positives['text'].apply(len).mean())
