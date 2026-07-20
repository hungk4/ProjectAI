from step2_preprocess import clean_text


def predict_messages(model, tfidf, messages):
    # 1. Làm sạch văn bản giống hệt lúc train
    cleaned = [clean_text(msg) for msg in messages]

    # 2. Chuyển thành vector TF-IDF (Chỉ dùng transform, KHÔNG dùng fit_transform)
    vec = tfidf.transform(cleaned)

    # 3. Dự đoán nhãn (0 là Ham, 1 là Spam)
    preds = model.predict(vec)

    # 4. Tính xác suất (Probability)
    probs = model.predict_proba(vec)

    print("\n----- KẾT QUẢ PREDICT TIN NHẮN MỚI -----")
    for i, msg in enumerate(messages):
        label = "Spam" if preds[i] == 1 else "Ham"
        prob_ham = probs[i][0] * 100
        prob_spam = probs[i][1] * 100
        print(f"\nTin nhắn: '{msg}'")
        print(f"-> Dự đoán: [{label}]")
        print(f"-> Xác suất: Ham = {prob_ham:.2f}%, Spam = {prob_spam:.2f}%")
