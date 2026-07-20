import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load dữ liệu ──────────────────────────────────────────
df = pd.read_csv('spam.csv', encoding='latin-1')

# File có 5 cột, chỉ cần 2 cột đầu
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

print("Shape:", df.shape)
print("\n5 dòng đầu:")
print(df.head())

# ── 2. Kiểm tra missing values ───────────────────────────────
print("\nMissing values:")
print(df.isnull().sum())
# → Không có missing values, tốt!

# ── 3. Phân phối nhãn ────────────────────────────────────────
print("\nPhân phối nhãn:")
print(df['label'].value_counts())
print(df['label'].value_counts(normalize=True).map('{:.1%}'.format))
# → ham: ~87%, spam: ~13% — DỮ LIỆU MẤT CÂN BẰNG

# Visualize
plt.figure(figsize=(6, 4))
df['label'].value_counts().plot(kind='bar', color=['steelblue', 'tomato'])
plt.title('Phân phối Ham vs Spam')
plt.xticks(rotation=0)
plt.ylabel('Số lượng')
plt.tight_layout()
plt.savefig('label_distribution.png')
plt.show()

# ── 4. Phân tích độ dài tin nhắn ─────────────────────────────
df['length'] = df['text'].apply(len)
df['word_count'] = df['text'].apply(lambda x: len(x.split()))

print("\nThống kê độ dài theo nhãn:")
print(df.groupby('label')[['length', 'word_count']].mean().round(1))
# → Spam thường DÀI HƠN đáng kể

# Visualize phân phối độ dài
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
df[df['label']=='ham']['length'].hist(bins=50, color='steelblue', alpha=0.7, label='Ham')
df[df['label']=='spam']['length'].hist(bins=50, color='tomato', alpha=0.7, label='Spam')
plt.xlabel('Độ dài tin nhắn')
plt.ylabel('Tần suất')
plt.title('Phân phối độ dài')
plt.legend()

plt.subplot(1, 2, 2)
sns.boxplot(data=df, x='label', y='length', palette={'ham':'steelblue','spam':'tomato'})
plt.title('Boxplot độ dài')

plt.tight_layout()
plt.savefig('length_distribution.png')
plt.show()

# ── 5. Xem ví dụ thực tế ─────────────────────────────────────
print("\n=== VÍ DỤ TIN NHẮN HAM ===")
for text in df[df['label']=='ham']['text'].sample(3, random_state=42):
    print(f"  → {text}\n")

print("=== VÍ DỤ TIN NHẮN SPAM ===")
for text in df[df['label']=='spam']['text'].sample(3, random_state=42):
    print(f"  → {text}\n")