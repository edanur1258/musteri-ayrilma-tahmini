"""
Müşteri Ayrılma Tahmini - Makine Öğrenmesi Ara Ödevi

Bu projenin amacı, müşterilerin aboneliklerini sonlandırıp
sonlandırmayacağını (churn) temel makine öğrenmesi yöntemleri
kullanarak tahmin etmektir.

Kullanılan kütüphaneler:
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

Çalıştırma:
1. Sanal ortamı aktif edin.
2. Gerekli kütüphaneleri requirements.txt dosyasından yükleyin.
3. customer_churn.py dosyasını çalıştırın.
"""


# Veri işleme
import pandas as pd
import numpy as np

# Veri görselleştirme
import matplotlib.pyplot as plt
import seaborn as sns

# Veri ön işleme
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Veri bölme
from sklearn.model_selection import train_test_split

# Modeller
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Değerlendirme metrikleri
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------
# 1. VERİ SETİNİ OLUŞTURMA
# -----------------------------

np.random.seed(42)

musteri_sayisi = 150

data = {
    "yas": np.random.randint(18, 65, musteri_sayisi),
    "gelir": np.random.randint(15000, 80000, musteri_sayisi),
    "abonelik_suresi": np.random.randint(1, 61, musteri_sayisi),
    "destek_talebi_sayisi": np.random.randint(0, 8, musteri_sayisi),
    "sehir": np.random.choice(
        ["Izmir", "Istanbul", "Ankara", "Bursa", "Antalya"],
        musteri_sayisi
    ),
    "uyelik_tipi": np.random.choice(
        ["Standart", "Premium", "Temel"],
        musteri_sayisi
    ),
}

df = pd.DataFrame(data)

# Churn olasılığını belirleme
churn_olasiligi = (
    0.15
    + (df["abonelik_suresi"] < 12) * 0.20
    + (df["destek_talebi_sayisi"] >= 4) * 0.20
    + (df["uyelik_tipi"] == "Temel") * 0.10
)

churn_olasiligi = churn_olasiligi.clip(0, 0.85)

df["churn"] = np.random.binomial(1, churn_olasiligi)




print("Veri setinin ilk 5 satırı:")
print(df.head())

print("\nVeri setinin boyutu:")
print(df.shape)

print("\nChurn dağılımı:")
print(df["churn"].value_counts())

print("\nEksik değer kontrolü:")
print(df.isnull().sum())

# Yeni öznitelik oluşturma
df["destek_talebi_var_mi"] = (
    df["destek_talebi_sayisi"] > 0
).astype(int)

print("\nYeni oluşturulan öznitelik:")
print(df[["destek_talebi_sayisi", "destek_talebi_var_mi"]].head())
df.to_csv("customer_data.csv", index=False)

# -----------------------------
# 2. X ve y değişkenlerini oluşturma
# -----------------------------

X = df.drop("churn", axis=1)
y = df["churn"]

# Önce train ve geçici veri olarak ayırma
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)
# Geçici veriyi validation ve test olarak ikiye ayırma
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nVeri kümelerinin boyutları:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

print("\nTrain churn dağılımı:")
print(y_train.value_counts())

print("\nValidation churn dağılımı:")
print(y_val.value_counts())

print("\nTest churn dağılımı:")
print(y_test.value_counts())


# -----------------------------
# 3. VERİ ÖN İŞLEME
# -----------------------------

# Sayısal ve kategorik sütunları belirleme
sayisal_sutunlar = [
    "yas",
    "gelir",
    "abonelik_suresi",
    "destek_talebi_sayisi",
    "destek_talebi_var_mi"
]

kategorik_sutunlar = [
    "sehir",
    "uyelik_tipi"
]

# Kategorik değişkenlere One-Hot Encoding,
# sayısal değişkenlere StandardScaler uygulanması
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), sayisal_sutunlar),
        ("cat", OneHotEncoder(handle_unknown="ignore"), kategorik_sutunlar)
    ]
)

# Ön işleme işlemini yalnızca train verisi üzerinde öğrenme
X_train_processed = preprocessor.fit_transform(X_train)

# Öğrenilen dönüşümü validation ve test verilerine uygulama
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("\nÖn işleme sonrası veri boyutları:")
print("Train:", X_train_processed.shape)
print("Validation:", X_val_processed.shape)
print("Test:", X_test_processed.shape)

# -----------------------------
# 4. LOGISTIC REGRESSION MODELİ
# -----------------------------

logistic_model = LogisticRegression(random_state=42)

logistic_model.fit(X_train_processed, y_train)

y_val_logistic = logistic_model.predict(X_val_processed)

logistic_accuracy = accuracy_score(y_val, y_val_logistic)
logistic_precision = precision_score(y_val, y_val_logistic)
logistic_recall = recall_score(y_val, y_val_logistic)
logistic_f1 = f1_score(y_val, y_val_logistic)

print("\nLogistic Regression - Validation Sonuçları:")
print("Accuracy:", logistic_accuracy)
print("Precision:", logistic_precision)
print("Recall:", logistic_recall)
print("F1-score:", logistic_f1)

# -----------------------------
# 5. KNN MODELİ
# -----------------------------

knn_model = KNeighborsClassifier(n_neighbors=5)

knn_model.fit(X_train_processed, y_train)

y_val_knn = knn_model.predict(X_val_processed)

knn_accuracy = accuracy_score(y_val, y_val_knn)
knn_precision = precision_score(y_val, y_val_knn)
knn_recall = recall_score(y_val, y_val_knn)
knn_f1 = f1_score(y_val, y_val_knn)

print("\nKNN - Validation Sonuçları:")
print("Accuracy:", knn_accuracy)
print("Precision:", knn_precision)
print("Recall:", knn_recall)
print("F1-score:", knn_f1)

# -----------------------------
# 6. SEÇİLEN MODELİN TEST DEĞERLENDİRMESİ
# -----------------------------

y_test_pred = logistic_model.predict(X_test_processed)

test_accuracy = accuracy_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)

print("\nLogistic Regression - Test Sonuçları:")
print("Accuracy:", test_accuracy)
print("Precision:", test_precision)
print("Recall:", test_recall)
print("F1-score:", test_f1)

# Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Kalır (0)", "Ayrılır (1)"],
    yticklabels=["Kalır (0)", "Ayrılır (1)"]
)

plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.show()

# -----------------------------
# 7. KISA SONUÇ YORUMU
# -----------------------------

print("\nKısa Sonuç Yorumu:")
print(
    "Validation sonuçlarına göre Logistic Regression modeli seçilmiştir. "
    "KNN modeli validation setinde daha yüksek accuracy elde etmesine rağmen, "
    "Logistic Regression daha yüksek recall ve F1-score değerlerine sahiptir. "
    "Müşteri ayrılma tahmininde ayrılacak müşterileri yakalamak önemli olduğu için "
    "Logistic Regression tercih edilmiştir."
)

print(
    f"Test sonucunda Logistic Regression modeli "
    f"{test_accuracy:.2f} accuracy, "
    f"{test_precision:.2f} precision, "
    f"{test_recall:.2f} recall ve "
    f"{test_f1:.2f} F1-score elde etmiştir."
)