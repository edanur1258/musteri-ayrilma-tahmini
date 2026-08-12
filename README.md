# Müşteri Ayrılma Tahmini

## Proje Amacı

Bu projede, müşterilerin aboneliklerini sonlandırıp sonlandırmayacağını
(churn) temel makine öğrenmesi yöntemleri kullanılarak tahmin etmek
amaçlanmıştır.

Proje kapsamında temel bir makine öğrenmesi akışı uygulanmıştır:
veri oluşturma, veri inceleme, eksik değer kontrolü, öznitelik üretme,
veri ön işleme, train-validation-test ayrımı, model eğitimi ve model
değerlendirme.

## Veri Seti

Derste kullanılabilecek hazır bir müşteri veri seti bulunmadığı için
Python kullanılarak 150 satırlık bir müşteri veri seti oluşturulmuştur.

Veri setindeki değişkenler:

- `yas`
- `gelir`
- `abonelik_suresi`
- `destek_talebi_sayisi`
- `sehir`
- `uyelik_tipi`
- `churn`

Hedef değişken:

- `0`: Müşteri ayrılmadı
- `1`: Müşteri ayrıldı

Veri setinde 103 müşteri kalırken, 47 müşteri ayrılmıştır.

## Veri Ön İşleme

Projede aşağıdaki ön işleme adımları uygulanmıştır:

- Eksik değer kontrolü
- `destek_talebi_var_mi` özniteliğinin oluşturulması
- Kategorik değişkenler için One-Hot Encoding
- Sayısal değişkenler için StandardScaler
- Train, validation ve test kümelerine ayırma
- Veri bölme işleminde `stratify` kullanılması

Veri seti:

- %70 Train
- %15 Validation
- %15 Test

olarak bölünmüştür.

## Kullanılan Modeller

Projede iki farklı sınıflandırma modeli kullanılmıştır:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)

Modeller validation seti üzerinde karşılaştırılmıştır.

## Validation Sonuçları

| Model               | Accuracy | Precision | Recall | F1-score |
| ------------------- | -------: | --------: | -----: | -------: |
| Logistic Regression |    0.591 |     0.375 |  0.429 |    0.400 |
| KNN                 |    0.636 |     0.400 |  0.286 |    0.333 |

Validation sonuçlarında KNN daha yüksek accuracy elde etmiştir.
Ancak müşteri ayrılma tahmininde ayrılacak müşterileri yakalamak önemli
olduğu için recall ve F1-score değerleri daha yüksek olan Logistic
Regression modeli seçilmiştir.

## Test Sonuçları

Seçilen Logistic Regression modeli test setinde aşağıdaki sonuçları
vermiştir:

| Metrik    | Sonuç |
| --------- | ----: |
| Accuracy  |  0.78 |
| Precision |  0.62 |
| Recall    |  0.71 |
| F1-score  |  0.67 |

Confusion matrix sonucunda model:

- 13 müşterinin kalacağını doğru tahmin etmiştir.
- 5 müşterinin ayrılacağını doğru tahmin etmiştir.
- 3 müşteriyi yanlışlıkla ayrılacak olarak tahmin etmiştir.
- 2 ayrılacak müşteriyi kaçırmıştır.

## Sonuç

Validation sonuçlarına göre Logistic Regression modeli seçilmiştir.
Test setinde model %78 accuracy ve %71 recall elde etmiştir.

Müşteri ayrılma tahmininde ayrılacak müşterileri mümkün olduğunca
yakalamak önemli olduğundan, Logistic Regression modelinin recall
değerinin KNN modeline göre daha yüksek olması model seçiminde etkili
olmuştur.

## Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
