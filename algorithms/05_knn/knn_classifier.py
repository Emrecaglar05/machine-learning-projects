# -*- coding: utf-8 -*-
"""
KNN (K-Nearest Neighbors) Açıklaması:
-------------------------------------
- KNN, sınıflandırma ve regresyon için kullanılan basit ve sezgisel bir algoritmadır.
- Temel mantığı: Yeni bir veri noktası, eğitim setindeki en yakın K komşusuna bakılarak sınıflandırılır.
- Mesafe ölçümü genellikle Öklid mesafesi ile yapılır.
- Çalışma adımları:
    1. K değerini belirle (örneğin K=3).
    2. Yeni veri noktasına en yakın K komşuyu bul.
    3. Bu K komşunun sınıflarını say.
    4. En çok görülen sınıfı tahmin olarak ata.
- Avantajları:
    * Kolay anlaşılır, basit.
    * Küçük veri setlerinde iyi çalışır.
- Dezavantajları:
    * Büyük veri setlerinde yavaş (her tahmin için tüm veriye bakar).
    * Gereksiz özellikler veya ölçek farkı performansı düşürebilir (bu yüzden normalizasyon gerekebilir).
- SVM, Lojistik Regresyon gibi algoritmalardan farkı:
    * KNN model eğitmez, tüm veriyi saklar (lazy learning).
    * Karar sınırları verinin dağılımına göre oluşur, parametreye bağlıdır.
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np

# Veri seti (çalışma saati, sınav notu)
X = np.array([[1, 50], [2, 60], [3, 55], [4, 65], [5, 70], [6, 75], [7, 80]])
y = np.array([0, 0, 0, 1, 1, 1, 1])  # 0 = kaldı, 1 = geçti

# Veriyi eğitim ve test olarak ayır
X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# KNN modeli tanımla (K=3) ve eğit
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_egitim, y_egitim)

# Tahmin yap
y_tahmin = model.predict(X_test)

# Değerlendirme
dogruluk = accuracy_score(y_test, y_tahmin)
conf_matrix = confusion_matrix(y_test, y_tahmin, labels=[0, 1])

# Sonuçları yazdır
print("Doğruluk:", dogruluk)
print("Confusion Matrix:\n", conf_matrix)
