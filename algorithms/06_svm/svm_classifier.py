# -*- coding: utf-8 -*-
"""
Support Vector Machine (SVM) Açıklaması:
----------------------------------------
SVM, verileri sınıflara ayırmak için en iyi ayırıcı çizgiyi (veya düzlemi) bulmayı amaçlayan
bir makine öğrenmesi algoritmasıdır.

- "En iyi" ayırıcı çizgi, iki sınıf arasındaki mesafeyi (margin) maksimum yapan çizgidir.
- Karar sınırına en yakın olan noktalar "support vectors" olarak adlandırılır.
- SVM, kernel trick (Polynomial, RBF vb.) sayesinde doğrusal olmayan verileri de ayırabilir.
- Küçük ama karmaşık veri setlerinde çok iyi çalışır, aykırı değerlere karşı görece dayanıklıdır.
- Diğer algoritmalara göre farkı:
    * Lojistik regresyon olasılık tahmini yaparken, SVM margin optimizasyonu yapar.
    * KNN komşuluk mantığıyla çalışır, SVM ise global optimum ayırıcı sınır arar.

Bu örnekte:
------------
- X: [saat çalışıldı, sınav notu]
- y: 0 = kaldı, 1 = geçti
- Linear kernel ile doğrusal bir karar sınırı çizeceğiz.
"""

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

# Örnek veri (10 satır)
X = np.array([
    [1, 50], [2, 55], [3, 60], [4, 62], [5, 65],
    [6, 70], [7, 75], [8, 78], [9, 82], [10, 90]
])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Train-Test split (stratify ile sınıflar dengelenir)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model oluşturma ve eğitme
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# Tahmin yapma
y_pred = model.predict(X_test)

# Başarı değerlendirme
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("Accuracy:", accuracy)
print("Confusion Matrix:\n", conf_matrix)

# --- Görselleştirme ---
# Sadece 2 boyutlu olduğu için karar sınırını çizebiliriz
plt.figure(figsize=(8,6))

# Veri noktalarını çiz
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', edgecolors='k', s=100)

# Karar sınırı için meshgrid oluştur
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 5, X[:, 1].max() + 5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                     np.linspace(y_min, y_max, 500))

# Her grid noktası için sınıf tahmini
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Karar sınırını çiz
plt.contourf(xx, yy, Z, alpha=0.2, cmap='bwr')
plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)

plt.xlabel("Çalışma Saati")
plt.ylabel("Sınav Notu")
plt.title("SVM Karar Sınırı (Linear Kernel)")
plt.show()
