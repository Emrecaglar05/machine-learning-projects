# Karar Ağaçları (Decision Trees):
# Karar ağaçları, veriyi dallara ayırarak sınıflandırma veya regresyon yapar.
# Temel mantığı, veri özelliklerini (feature) kullanarak "evet/hayır" soruları şeklinde
# bölmeler yapıp en saf (homojen) yapraklara ulaşmaktır.
# Avantajları: Yorumlaması kolaydır, kategorik ve sayısal verilerle çalışabilir, veri ölçeklendirmeye gerek duymaz.
# Dezavantajları: Ağaç çok derin olursa aşırı öğrenme (overfitting) yapabilir.
# Kullanım Alanları: Müşteri segmentasyonu, kredi risk değerlendirme, karar destek sistemleri vb.

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np

# Örnek veri (10 satır)
X = np.array([
    [1, 50], [2, 55], [3, 60], [4, 62], [5, 65],
    [6, 70], [7, 75], [8, 78], [9, 82], [10, 90]
])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Train-Test split (stratify ile sınıflar dengelenir)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = DecisionTreeClassifier()
egitim = model.fit(X_train, y_train)

tahmin = model.predict(X_test)

dogruluk_oranı = accuracy_score(y_test, tahmin)
conf_matrix = confusion_matrix(y_test, tahmin)
print("Doğruluk Oranı :", dogruluk_oranı)
print("Confusion Matrix :", conf_matrix)
