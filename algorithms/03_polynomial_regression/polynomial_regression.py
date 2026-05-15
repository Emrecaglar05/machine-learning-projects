# -*- coding: utf-8 -*-
"""
Polinom Regresyon Açıklaması:
-----------------------------
- Polinom regresyon, doğrusal olmayan (eğri şeklinde) ilişkileri modellemek için kullanılır.
- Temel mantık: X verisine x², x³ gibi ek polinom özellikler eklenir, ardından normal doğrusal regresyon uygulanır.
- Aslında model yine "linear regression" yöntemini kullanır, ama veriler polinom olarak dönüştürüldüğü için
  model eğrisel bir ilişkiyi öğrenebilir.
- Örneğin maaş-tecrübe ilişkisi genelde doğrusal değildir:
    * İlk yıllarda maaş artışı yavaş olabilir.
    * Belirli bir deneyimden sonra artış hızlanabilir.
- Avantajları:
    * Eğri ilişkileri yakalayabilir.
    * Küçük veri setlerinde kolay uygulanır.
- Dezavantajları:
    * Derece (degree) yüksek seçilirse aşırı öğrenme (overfitting) olabilir.
    * Yorumlamak zorlaşabilir.
- Doğrusal regresyona göre farkı:
    * Doğrusal regresyon sadece düz çizgi çizer.
    * Polinom regresyon eğri (parabol, kübik, vb.) oluşturabilir.
"""

# Gerekli kütüphaneleri yüklüyoruz
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# ------------------------------------------------------------------------------

# Giriş verisi: Tecrübe (yıl)
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])

# Çıkış verisi: Maaşlar
y = np.array([45000, 50000, 60000, 80000, 110000, 150000, 200000, 300000, 400000, 500000])

# Veriyi eğitim (%80) ve test (%20) olarak ayırıyoruz
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Polinom özellikleri (x² gibi) üretmek için PolynomialFeatures nesnesi oluşturuluyor
# Burada derece 2 seçildi: [1, x, x²]
poly = PolynomialFeatures(degree=2)

# Eğitim ve test verilerine polinom dönüşüm uygulanıyor
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Doğrusal regresyon modeli oluşturuluyor
# Ancak veriler artık polinom dönüşüm geçirdiği için model eğri ilişkiyi öğrenebilecek
model = LinearRegression()
model.fit(X_train_poly, y_train)

# Test verileri üzerinden tahmin yapılır
y_pred = model.predict(X_test_poly)

# Modelin başarısı: Ortalama kare hata hesaplanır (MSE ne kadar küçükse, model o kadar iyidir)
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)
print("Predicted Values:", y_pred)

# ------------------------------------------------------------------------------

# GÖRSELLEŞTİRME
# Gerçek veriler mavi noktalarla, tahmin edilen eğri kırmızı çizgiyle gösterilir
X_poly_full = poly.transform(X)
y_poly_pred = model.predict(X_poly_full)

plt.scatter(X, y, color='blue', label='Gerçek Veriler')
plt.plot(X, y_poly_pred, color='red', label='Polinom Regresyon Eğrisi')
plt.xlabel("Tecrübe (Yıl)")
plt.ylabel("Maaş (TL)")
plt.title("Polinom Regresyon ile Maaş Tahmini")
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------------------------------------------
# SONUÇ:
# Polinom regresyon, doğrusal regresyonun yakalayamadığı eğrisel ilişkileri öğrenebilir.
# Maaş-tecrübe örneğinde, deneyim arttıkça maaş artışı ivmeleniyorsa bu model daha başarılıdır.
# ------------------------------------------------------------------------------
