# -*- coding: utf-8 -*-
"""
Lineer Regresyon Açıklaması:
----------------------------
- Lineer regresyon, bağımsız değişken (X) ile bağımlı değişken (y) arasındaki ilişkiyi
  en iyi açıklayan doğrusal (düz çizgi) modeli bulmaya çalışır.
- Temel mantık: Gerçek ve tahmin edilen değerler arasındaki kare farkların toplamını (MSE) en aza indiren
  doğruyu çizer.
- Kullanım Alanları:
    * Ev fiyatı tahmini (metrekareye göre fiyat)
    * Maaş tahmini (deneyim yılına göre)
    * Satış tahmini (reklam bütçesine göre)
- Avantajları:
    * Basit ve hızlıdır.
    * Yorumlamak kolaydır.
- Dezavantajları:
    * Doğrusal olmayan (eğrisel) ilişkilerde iyi çalışmaz.
- Polinom regresyon ile farkı:
    * Lineer regresyon düz çizgi çizer.
    * Polinom regresyon eğrisel çizgi çizebilir.
"""

# Gerekli kütüphaneleri içe aktarıyoruz
from sklearn.linear_model import LinearRegression  # Doğrusal regresyon modeli
from sklearn.model_selection import train_test_split  # Veriyi eğitim ve test olarak ayırmak için
from sklearn.metrics import mean_squared_error  # Tahmin hatasını ölçmek için
import numpy as np  # Sayısal işlemler için

# Veri seti (Ev büyüklüğü ve fiyatı)
X = np.array([
    [1400], [1600], [1700], [1875],
    [1100], [1550], [2350], [2450]
])  # Özellik: evin metrekaresi
y = np.array([
    245000, 312000, 279000, 308000,
    199000, 219000, 405000, 324000
])  # Hedef: ev fiyatı

# Veriyi eğitim (%80) ve test (%20) olarak ayırıyoruz
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model oluşturma
model = LinearRegression()

# Modeli eğitme
model.fit(X_train, y_train)

# Test verileri üzerinde tahmin yapma
y_pred = model.predict(X_test)

# Modelin hata miktarını ölçme (Mean Squared Error)
mse = mean_squared_error(y_test, y_pred)

# Sonuçları yazdırma
print("Mean Squared Error:", mse)       # Hata değeri (küçükse iyi)
print("Predicted Values:", y_pred)      # Test verisi için tahmin edilen ev fiyatları
