# -*- coding: utf-8 -*-
"""
Lojistik Regresyon Açıklaması:
------------------------------
- Lojistik regresyon, çıktı değişkeninin iki sınıftan (0 veya 1) oluştuğu durumlarda kullanılır.
- Doğrudan değer tahmini yerine, belirli bir sınıfa ait olma olasılığını verir (0 ile 1 arasında).
- Temel özellik: Sigmoid (S-şeklinde) bir fonksiyon kullanarak olasılık hesaplar.
- Kullanım Alanları:
    * Hastalığın olup olmadığını tahmin etme
    * Sınavı geçme/geçmeme
    * Müşteri ürünü alır/almaz tahmini
- Avantajları:
    * Olasılık çıktısı verir, bu sayede karar eşiği ayarlanabilir.
    * İkili sınıflandırmada hızlı ve basit çalışır.
- Dezavantajları:
    * Doğrusal olarak ayrılmayan verilerde performansı düşebilir.
"""

# Gerekli kütüphaneleri yüklüyoruz
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# --------------------------------------------------------------------------
# VERİ SETİ
# X = çalışılan saat
# y = 0 (kaldı) veya 1 (geçti)
# --------------------------------------------------------------------------
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

# Veriyi eğitim (%80) ve test (%20) olarak ayırıyoruz
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------------------------------
# MODEL OLUŞTURMA VE EĞİTİM
# --------------------------------------------------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# --------------------------------------------------------------------------
# TEST VE DEĞERLENDİRME
# --------------------------------------------------------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("Doğruluk Oranı:", accuracy)
print("Confusion Matrix:\n", conf_matrix)

# --------------------------------------------------------------------------
# GÖRSELLEŞTİRME - Sigmoid Eğrisi
# --------------------------------------------------------------------------
# 0-11 arası 300 nokta oluşturuyoruz (daha pürüzsüz bir eğri için)
X_range = np.linspace(0, 11, 300).reshape(-1, 1)

# Her bir X değeri için "1" sınıfına ait olma olasılığını tahmin ediyoruz
y_proba = model.predict_proba(X_range)[:, 1]

# Gerçek veri noktalarını mavi, sigmoid eğrisini kırmızı çiziyoruz
plt.scatter(X, y, color='blue', label='Gerçek Veriler')
plt.plot(X_range, y_proba, color='red', label='Sigmoid Eğrisi (Tahmin)')
plt.axhline(0.5, color='gray', linestyle='--', label='Karar Sınırı (0.5)')

# Grafik ayarları
plt.xlabel("Çalışma Saati")
plt.ylabel("Sınavı Geçme Olasılığı")
plt.title("Lojistik Regresyon ile Tahmin Eğrisi")
plt.legend()
plt.grid(True)
plt.ylim(-0.1, 1.1)  # Y eksenini 0-1 arasında sınırla
plt.show()

# --------------------------------------------------------------------------
# SONUÇ:
# Model, çalışılan saat arttıkça sınavı geçme olasılığının nasıl değiştiğini
# S-şeklinde bir eğri ile gösterir. 0.5 eşiği genelde karar sınırı olarak kullanılır.
# --------------------------------------------------------------------------
