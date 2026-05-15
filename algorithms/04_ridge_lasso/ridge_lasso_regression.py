from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

#Ridge Regression (L2 regularizasyon)
#Büyük katsayıları cezalandırır ama sıfırlamaz. Özellikle çoklu değişkenli veri varsa ve hepsi bir miktar bilgi taşıyorsa iyi sonuç verir. Daha stabil ve sağlamdır.

# Lasso Regression (L1 regularizasyon) Büyük katsayıları cezalandırır ve bazılarını sıfıra çeker. Özellik seçiminde (feature selection) kullanılır. Gereksiz özellikleri ortadan kaldırabilir.
# 🔍 Hangi Modeli Seçeceğim?
# Çok sayıda özelliğin (kolonun) olduğu bir veri setin varsa:
# Eğer bazı özelliklerin gereksiz olduğunu düşünüyorsan → Lasso kullan.
# Eğer tüm özelliklerin önemli olabileceğini düşünüyorsan → Ridge daha iyi olabilir.
# Basit veri setlerinde (tek özellik, az veri):
# Genelde LinearRegression yeterlidir ama kıyaslama için Ridge ve Lasso'yu denemek mantıklı.
# Ridge genelde daha stabil sonuç verir.


# Veri setimizi tanımlıyoruz (ev büyüklüğü ve fiyatı)
X = np.array([[1400], [1600], [1700], [1875], [1100], [1550], [2350], [2450]])  # Girdi verileri (özellikler): evin metrekareleri
y = np.array([245000, 312000, 279000, 308000, 199000, 219000, 405000, 324000])   # Hedef veriler: ev fiyatları

# Veriyi eğitim ve test olarak ayırıyoruz (%80 eğitim, %20 test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ridge Regression
ridge_model = Ridge(alpha=1.0)  # Ridge modeli oluşturuldu
ridge_model.fit(X_train,y_train)  # Eğitim verisi ile öğreniyor
ridge_pred = ridge_model.predict(X_test)  # Test verisinde tahmin
ridge_mse = mean_squared_error(y_test, ridge_pred)  # Tahmin başarısı ölçülüyor
print((" Ridge Mean Squared error :", ridge_mse))


# Lasso Regression
lasso_model = Lasso(alpha=0.1) # alpha controls the regularization strength
lasso_model.fit(X_train, y_train)
lasso_pred = lasso_model. predict(X_test)
lasso_mse = mean_squared_error(y_test, lasso_pred)
print("Lasso Mean Squared Error:", lasso_mse)