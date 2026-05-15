import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (mean_squared_error, r2_score, confusion_matrix,
                             accuracy_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, auc, classification_report)
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_regression


# 1. Veriyi Yükleme ve İnceleme
df = pd.read_csv("StudentsPerformance.csv")

# 2. Türkçeleştirme ve Ön İşleme
df = df.rename(columns={
    "gender": "cinsiyet",
    "race/ethnicity": "etnik_grup",
    "parental level of education": "ebeveyn_egitim",
    "lunch": "oglen_yemegi",
    "test preparation course": "hazirlik_kursu",
    "math score": "matematik_puani",
    "reading score": "okuma_puani",
    "writing score": "yazma_puani"
})

# 3. Yeni Özellikler Oluşturma
df["ortalama_puani"] = df[["matematik_puani", "okuma_puani", "yazma_puani"]].mean(axis=1)
df["toplam_puan"] = df["matematik_puani"] + df["okuma_puani"] + df["yazma_puani"]
df["gecti_mi"] = df["ortalama_puani"].apply(lambda x: 1 if x >= 60 else 0)

# Ebeveyn eğitim seviyesini sayısallaştırma
education_map = {
    'some high school': 1,
    'high school': 2,
    'some college': 3,
    "associate's degree": 4,
    "bachelor's degree": 5,
    "master's degree": 6
}
df['ebeveyn_egitim_seviyesi'] = df['ebeveyn_egitim'].map(education_map)

# 4. One-Hot Encoding
df_encoded = pd.get_dummies(df, columns=["cinsiyet", "etnik_grup", "oglen_yemegi", "hazirlik_kursu"], drop_first=True)

# 5. Özellik Seçimi ve Veri Ayırma
X = df_encoded.drop(columns=["ortalama_puani", "gecti_mi", "ebeveyn_egitim"])
y_reg = df_encoded["ortalama_puani"]
y_cls = df_encoded["gecti_mi"]

# 6. Veri Normalleştirme
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 7. Train-Test Ayırma
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_scaled, y_reg, test_size=0.2, random_state=42)
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X_scaled, y_cls, test_size=0.2, random_state=42)

print("\nVeri Ön İşleme Tamamlandı!")
print(f"Özellik Sayısı: {X.shape[1]}")
print(f"Geçen Öğrenci Oranı: {df['gecti_mi'].mean():.2%}")

# REGRESYON MODELLERİ
print("\n" + "=" * 50)
print("REGRESYON MODELLERİ".center(50))
print("=" * 50)

models_reg = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.1),
    "Polynomial Regression": Pipeline([
        ('poly', PolynomialFeatures(degree=2)),
        ('linear', LinearRegression())
    ])
}

for name, model in models_reg.items():
    model.fit(X_train_reg, y_train_reg)
    y_pred = model.predict(X_test_reg)
    mse = mean_squared_error(y_test_reg, y_pred)
    r2 = r2_score(y_test_reg, y_pred)

    print(f"\n{name}:")
    print(f"- MSE: {mse:.2f}")
    print(f"- R²: {r2:.2f}")

    if name == "Linear Regression":
        # Özellik önem sıralaması
        coef = pd.Series(model.coef_, index=X.columns)
        print("\nÖzellik Önem Sıralaması:")
        print(coef.abs().sort_values(ascending=False).head(10))

# SINIFLANDIRMA MODELLERİ
print("\n" + "=" * 50)
print("SINIFLANDIRMA MODELLERİ".center(50))
print("=" * 50)

models_cls = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

for name, model in models_cls.items():
    model.fit(X_train_cls, y_train_cls)
    y_pred = model.predict(X_test_cls)
    y_proba = model.predict_proba(X_test_cls)[:, 1] if hasattr(model, "predict_proba") else [0] * len(y_test_cls)

    print(f"\n{name}:")
    print(classification_report(y_test_cls, y_pred))
    print(f"- Accuracy: {accuracy_score(y_test_cls, y_pred):.2f}")
    print(f"- ROC-AUC: {roc_auc_score(y_test_cls, y_proba):.2f}" if hasattr(model,
                                                                            "predict_proba") else "- ROC-AUC: Not available")

    # KNN için en iyi k değerini bulma
    if name == "KNN":
        param_grid = {'n_neighbors': range(1, 20)}
        grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
        grid.fit(X_train_cls, y_train_cls)
        print(f"- Optimal k: {grid.best_params_['n_neighbors']}")

# GÖRSELLEŞTİRME
print("\n" + "=" * 50)
print("GÖRSELLEŞTİRMELER".center(50))
print("=" * 50)

plt.figure(figsize=(15, 10))

# 1. Puan Dağılımları
plt.subplot(2, 2, 1)
sns.histplot(data=df, x="ortalama_puani", hue="gecti_mi", kde=True, bins=30, palette="coolwarm")
plt.title("Ortalama Puan Dağılımı (Geçme Durumuna Göre)")
plt.xlabel("Ortalama Puan")
plt.ylabel("Frekans")

# 2. Korelasyon Matrisi
plt.subplot(2, 2, 2)
corr_matrix = df[["matematik_puani", "okuma_puani", "yazma_puani", "ortalama_puani", "gecti_mi"]].corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0)
plt.title("Puanların Korelasyon Matrisi")

# 3. ROC Eğrileri
plt.subplot(2, 2, 3)
for name, model in models_cls.items():
    if hasattr(model, "predict_proba"):
        model.fit(X_train_cls, y_train_cls)
        y_proba = model.predict_proba(X_test_cls)[:, 1]
        fpr, tpr, _ = roc_curve(y_test_cls, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Eğrileri')
plt.legend(loc="lower right")

# 4. Özellik Önemliliği
plt.subplot(2, 2, 4)
rf = RandomForestClassifier()
rf.fit(X_train_cls, y_train_cls)
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.nlargest(10).plot(kind='barh')
plt.title("Özellik Önem Sıralaması (Random Forest)")
plt.xlabel("Önem Skoru")

plt.tight_layout()
plt.show()

print("\nTüm analizler başarıyla tamamlandı!")