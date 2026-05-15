import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Görselleştirme ayarları
plt.style.use('seaborn')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)


# Veri setini yükle
def load_data():
    """Veri setini yükler ve temel bilgileri gösterir."""
    df = pd.read_csv("train.csv")
    print(f"Veri seti boyutu: {df.shape}")
    print("\nİlk 5 gözlem:")
    print(df.head())
    return df


def veri_temizleme(df):
    """Veri setindeki eksik değerleri temizler ve düzenler."""
    print("\n=== VERİ TEMİZLEME İŞLEMLERİ ===")

    # Eksik değer analizi
    print("\nEksik Değer Analizi:")
    eksik_veri = df.isnull().sum().sort_values(ascending=False)
    eksik_veri = eksik_veri[eksik_veri > 0]
    print(eksik_veri)

    # Eksik veri yüzdesi
    plt.figure(figsize=(12, 6))
    (eksik_veri / len(df) * 100).plot(kind='bar')
    plt.title("Eksik Veri Yüzdeleri", fontsize=14)
    plt.ylabel("Eksik Veri Yüzdesi (%)")
    plt.xticks(rotation=45)
    plt.show()

    # Grup bazında doldurma işlemleri
    df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
        lambda x: x.fillna(x.median()))

    # Kategorik değişkenlerdeki eksik değerler
    none_cols = ["Alley", "MasVnrType", "FireplaceQu", "PoolQC", "Fence", "MiscFeature"]
    df[none_cols] = df[none_cols].fillna("None")

    # Garaj ile ilgili değişkenler
    garage_cols = ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]
    df[garage_cols] = df[garage_cols].fillna("None")
    df["GarageYrBlt"] = df["GarageYrBlt"].fillna(0)

    # Bodrum ile ilgili değişkenler
    bsmt_cols = ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]
    df[bsmt_cols] = df[bsmt_cols].fillna("None")

    # Sayısal değişkenler
    num_cols = ["MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
                "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath"]
    df[num_cols] = df[num_cols].fillna(0)

    # Electrical (en yaygın değerle doldur)
    df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])

    # Temizleme sonrası kontrol
    print("\nTemizleme Sonrası Eksik Değerler:")
    print(df.isnull().sum().sort_values(ascending=False).head(5))

    return df


def veri_donusumleri(df):
    """Veri tipi dönüşümlerini ve encoding işlemlerini gerçekleştirir."""
    print("\n=== VERİ DÖNÜŞÜMLERİ ===")

    # Ordinal Encoding
    kalite_map = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
    kalite_cols = ['ExterQual', 'KitchenQual', 'HeatingQC', 'BsmtQual', 'BsmtCond', 'FireplaceQu']
    df[kalite_cols] = df[kalite_cols].replace(kalite_map)

    # Diğer ordinal dönüşümler
    df["GarageFinish"] = df["GarageFinish"].map({"None": 0, "Unf": 1, "RFn": 2, "Fin": 3})

    # One-Hot Encoding
    kategorik_cols = ['MSZoning', 'Street', 'Alley', 'LotShape', 'LandContour',
                      'Utilities', 'Neighborhood', 'BldgType', 'HouseStyle',
                      'GarageType', 'SaleType']
    df = pd.get_dummies(df, columns=kategorik_cols, drop_first=True)

    return df


def veri_analizi(df):
    """Veri setinin detaylı analizini ve görselleştirmesini yapar."""
    print("\n=== VERİ ANALİZİ VE GÖRSELLEŞTİRME ===")

    # Hedef Değişken Analizi
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # Orijinal fiyat dağılımı
    sns.histplot(df['SalePrice'], kde=True, bins=30, ax=axes[0], color='royalblue')
    axes[0].set_title("Orijinal Fiyat Dağılımı", fontsize=14)
    axes[0].set_xlabel("Fiyat ($)", fontsize=12)

    # Log dönüşümlü fiyat dağılımı
    log_price = np.log1p(df['SalePrice'])
    sns.histplot(log_price, kde=True, bins=30, ax=axes[1], color='green')
    axes[1].set_title("Log Dönüşümlü Fiyat Dağılımı", fontsize=14)
    axes[1].set_xlabel("Log(Fiyat)", fontsize=12)

    plt.tight_layout()
    plt.show()

    # Çarpıklık ve basıklık
    print("\nFiyat Dağılımı İstatistikleri:")
    print(f"Çarpıklık: {df['SalePrice'].skew():.4f}")
    print(f"Basıklık: {df['SalePrice'].kurtosis():.4f}")

    # Normallik testi
    stat, p = stats.shapiro(df['SalePrice'].sample(1000)) if len(df) > 5000 else stats.shapiro(df['SalePrice'])
    print(f"\nShapiro-Wilk Normallik Testi: p-değeri = {p:.4f}")
    print("Normal dağılım" if p > 0.05 else "Normal dağılım değil")

    # Korelasyon Analizi
    plt.figure(figsize=(16, 12))
    corr = df.select_dtypes(include=['number']).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', vmin=-1, vmax=1, center=0)
    plt.title("Değişkenler Arası Korelasyon Matrisi (Üst Üçgen)", fontsize=14)
    plt.show()

    # Fiyatla en yüksek korelasyona sahip özellikler
    top_corr = corr['SalePrice'].sort_values(ascending=False).head(10)
    print("\nFiyatla En Yüksek Korelasyona Sahip Özellikler:")
    print(top_corr)

    # Önemli Özelliklerin Görselleştirilmesi
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # Yaşam Alanı vs Fiyat
    sns.regplot(x='GrLivArea', y='SalePrice', data=df, ax=axes[0, 0],
                scatter_kws={'alpha': 0.3}, line_kws={'color': 'red'})
    axes[0, 0].set_title("Yaşam Alanı vs Fiyat", fontsize=12)

    # Genel Kalite vs Fiyat
    sns.boxplot(x='OverallQual', y='SalePrice', data=df, ax=axes[0, 1])
    axes[0, 1].set_title("Genel Kalite vs Fiyat", fontsize=12)

    # Bodrum Alanı vs Fiyat
    sns.regplot(x='TotalBsmtSF', y='SalePrice', data=df, ax=axes[1, 0],
                scatter_kws={'alpha': 0.3}, line_kws={'color': 'red'})
    axes[1, 0].set_title("Bodrum Alanı vs Fiyat", fontsize=12)

    # Yapım Yılı vs Fiyat
    sns.scatterplot(x='YearBuilt', y='SalePrice', data=df, ax=axes[1, 1], alpha=0.5)
    axes[1, 1].set_title("Yapım Yılı vs Fiyat", fontsize=12)

    plt.tight_layout()
    plt.show()

    # Aykırı Değer Analizi
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.boxplot(y='GrLivArea', data=df, ax=axes[0], color='lightblue')
    axes[0].set_title("Yaşam Alanı", fontsize=12)

    sns.boxplot(y='TotalBsmtSF', data=df, ax=axes[1], color='lightgreen')
    axes[1].set_title("Bodrum Alanı", fontsize=12)

    sns.boxplot(y='SalePrice', data=df, ax=axes[2], color='salmon')
    axes[2].set_title("Fiyat", fontsize=12)

    plt.tight_layout()
    plt.show()

    # Aykırı değer tespiti
    def detect_outliers(df, columns, threshold=3):
        outliers = pd.DataFrame()
        for col in columns:
            z = np.abs(stats.zscore(df[col]))
            outliers[col] = z > threshold
        return outliers

    outlier_cols = ['GrLivArea', 'TotalBsmtSF', 'SalePrice']
    outliers = detect_outliers(df, outlier_cols)
    print("\nAykırı Değer Sayıları:")
    print(outliers.sum())


def main():
    print("=== KONUT FİYAT TAHMİN PROJESİ VERİ ANALİZİ ===")

    # Veri yükleme
    df = load_data()

    # Veri temizleme
    df_cleaned = veri_temizleme(df)

    # Veri dönüşümleri
    df_transformed = veri_donusumleri(df_cleaned)

    # Veri analizi
    veri_analizi(df_transformed)

    print("\n=== ANALİZ TAMAMLANDI ===")


if __name__ == "__main__":
    main()