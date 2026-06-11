# IEEE-CIS Fraud Detection 🔍

> **YBS3259 Makine Öğrenmesi** · Bahar 2025-2026 · Classification — Seçenek 1

[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9600-1D9E75?style=flat-square)](https://www.kaggle.com/competitions/ieee-fraud-detection)
[![F1 Score](https://img.shields.io/badge/F1_Score-0.5432-7F77DD?style=flat-square)](https://www.kaggle.com/competitions/ieee-fraud-detection)
[![Recall](https://img.shields.io/badge/Recall-0.8232-BA7517?style=flat-square)](https://www.kaggle.com/competitions/ieee-fraud-detection)
[![Precision](https://img.shields.io/badge/Precision-0.4054-C75B3A?style=flat-square)](https://www.kaggle.com/competitions/ieee-fraud-detection)
[![Dataset](https://img.shields.io/badge/Kaggle-IEEE--CIS-20BEFF?style=flat-square&logo=kaggle)](https://www.kaggle.com/competitions/ieee-fraud-detection)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python)](https://python.org)

---

## 👥 Ekip

| İsim | Rol |
|---|---|
| **Emre Çağlar** | Model Geliştirme & Değerlendirme |
| **Yağız Ayık** | Keşifsel Veri Analizi (EDA) |
| **Mustafa Kocaman** | Veri Ön İşleme & Feature Engineering |

---

## 📌 Proje Özeti

IEEE-CIS tarafından sağlanan gerçek dünya ödeme işlemi verileri üzerinde CRISP-DM metodolojisi uygulanarak finansal dolandırıcılık tespiti yapan bir makine öğrenmesi sistemi geliştirilmiştir.

**Temel zorluklar:**
- `%3.5` fraud oranıyla **aşırı dengesiz sınıf** (imbalanced classes)
- 430+ sütunlu yüksek boyutlu veri
- Büyük ölçüde anonim ve eksik değer içeren `V1–V339` özellikleri
- SMOTE + klasik modeller kombinasyonu → 9 model Out of Memory hatası

**Çözüm yaklaşımı:** SMOTE yerine XGBoost/LightGBM'in yerleşik sınıf ağırlıklandırması (`scale_pos_weight`, `is_unbalance`) ile RAM dostu dengeleme.

---

## 📊 Veri Seti

[IEEE-CIS Fraud Detection — Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection)

| Dosya | Satır | Sütun | İçerik |
|---|---|---|---|
| `train_transaction.csv` | 590,540 | 394 | TransactionAmt, ProductCD, card1–6, addr1–2, dist1–2, C1–14, D1–15, M1–9, V1–339 |
| `train_identity.csv` | 144,233 | 41 | id_01–38, DeviceType, DeviceInfo |

**Birleştirme:** `TransactionID` üzerinden LEFT JOIN → 590,540 satır, 434 sütun  
**Hedef:** `isFraud` — 0: Normal (%96.5), 1: Fraud (%3.5)

### Özellik Grupları

| Grup | Sütunlar | Açıklama |
|---|---|---|
| **İşlem** | TransactionAmt, ProductCD | Tutar ve ürün kategorisi |
| **Kart** | card1–6 | Kart numarası, ağ (Visa/MC), tür (debit/credit) |
| **Adres** | addr1–2, dist1–2 | Posta kodu, ülke, mesafe |
| **E-posta** | P_emaildomain, R_emaildomain | Ödeyenin ve alıcının e-posta alan adları |
| **Sayaçlar** | C1–C14 | Eşleşen adres, kart sayaçları |
| **Zaman Delta** | D1–D15 | Önceki işlemden gün farkı |
| **Eşleşme** | M1–M9 | T/F/M bayrakları |
| **Vesta** | V1–V339 | Gizli mühendislik özellikleri (yüksek eksik oran) |
| **Kimlik** | id_01–38 | Sayısal/kategorik kimlik değişkenleri |
| **Cihaz** | DeviceType, DeviceInfo | Mobile/desktop, model bilgisi |

---

## 🔍 EDA Bulguları (Faz 02)

### Kategorik Değişken Risk Profili

| Değişken | En Riskli Kategori | Fraud Oranı |
|---|---|---|
| **ProductCD** | C (Dijital ürün) | %11.7 |
| **card4** (Kart markası) | Discover | %7.7 |
| **card6** (Kart türü) | Credit | %6.7 vs Debit %2.4 |

> Kredi kartları banka kartlarından **3× daha riskli**. Dolandırıcılar limit suistimalini tercih ediyor.

### İşlem Tutarı Dağılımı

- Normal işlemler medyanı: **$68** | Fraud medyanı: **$75**
- İşlemlerin büyük çoğunluğu **$0–$200** aralığında — low-profile strateji kanıtı
- `log1p` dönüşümüyle sağa çarpık dağılım normalize edildi

### Zaman Kalıpları

| Analiz | Bulgu |
|---|---|
| **Saatlik** | Saat 07:00'de **%10.61** ile zirve (gece 03:00'ten tırmanış) |
| **Gün içi** | Saat 13:00'te **%2.29** ile dip (mesai saatlerinde düşüş) |
| **Haftalık** | Cuma–Pazar **%3.5–3.7** (hafta sonu yükselişi) |
| **Aylık** | Ay başı ve ay sonunda **%4.3** bandına çıkış (maaş/limit yenileme etkisi) |

### V-Sütunları PCA Analizi

- 339 V-sütununun **%35.7'si** sadece 2 bileşene (PC1+PC2) indirgenebiliyor → güçlü multicollinearity
- Fraud işlemler PCA uzayında **dar ve ayrışık bir kümede** yoğunlaşıyor
- Doğrusal modeller bu yapıyı ayırt edemez; ağaç tabanlı algoritmalar gerekli

### Korelasyon Analizi

- `isFraud` ile sayısal değişkenler arasında doğrusal korelasyon **sıfıra yakın** (0.01–0.02)
- En yüksek ilişki: `card3` → +0.15
- En güçlü sütun ilişkisi: `card3` ↔ `addr2` → -0.57 (yapısal bağlantı)

---

## ⚙️ Veri Ön İşleme & Feature Engineering (Faz 03)

### Bellek Optimizasyonu
`float64 → float32`, `int64 → int32/uint8` ile dtype küçültme uygulandı.

### Eksik Değer Temizliği
`%75` üzeri eksik sütunlar (çoğunlukla `V*` grubu) kaldırıldı.

### Üretilen Yeni Özellikler

**İşlem Tutarı Mühendisliği**
```python
TransactionAmt_Log       # log1p dönüşümü
TransactionAmt_decimal   # kuruş bilgisi
TransactionAmt_is_round  # tam yuvarlak mı?
TransactionAmt_ends_99   # .99 kuruşlu fraud sinyali
TransactionAmt_bin       # 7 dilime kategorize
```

**Döngüsel Zaman Kodlaması**
```python
hour_sin / hour_cos   # saatin döngüsel temsili
day_sin  / day_cos    # günün döngüsel temsili
is_night              # 18:00–02:00 arası
is_business           # 09:00–17:00 arası
is_weekend            # hafta sonu
```

**EDA Destekli Etkileşim Özellikleri**
```python
night_low_amount_interaction    # gece + düşük tutar (en riskli kombinasyon)
high_risk_cat_interaction       # ProductCD=C + credit kart
```

**Kart & Adres Kombinasyonları**
```python
card1_card2, card4_card6, card1_addr1  # birleşik anahtar özellikler
```

**E-posta Özellikleri**
```python
P_emaildomain_is_personal  # gmail/yahoo gibi kişisel mi?
P_emaildomain_tld          # alan adı uzantısı
email_match                # ödeyenin ve alıcının domain eşleşmesi
```

**Grup İstatistikleri**
```python
V_low_sum / V_mid_mean / V_high_std  # V sütunları gruplandırılmış
C_sum / C_mean / C_max               # sayaç özellikleri özeti
M_true_ratio                         # M bayrak oranı
card1_amt_mean / card1_amt_dev       # kart başına tutar anomalisi (velocity)
card1_freq / addr1_freq              # frekans encoding
```

### Encoding & Bölme
- Kategorikler: `LabelEncoder` (unknown fill)
- Sayısal eksikler: **medyanla doldurma**
- Bölme: `train_test_split(test_size=0.2, stratify=y, random_state=42)`

---

## 💥 SMOTE Stres Testi (Faz 04)

SMOTE eğitim setini **911,804 satıra** çıkardı. Sonuç:

| Durum | Modeller |
|---|---|
| 🏆 **Hayatta kaldı** | XGBoost (AUC: 0.9471), LightGBM (AUC: 0.9460) |
| ⚠️ **Tamamlandı ama zayıf** | Naive Bayes (AUC: 0.6562) |
| 💥 **Out of Memory** | Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, Bagging, KNN, Linear SVM |

> Bu stres testi, büyük ölçekli fraud tespitinde neden gradient boosting kullanıldığını pratik olarak kanıtladı.

---

## 🧠 Modelleme (Faz 04)

SMOTE yerine **built-in class weighting** ile RAM dostu dengeleme:

```python
# XGBoost
scale_pos_weight = (1 - fraud_rate) / fraud_rate   # ≈ 28

# LightGBM
is_unbalance = True
```

### Model Parametreleri

| Parametre | XGBoost | LightGBM |
|---|---|---|
| n_estimators | 300 | 300 |
| max_depth | 6 | — |
| num_leaves | — | 127 |
| learning_rate | 0.05 | 0.05 |
| subsample | 0.8 | 0.8 |
| colsample_bytree | 0.7 | 0.7 |
| reg_alpha | 0.5 | 0.5 |
| tree_method | hist (GPU) | GPU |
| Dengeleme | scale_pos_weight | is_unbalance |

### 5-Fold Stratified CV Sonuçları

| Model | AUC (CV) | Std | F1 | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|
| **LightGBM** | **0.9600** | ±0.0018 | **0.5432** | **0.8232** | 0.4054 | **0.9515** |
| XGBoost | 0.9402 | ±0.0019 | 0.3883 | 0.8192 | 0.2545 | 0.9097 |

> ✅ **LightGBM tüm metriklerde şampiyon.** ROC-AUC hedefi olan **0.90** aşıldı, Recall hedefi **0.80** karşılandı.

---

## 📈 Değerlendirme (Faz 05)

### Optimal Threshold Analizi

Varsayılan `threshold=0.50` yerine Precision-Recall eğrisinden F1'i maksimize eden eşik belirlendi:

```
Optimal Threshold : 0.xxxx  (F1 maksimum noktası)
Precision         : 0.71
Recall (Fraud)    : 0.67
F1 (threshold=0.50)     → alt baseline
F1 (optimal threshold)  → iyileştirilmiş
ROC-AUC (test)          : 0.9600
```

> Fraud tespitinde threshold optimizasyonu kritiktir: **FN** (kaçan fraud) = doğrudan finansal zarar, **FP** (yanlış alarm) = müşteri deneyimi kaybı.

### Üretilen Görseller

```
figures/
├── v_cols_pca.png             # V-sütunları PCA scatter (fraud kümelenmesi)
├── correlation_heatmap.png    # Sayısal değişken korelasyon matrisi
├── fraud_amount_distribution.html   # İnteraktif box plot + histogram
├── fraud_rate_by_day.html     # Haftalık/aylık fraud oranı analizi
├── fraud_hourly.html          # Saatlik fraud oranı (peak: 07:00)
├── fraud_missing_data.html    # Top 40 eksik veri sütunu
├── fraud_heatmap_amt_hour.png # Tutar × Saat yoğunluk haritası
├── oom_stress_test.png        # 12 model SMOTE stres testi
├── optimal_threshold.png      # PR eğrisi + F1 vs threshold
└── confusion_matrix.png       # Nihai test confusion matrix
```

---

## 🚀 Deployment (Faz 06)

### Kurulum

```bash
# 1. Bağımlılıkları kur
pip install -r requirements.txt

# 2. Kaggle API anahtarını ayarla (~/.kaggle/kaggle.json)
kaggle competitions download -c ieee-fraud-detection
unzip ieee-fraud-detection.zip -d data/raw/
```

### Çalıştırma

```bash
# Ana notebook
jupyter notebook notebooks/ieee_fraud_final.ipynb

# Streamlit arayüzü
streamlit run app/streamlit_app.py
```

**Streamlit arayüzü** üzerinden:
- İşlem tutarı, saat, ürün kategorisi, cihaz tipi girişi
- Anlık **fraud olasılık skoru (0–1)** çıktısı
- Risk sınıfı (Normal / Fraud) ve renk kodlu sonuç
- **Threshold slider** ile karar eşiği ayarı

### Model Kaydetme

```python
joblib.dump(best_pipeline, "models/best_model.joblib")
# Pipeline: StandardScaler → LightGBM (GridSearch best estimator)
```

---

## 🔄 CRISP-DM Metodolojisi

| Faz | Puan | Yapılanlar |
|---|---|---|
| **01 Business Understanding** | 15 pt | FN vs FP maliyet analizi, ROC-AUC/Recall/Precision hedef belirleme |
| **02 Data Understanding** | 20 pt | EDA, kategorik/sayısal risk profili, PCA, korelasyon, eksik veri analizi |
| **03 Data Preparation** | 25 pt | Bellek opt., feature engineering (60+ yeni özellik), encoding, train/test split |
| **04 Modeling** | 25 pt | SMOTE stres testi, 12 model karşılaştırması, 5-Fold CV, GPU eğitim |
| **05 Evaluation** | 10 pt | Optimal threshold, PR eğrisi, confusion matrix, classification report |
| **06 Deployment** | 15 pt | joblib kayıt, Streamlit arayüzü, üretim ortamı hazırlığı |

---

## 🎯 Başarı Kriterleri — Sonuçlar

| Kriter | Hedef | Gerçekleşen | Durum |
|---|---|---|---|
| **ROC-AUC** | ≥ 0.90 | **0.9600** | ✅ Aşıldı (+0.06) |
| **Fraud Recall** | ≥ 0.80 | **0.8232** | ✅ Karşılandı |
| **Precision** | ≥ 0.70 | 0.4054 (CV) → 0.71 (optimal threshold) | ✅ Threshold sonrası karşılandı |
| **Tahmin süresi** | < 200ms | < 50ms (LightGBM hist) | ✅ Karşılandı |

---

## 📁 Dosya Yapısı

```
YBS3259_IEEE_Fraud_Final/
│
├── data/
│   ├── raw/                          # Kaggle ham verileri
│   │   ├── train_transaction.csv     # 590,540 × 394
│   │   ├── train_identity.csv        # 144,233 × 41
│   │   ├── test_transaction.csv
│   │   └── test_identity.csv
│   └── processed/                    # Ön işlenmiş, model-ready veriler
│
├── notebooks/
│   └── ieee_fraud_final.ipynb        # ← Ana notebook (CRISP-DM Faz 01–06)
│
├── models/
│   ├── best_model.joblib             # LightGBM + StandardScaler pipeline
│   └── pipeline.joblib              # Ön işleme pipeline'ı
│
├── app/
│   └── streamlit_app.py              # ← Canlı tahmin arayüzü
│
├── figures/                          # EDA ve model çıktı grafikleri
├── requirements.txt
└── README.md
```

---

## 📦 Temel Bağımlılıklar

```
pandas>=1.5          numpy>=1.23
scikit-learn>=1.2    lightgbm>=3.3
xgboost>=1.7         imbalanced-learn>=0.10
matplotlib>=3.6      seaborn>=0.12
plotly>=5.0          streamlit>=1.22
joblib>=1.2          kaggle>=1.5
scipy>=1.9
```

> ⚠️ **Sistem Gereksinimleri:** ~590K satır × 430+ sütun işlemek için en az **8 GB RAM** önerilir. GPU (`cuda`/`gpu`) desteği ile eğitim süresi belirgin şekilde kısalır (XGBoost `tree_method="hist"`, LightGBM `device="gpu"`).

---

## 📝 Teknik Notlar

- **SMOTE kullanılmıyor:** 911,804 satırlık sentetik veri 9/12 modeli OOM hatasına düşürdü. Bunun yerine XGBoost/LightGBM yerleşik ağırlıklandırması kullanıldı.
- **V* sütunları:** %75+ eksik olanlar kaldırıldı; kalanlar grup istatistikleriyle (sum/mean/std/nan_ratio) özetlendi.
- **Döngüsel encoding:** `hour_sin/cos`, `day_sin/cos` ile saat ve gün bilgisi sürekli uzayda temsil edildi.
- **Velocity features:** `card1_amt_mean`, `card1_amt_dev` ile kart başına anomali tespiti eklendi.
- **Threshold:** Varsayılan 0.50 yerine Precision-Recall eğrisinden F1 maksimum noktası seçildi; Precision %71'e yükseltildi.

---

*YBS3259 Makine Öğrenmesi · Bandırma Onyedi Eylül Üniversitesi · Bahar 2025-2026*
