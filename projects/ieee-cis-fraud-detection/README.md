# YBS3259 — IEEE-CIS Fraud Detection

**Ders:** YBS3259 Makine Öğrenmesi | **Dönem:** Bahar 2025-2026

## Ekip
| İsim | Rol |
|---|---|
| Emre Çağlar |  Model Geliştirme & Değerlendirme |
| Yağız Ayık | Keşifsel Veri Analizi (EDA) |
| Mustafa Kocaman |Veri Ön İşleme & Feature Engineering |

## Proje Tipi
Classification — Seçenek 1

## Veri Seti
[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)
- train_transaction.csv: 590,540 satır, 394 sütun
- train_identity.csv: 144,233 satır, 41 sütun
- Hedef: isFraud (~3.5% dengesiz sınıf)

## Kurulum
```bash
pip install -r requirements.txt
```

## Veri Seti İndirme
```bash
kaggle competitions download -c ieee-fraud-detection
unzip ieee-fraud-detection.zip -d data/raw/
```

## Çalıştırma
```bash
jupyter notebook notebooks/ieee_fraud_final.ipynb
```

## Streamlit Arayüzü
```bash
streamlit run app/streamlit_app.py
```

## Başarı Kriterleri
- ROC-AUC ≥ 0.90
- Fraud Recall ≥ 0.80
- Precision ≥ 0.70

## CRISP-DM Akışı
```mermaid
flowchart LR
    A[Business Understanding] --> B[Data Understanding]
    B --> C[Data Preparation]
    C --> D[Modeling]
    D --> E[Evaluation]
    E --> F[Deployment]
    F -->|Geri Bildirim| B
```

## Dosya Yapısı
```
YBS3259_IEEE_Fraud_Final/
├── data/
│   ├── raw/                    # Kaggle'dan indirilen ham veri
│   └── processed/              # Ön işlenmiş veri
├── notebooks/
│   └── ieee_fraud_final.ipynb  # Ana notebook
├── models/
│   ├── best_model.joblib
│   └── pipeline.joblib
├── app/
│   └── streamlit_app.py
├── figures/
├── requirements.txt
└── README.md
```
