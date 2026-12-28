# NYC Yellow Taxi Fare Predictor (XGBoost vs Feedforward Neural Network)

Aplikasi web kecerdasan buatan berbasis **Streamlit** untuk memprediksi total biaya perjalanan taksi kuning di New York City (`total_amount`) berdasarkan data perjalanan tabular skala besar menggunakan perbandingan algoritma **XGBoost Regressor** dan **Feedforward Neural Network (FNN)**.

**Identitas Penyusun**
- **Nama**: Muhammad Aullia Rahman
- **NIM**: 202310370311005
- **Live Demo Aplikasi**: [https://uapsemester6ml-wbqjbkcappz6ftx9enjx6kn.streamlit.app/](https://uapsemester6ml-wbqjbkcappz6ftx9enjx6kn.streamlit.app/)

## 1. Deskripsi Proyek

Estimasi biaya perjalanan taksi di wilayah perkotaan padat seperti New York City dipengaruhi oleh kombinasi jarak tempuh, durasi perjalanan, waktu penjemputan, zona asal dan tujuan, skema tarif standar maupun bandara, hingga metode pembayaran. Proyek Ujian Akhir Praktikum (UAP) Pembelajaran Mesin ini bertujuan untuk:
- Mengolah dan membersihkan lebih dari 3,7 juta baris rekaman perjalanan taksi NYC menjadi dataset terstruktur berkualitas tinggi.
- Melatih dan mengevaluasi dua pendekatan pemodelan pada data tabular: **XGBoost Regressor** dan **Feedforward Neural Network (FNN)**.
- Menyajikan dashboard web interaktif yang dilengkapi dengan skenario uji cepat, penjelasan model lokal dan global berbasis **Explainable AI (SHAP)**, serta simulasi sensitivitas (*What-If Analysis*) terhadap variasi jam dan jarak perjalanan.

## 2. Sumber Dataset

- **Nama Dataset**: NYC TLC Trip Record Data - Yellow Taxi Trip Records (Januari 2026)
- **Sumber Resmi**: [New York City Taxi and Limousine Commission (TLC) Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- **Ukuran Data Awal**: 3.724.889 baris dan 20 kolom (`yellow_tripdata_2026-01.parquet`)
- **Ukuran Setelah Pembersihan**: 2.496.797 baris dan 13 kolom (12 fitur input + 1 target `total_amount`)
- **Pembagian Data**: 80% data latih (1.997.437 baris) dan 20% data uji (499.360 baris)

### Daftar 12 Fitur Input
- **Fitur Numerik (`num_cols`)**: `passenger_count`, `trip_distance`, `trip_duration_min`, `pickup_hour`, `pickup_dayofweek`, `is_weekend`
- **Fitur Kategorikal (`cat_cols`)**: `VendorID`, `RatecodeID`, `store_and_fwd_flag`, `PULocationID`, `DOLocationID`, `payment_type`

## 3. Tahapan Instalasi dan Menjalankan Aplikasi

1. Kloning repositori ini:
   ```bash
   git clone https://github.com/Hiroyuuki01/UAP_Semester6_ML.git
   cd UAP_Semester6_ML
   ```

2. Instal seluruh dependensi Python:
   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

## 4. Deskripsi Model dan Fitur Dashboard

### Pipeline Preprocessing (`models/preprocessors.pkl`)
- Fitur kategorikal dikonversi menjadi representasi string bilangan bulat yang konsisten dan ditransformasikan menggunakan `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`.
- Fitur numerik distandarisasi menggunakan `StandardScaler()`.

### Arsitektur Kedua Model
1. **XGBoost Regressor (`models/xgb_model.pkl`)**:
   - `n_estimators = 300`, `max_depth = 8`, `learning_rate = 0.05`, `subsample = 0.8`, `colsample_bytree = 0.8`, `tree_method = "hist"`.
2. **Feedforward Neural Network (`models/fnn_model.keras`)**:
   - `Input(12)` -> `Dense(128, ReLU)` + `BatchNormalization` + `Dropout(0.2)` -> `Dense(64, ReLU)` + `BatchNormalization` + `Dropout(0.2)` -> `Dense(32, ReLU)` -> `Dense(1, Linear)`.
   - Dilatih menggunakan optimizer `Adam(1e-3)`, fungsi loss `MSE`, `EarlyStopping`, dan `ReduceLROnPlateau`.

### Fitur Utama Aplikasi (`app.py`)
1. **Tab 1 - Prediksi Tarif Interaktif**: Dilengkapi *Quick Preset Buttons* (Rute Singkat Manhattan, Bandara JFK Flat-Rate, Perjalanan Malam Akhir Pekan), form input manual dengan tombol **Hitung Prediksi Tarif**, kalkulasi otomatis status akhir pekan, perbandingan metrik prediksi berdampingan, estimasi rentang wajar berbasis MAE, dan tabel ringkasan profil perjalanan.
2. **Tab 2 - Explainable AI (XAI - SHAP)**: Visualisasi kontribusi fitur lokal per prediksi menggunakan TreeSHAP dalam satuan dolar beserta peringkat kepentingan fitur global (`feature_importances_`).
3. **Tab 3 - Simulasi What-If**: Grafik interaktif sensitivitas tarif selama 24 jam penjemputan (beserta penanda jam termurah dan termahal) serta kurva respons jarak 1 hingga 30 mil dengan penskalaan durasi proporsional.
4. **Tab 4 - Evaluasi & Perbandingan Model**: Perbandingan metrik evaluasi lengkap, analisis keunggulan performa model, dan galeri grafik pelatihan/EDA dari folder `assets/`.

## 5. Hasil Evaluasi dan Analisis

Evaluasi pada **499.360 sampel data uji**:

| Model | RMSE ($) | MAE ($) | R² Score |
| :--- | :---: | :---: | :---: |
| **XGBoost Regressor** | **3.71** (3.7061) | **1.68** (1.6786) | **0.9714** |
| **Feedforward Neural Network (FNN)** | 4.58 (4.5805) | 2.31 (2.3051) | 0.9563 |

### Grafik Learning Curve Pelatihan

| XGBoost Learning Curve (Train vs Validation RMSE) | FNN Learning Curve (Train vs Validation MSE) |
| :---: | :---: |
| ![XGBoost Learning Curve](assets/xgb_learning_curve.png) | ![FNN Learning Curve](assets/learning_curve.png) |

**Kesimpulan Analisis**:
- **XGBoost Regressor** unggul dengan R² **0.9714**, menurunkan MAE sebesar **27,2%** ($1.68 vs $2.31) dan RMSE sebesar **19,1%** ($3.71 vs $4.58) dibandingkan FNN. Pohon keputusan bertingkat mampu memodelkan aturan tarif diskrit (seperti tarif tetap Bandara JFK pada `RatecodeID = 2` dan variasi tip pada `payment_type`) serta mengisolasi ID zona lokasi (`PULocationID` dan `DOLocationID`) yang dikodekan secara ordinal dengan lebih presisi dibandingkan jaringan saraf kontinu.

## 6. Tautan Live Demo

- **Aplikasi Web (Streamlit Community Cloud)**: [https://uapsemester6ml-wbqjbkcappz6ftx9enjx6kn.streamlit.app/](https://uapsemester6ml-wbqjbkcappz6ftx9enjx6kn.streamlit.app/)
- **Repositori GitHub**: [https://github.com/Hiroyuuki01/UAP_Semester6_ML](https://github.com/Hiroyuuki01/UAP_Semester6_ML)

## 7. Struktur Repositori

```text
.
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── eda_categories.png
│   ├── eda_corr.png
│   ├── eda_distributions.png
│   ├── learning_curve.png
│   └── xgb_learning_curve.png
├── models/
│   ├── fnn_model.keras
│   ├── preprocessors.pkl
│   └── xgb_model.pkl
├── .gitignore
├── .python-version
├── Program.ipynb
├── README.md
├── app.py
└── requirements.txt
```
