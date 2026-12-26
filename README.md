# Prediksi Tarif Taksi NYC (XGBoost vs Feedforward Neural Network)

Proyek Ujian Akhir Praktikum (UAP) Pembelajaran Mesin untuk memprediksi total biaya perjalanan taksi kuning di New York City (`total_amount`) berdasarkan data perjalanan tabular skala besar menggunakan perbandingan algoritma **XGBoost Regressor** dan **Feedforward Neural Network (FNN)**.

## 1. Deskripsi Proyek

Estimasi biaya perjalanan taksi di wilayah perkotaan padat seperti New York City dipengaruhi oleh kombinasi jarak tempuh, durasi perjalanan, waktu sibuk, zona penjemputan dan tujuan, jenis tarif bandara/standar, hingga metode pembayaran. Proyek ini bertujuan untuk:
- Mengolah dan membersihkan lebih dari 3,7 juta baris rekaman perjalanan taksi menjadi dataset terstruktur yang siap dilatih.
- Membangun dan membandingkan performa dua model regresi pada data tabular, yaitu **XGBoost Regressor** dan **Feedforward Neural Network (FNN)**.
- Menyediakan aplikasi web interaktif berbasis **Streamlit** untuk simulasi prediksi tarif tunggal, penjelasan kontribusi fitur berbasis Explainable AI (TreeSHAP), prediksi massal melalui berkas CSV, serta visualisasi evaluasi model.

## 2. Sumber Dataset

- **Nama Dataset**: NYC TLC Trip Record Data - Yellow Taxi Trip Records (Januari 2026)
- **Sumber Resmi**: [New York City Taxi and Limousine Commission (TLC) Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- **Berkas Mentah**: `yellow_tripdata_2026-01.parquet` (3.724.889 baris, 20 kolom)
- **Dataset Setelah Pembersihan**: 2.496.797 baris dan 13 kolom (12 fitur input + 1 target `total_amount`), dibagi menjadi 80% data latih (1.997.437 baris) dan 20% data uji (499.360 baris).

### Daftar Fitur Input (12 Fitur)
1. `passenger_count`: Jumlah penumpang (1 - 6).
2. `trip_distance`: Jarak perjalanan dalam satuan mil.
3. `trip_duration_min`: Durasi perjalanan dalam menit (hasil selisih waktu dropoff dan pickup).
4. `pickup_hour`: Jam penjemputan (0 - 23).
5. `pickup_dayofweek`: Hari penjemputan (0 = Senin s.d. 6 = Minggu).
6. `is_weekend`: Indikator akhir pekan (1 = Sabtu/Minggu, 0 = Hari kerja).
7. `VendorID`: Penyedia sistem pencatatan taksi (1 = CMT, 2 = VeriFone/Curb).
8. `RatecodeID`: Kode skema tarif (1 = Standard, 2 = JFK, 3 = Newark, 4 = Nassau/Westchester, 5 = Negotiated, 6 = Group Ride).
9. `store_and_fwd_flag`: Status penyimpanan rekaman perjalanan sementara di memori kendaraan (`N` / `Y`).
10. `PULocationID`: ID zona penjemputan TLC (1 - 265).
11. `DOLocationID`: ID zona tujuan TLC (1 - 265).
12. `payment_type`: Metode pembayaran (1 = Credit Card, 2 = Cash, 3 = No Charge, 4 = Dispute).

## 3. Tahapan Instalasi dan Menjalankan Aplikasi

1. Kloning repositori ini:
   ```bash
   git clone https://github.com/Hiroyuuki01/UAP_Semester6_ML.git
   cd UAP_Semester6_ML
   ```

2. Buat virtual environment (opsional) dan instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi dashboard Streamlit:
   ```bash
   streamlit run app.py
   ```

## 4. Deskripsi Model

### Preprocessor (`models/preprocessors.pkl`)
- **Fitur Kategorikal**: Ditransformasikan menggunakan `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`.
- **Fitur Numerik**: Distandarisasi menggunakan `StandardScaler()`.

### Model 1: XGBoost Regressor (`models/xgb_model.pkl`)
- `n_estimators = 300`, `max_depth = 8`, `learning_rate = 0.05`
- `subsample = 0.8`, `colsample_bytree = 0.8`, `tree_method = "hist"`

### Model 2: Feedforward Neural Network (`models/fnn_model.keras`)
- Arsitektur Sequential:
  - `Input(12)`
  - `Dense(128, activation="relu")` -> `BatchNormalization()` -> `Dropout(0.2)`
  - `Dense(64, activation="relu")` -> `BatchNormalization()` -> `Dropout(0.2)`
  - `Dense(32, activation="relu")`
  - `Dense(1, activation="linear")`
- Optimizer `Adam(learning_rate=1e-3)`, fungsi loss `MSE`, dilatih dengan `batch_size = 2048` hingga 30 epoch menggunakan `EarlyStopping` dan `ReduceLROnPlateau`.

## 5. Hasil Evaluasi dan Analisis

Evaluasi dilakukan pada **499.360 sampel data uji** yang tidak pernah dilihat selama pelatihan:

| Model | RMSE ($) | MAE ($) | R2 Score |
| :--- | :---: | :---: | :---: |
| **XGBoost Regressor** | **3.71** | **1.68** | **0.9714** |
| **Feedforward Neural Network (FNN)** | 4.58 | 2.31 | 0.9563 |

### Analisis Performa
- **XGBoost Regressor** memberikan akurasi prediksi lebih tinggi dengan nilai R2 sebesar **0.9714** dan rata-rata kesalahan absolut (MAE) hanya **$1.68** (lebih rendah $0.63 dibandingkan FNN). Hal ini dikarenakan metode *gradient boosted decision trees* sangat efektif memetakan aturan pencabangan tegas pada fitur campuran numerik-kategorikal, seperti tarif tetap perjalanan Bandara JFK (`RatecodeID = 2`) dan kecenderungan penambahan tip otomatis pada transaksi kartu kredit (`payment_type = 1`).
- **Feedforward Neural Network (FNN)** tetap mencapai performa yang sangat kompetitif (R2 **0.9563**) dan konvergen secara stabil berkat penerapan `BatchNormalization`, `Dropout`, serta penyesuaian *learning rate* adaptif (`ReduceLROnPlateau`).

## 6. Tautan Live Demo

Aplikasi terhubung dan dipublikasikan melalui Streamlit Community Cloud:
- **Live Demo**: `https://share.streamlit.io/` *(sesuaikan dengan URL aplikasi setelah dihubungkan ke Streamlit Community Cloud)*

## 7. Struktur Repositori

```text
.
├── .streamlit/
│   └── config.toml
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
