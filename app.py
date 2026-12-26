from pathlib import Path
import io

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import xgboost as xgb


st.set_page_config(
    page_title="Dashboard Prediksi Tarif Taksi NYC",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

FEATURE_LABELS = {
    "passenger_count": "Jumlah Penumpang",
    "trip_distance": "Jarak Tempuh (mil)",
    "trip_duration_min": "Durasi Perjalanan (menit)",
    "pickup_hour": "Jam Penjemputan",
    "pickup_dayofweek": "Hari Penjemputan",
    "is_weekend": "Status Akhir Pekan",
    "VendorID": "Vendor Taksi",
    "RatecodeID": "Kode Tarif (Ratecode)",
    "store_and_fwd_flag": "Store and Forward Flag",
    "PULocationID": "Zona Penjemputan (PULocationID)",
    "DOLocationID": "Zona Tujuan (DOLocationID)",
    "payment_type": "Metode Pembayaran",
}

DAY_OPTIONS = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

VENDOR_OPTIONS = {
    1: "1 - Creative Mobile Technologies",
    2: "2 - VeriFone / Curb Mobility",
}

RATECODE_OPTIONS = {
    1: "1 - Standard Rate",
    2: "2 - JFK Airport",
    3: "3 - Newark Airport",
    4: "4 - Nassau / Westchester",
    5: "5 - Negotiated Fare",
    6: "6 - Group Ride",
}

PAYMENT_OPTIONS = {
    1: "1 - Credit Card",
    2: "2 - Cash",
    3: "3 - No Charge",
    4: "4 - Dispute",
}

POPULAR_ZONES = {
    161: "161 - Midtown Center (Manhattan)",
    237: "237 - Upper East Side South (Manhattan)",
    236: "236 - Upper East Side North (Manhattan)",
    162: "162 - Midtown East (Manhattan)",
    230: "230 - Times Sq / Theatre District (Manhattan)",
    186: "186 - Penn Station / Madison Sq West (Manhattan)",
    132: "132 - JFK Airport (Queens)",
    138: "138 - LaGuardia Airport (Queens)",
    142: "142 - Lincoln Square East (Manhattan)",
    239: "239 - Upper West Side South (Manhattan)",
    170: "170 - Murray Hill (Manhattan)",
    48: "48 - Clinton East (Manhattan)",
    79: "79 - East Village (Manhattan)",
    68: "68 - East Chelsea (Manhattan)",
    1: "1 - Newark Airport (EWR)",
}

PRESET_SCENARIOS = {
    "Manual (Sesuaikan Sendiri)": None,
    "Perjalanan Pendek Dalam Kota (Midtown ke Upper East Side)": {
        "passenger_count": 1,
        "trip_distance": 1.65,
        "trip_duration_min": 11.5,
        "pickup_hour": 14,
        "pickup_dayofweek": 2,
        "VendorID": 2,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
        "PULocationID": 161,
        "DOLocationID": 237,
        "payment_type": 1,
    },
    "Perjalanan Jam Sibuk Sore (Times Square ke East Village)": {
        "passenger_count": 2,
        "trip_distance": 3.40,
        "trip_duration_min": 24.0,
        "pickup_hour": 18,
        "pickup_dayofweek": 4,
        "VendorID": 2,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
        "PULocationID": 230,
        "DOLocationID": 79,
        "payment_type": 1,
    },
    "Perjalanan Bandara JFK (Midtown ke JFK Airport)": {
        "passenger_count": 2,
        "trip_distance": 17.80,
        "trip_duration_min": 52.0,
        "pickup_hour": 10,
        "pickup_dayofweek": 5,
        "VendorID": 2,
        "RatecodeID": 2,
        "store_and_fwd_flag": "N",
        "PULocationID": 161,
        "DOLocationID": 132,
        "payment_type": 1,
    },
}

MODEL_METRICS = pd.DataFrame(
    [
        {
            "Model": "XGBoost Regressor",
            "RMSE ($)": 3.7061,
            "MAE ($)": 1.6786,
            "R2 Score": 0.9714,
        },
        {
            "Model": "Feedforward Neural Network (FNN)",
            "RMSE ($)": 4.5805,
            "MAE ($)": 2.3051,
            "R2 Score": 0.9563,
        },
    ]
)

FNN_HISTORY = {
    "epoch": list(range(1, 30)),
    "train_loss": [
        152.1893, 43.6205, 38.1151, 35.4768, 33.1155, 31.1014, 29.5902, 28.4096,
        26.6177, 25.9956, 25.6664, 25.6903, 25.0474, 24.3770, 24.2508, 23.8337,
        23.8255, 23.6912, 23.7329, 23.4795, 23.5162, 23.4545, 23.4807, 23.3529,
        23.4254, 23.3285, 23.1626, 23.2320, 23.1848,
    ],
    "val_loss": [
        36.3529, 27.6201, 27.3329, 27.0267, 26.2387, 24.3490, 25.2828, 26.0611,
        24.2209, 25.1495, 23.2603, 23.8514, 23.3347, 23.4522, 23.8338, 22.2300,
        21.9604, 22.4791, 22.2891, 21.4546, 21.8144, 21.6187, 21.2792, 21.2326,
        21.4936, 21.3792, 21.4721, 21.3105, 21.4354,
    ],
}

XGB_VAL_CURVE = {
    "iteration": [0, 50, 100, 150, 200, 250, 299],
    "val_rmse": [20.8588, 4.4276, 3.8559, 3.7734, 3.7425, 3.7185, 3.7061],
}

DATASET_STATS = pd.DataFrame(
    [
        {"Fitur": "passenger_count", "Mean": 1.26, "Std": 0.66, "Min": 1.00, "25%": 1.00, "50%": 1.00, "75%": 1.00, "Max": 6.00},
        {"Fitur": "trip_distance", "Mean": 3.44, "Std": 4.57, "Min": 0.01, "25%": 0.99, "50%": 1.67, "75%": 3.31, "Max": 95.10},
        {"Fitur": "trip_duration_min", "Mean": 16.93, "Std": 15.04, "Min": 1.00, "25%": 7.55, "50%": 12.43, "75%": 20.65, "Max": 179.97},
        {"Fitur": "pickup_hour", "Mean": 14.37, "Std": 5.52, "Min": 0.00, "25%": 11.00, "50%": 15.00, "75%": 19.00, "Max": 23.00},
        {"Fitur": "pickup_dayofweek", "Mean": 3.06, "Std": 1.81, "Min": 0.00, "25%": 2.00, "50%": 3.00, "75%": 5.00, "Max": 6.00},
        {"Fitur": "is_weekend", "Mean": 0.26, "Std": 0.44, "Min": 0.00, "25%": 0.00, "50%": 0.00, "75%": 1.00, "Max": 1.00},
        {"Fitur": "total_amount", "Mean": 28.81, "Std": 21.88, "Min": 0.70, "25%": 16.38, "50%": 21.42, "75%": 30.80, "Max": 300.00},
    ]
)


@st.cache_resource(show_spinner="Memuat model dan preprocessor...")
def load_artifacts():
    preprocessors = joblib.load(MODELS_DIR / "preprocessors.pkl")
    xgb_model = joblib.load(MODELS_DIR / "xgb_model.pkl")
    fnn_model = tf.keras.models.load_model(MODELS_DIR / "fnn_model.keras", compile=False)
    return preprocessors, xgb_model, fnn_model


def preprocess_input(df_raw: pd.DataFrame, preprocessors: dict) -> pd.DataFrame:
    num_cols = preprocessors["num_cols"]
    cat_cols = preprocessors["cat_cols"]
    feature_cols = preprocessors["feature_cols"]
    scaler = preprocessors["scaler"]
    encoder = preprocessors["encoder"]

    df_proc = df_raw[feature_cols].copy()
    df_proc[cat_cols] = encoder.transform(df_proc[cat_cols].astype(str)).astype("float32")
    df_proc[num_cols] = scaler.transform(df_proc[num_cols]).astype("float32")
    return df_proc[feature_cols]


def compute_xgb_shap(xgb_model, X_proc: pd.DataFrame):
    booster = xgb_model.get_booster()
    try:
        dmat = xgb.DMatrix(X_proc, feature_names=list(X_proc.columns))
        contribs = booster.predict(dmat, pred_contribs=True)
    except Exception:
        dmat = xgb.DMatrix(X_proc.values)
        contribs = booster.predict(dmat, pred_contribs=True)
    shap_values = contribs[0, :-1]
    base_value = float(contribs[0, -1])
    return shap_values, base_value


def select_zone_input(label_prefix: str, default_id: int, key_prefix: str) -> int:
    mode = st.radio(
        f"Mode Input {label_prefix}",
        options=["Daftar Zona Populer", "Input ID Manual (1-265)"],
        horizontal=True,
        key=f"{key_prefix}_mode",
    )
    if mode == "Daftar Zona Populer":
        zone_keys = list(POPULAR_ZONES.keys())
        default_idx = zone_keys.index(default_id) if default_id in zone_keys else 0
        selected = st.selectbox(
            label_prefix,
            options=zone_keys,
            index=default_idx,
            format_func=lambda x: POPULAR_ZONES[x],
            key=f"{key_prefix}_select",
        )
        return int(selected)
    return int(
        st.number_input(
            f"{label_prefix} (ID 1 - 265)",
            min_value=1,
            max_value=265,
            value=int(default_id),
            step=1,
            key=f"{key_prefix}_manual",
        )
    )


preprocessors, xgb_model, fnn_model = load_artifacts()
feature_cols = preprocessors["feature_cols"]

with st.sidebar:
    st.subheader("Pengaturan Dashboard")
    selected_model_mode = st.selectbox(
        "Mode Prediksi Model",
        options=[
            "Perbandingan Kedua Model",
            "XGBoost Regressor",
            "Feedforward Neural Network (FNN)",
        ],
    )
    st.divider()
    st.markdown("**Ringkasan Proyek**")
    st.caption(
        "Estimasi total tarif perjalanan taksi kuning New York City (total_amount) "
        "menggunakan perbandingan model XGBoost Regressor dan Feedforward Neural Network."
    )
    st.markdown("**Spesifikasi Dataset**")
    st.text("Sumber   : NYC TLC (Jan 2026)")
    st.text("Data Awal: 3.724.889 baris")
    st.text("Data Bersih: 2.496.797 baris")
    st.text("Jumlah Fitur: 12 fitur input")
    st.text("Target   : total_amount (USD)")

st.title("Dashboard Prediksi Tarif Taksi NYC")
st.caption(
    "Ujian Akhir Praktikum Pembelajaran Mesin | Perbandingan Model XGBoost Regressor dan Feedforward Neural Network (FNN)"
)

tab_pred, tab_batch, tab_eval, tab_info = st.tabs(
    [
        "Prediksi Tarif",
        "Prediksi Batch (CSV)",
        "Evaluasi dan Perbandingan Model",
        "Informasi Dataset dan Arsitektur",
    ]
)

with tab_pred:
    st.subheader("Simulasi Prediksi Tarif Perjalanan")

    preset_name = st.selectbox(
        "Contoh Skenario Perjalanan",
        options=list(PRESET_SCENARIOS.keys()),
    )
    preset = PRESET_SCENARIOS[preset_name] or {
        "passenger_count": 1,
        "trip_distance": 2.50,
        "trip_duration_min": 14.0,
        "pickup_hour": 14,
        "pickup_dayofweek": 2,
        "VendorID": 2,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
        "PULocationID": 161,
        "DOLocationID": 237,
        "payment_type": 1,
    }

    preset_idx = list(PRESET_SCENARIOS.keys()).index(preset_name)
    col_loc1, col_loc2 = st.columns(2)
    with col_loc1:
        pu_location_id = select_zone_input("Zona Penjemputan", preset["PULocationID"], f"pu_{preset_idx}")
    with col_loc2:
        do_location_id = select_zone_input("Zona Tujuan", preset["DOLocationID"], f"do_{preset_idx}")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Parameter Perjalanan**")
            trip_distance = st.number_input(
                "Jarak Tempuh (mil)",
                min_value=0.01,
                max_value=100.0,
                value=float(preset["trip_distance"]),
                step=0.10,
                format="%.2f",
            )
            trip_duration_min = st.number_input(
                "Durasi Perjalanan (menit)",
                min_value=1.0,
                max_value=180.0,
                value=float(preset["trip_duration_min"]),
                step=0.5,
                format="%.1f",
            )
            passenger_count = st.number_input(
                "Jumlah Penumpang",
                min_value=1,
                max_value=6,
                value=int(preset["passenger_count"]),
                step=1,
            )

        with c2:
            st.markdown("**Waktu Penjemputan**")
            pickup_dayofweek = st.selectbox(
                "Hari Penjemputan",
                options=list(DAY_OPTIONS.keys()),
                index=int(preset["pickup_dayofweek"]),
                format_func=lambda x: DAY_OPTIONS[x],
            )
            pickup_hour = st.slider(
                "Jam Penjemputan (0 - 23)",
                min_value=0,
                max_value=23,
                value=int(preset["pickup_hour"]),
            )
            is_weekend = 1 if pickup_dayofweek in (5, 6) else 0
            st.text(f"Status Akhir Pekan: {'Ya (1)' if is_weekend == 1 else 'Tidak (0)'}")

        with c3:
            st.markdown("**Kategori Layanan dan Pembayaran**")
            ratecode_keys = list(RATECODE_OPTIONS.keys())
            ratecode_id = st.selectbox(
                "Kode Tarif (RatecodeID)",
                options=ratecode_keys,
                index=ratecode_keys.index(preset["RatecodeID"]),
                format_func=lambda x: RATECODE_OPTIONS[x],
            )
            payment_keys = list(PAYMENT_OPTIONS.keys())
            payment_type = st.selectbox(
                "Metode Pembayaran",
                options=payment_keys,
                index=payment_keys.index(preset["payment_type"]),
                format_func=lambda x: PAYMENT_OPTIONS[x],
            )
            vendor_keys = list(VENDOR_OPTIONS.keys())
            vendor_id = st.selectbox(
                "Vendor Taksi",
                options=vendor_keys,
                index=vendor_keys.index(preset["VendorID"]),
                format_func=lambda x: VENDOR_OPTIONS[x],
            )
            store_and_fwd_flag = st.selectbox(
                "Store and Forward Flag",
                options=["N", "Y"],
                index=0 if preset["store_and_fwd_flag"] == "N" else 1,
            )

        submitted = st.form_submit_button("Hitung Prediksi Tarif", use_container_width=True)

    if submitted:
        is_weekend_val = 1 if pickup_dayofweek in (5, 6) else 0
        raw_row = pd.DataFrame(
            [
                {
                    "passenger_count": int(passenger_count),
                    "trip_distance": float(trip_distance),
                    "trip_duration_min": float(trip_duration_min),
                    "pickup_hour": int(pickup_hour),
                    "pickup_dayofweek": int(pickup_dayofweek),
                    "is_weekend": int(is_weekend_val),
                    "VendorID": int(vendor_id),
                    "RatecodeID": int(ratecode_id),
                    "store_and_fwd_flag": str(store_and_fwd_flag),
                    "PULocationID": int(pu_location_id),
                    "DOLocationID": int(do_location_id),
                    "payment_type": int(payment_type),
                }
            ]
        )

        X_proc = preprocess_input(raw_row, preprocessors)
        pred_xgb = float(np.maximum(0.0, xgb_model.predict(X_proc)[0]))
        pred_fnn = float(np.maximum(0.0, fnn_model.predict(X_proc.values, verbose=0).ravel()[0]))
        pred_avg = (pred_xgb + pred_fnn) / 2.0
        diff_val = abs(pred_xgb - pred_fnn)

        st.divider()
        st.subheader("Hasil Prediksi")

        if selected_model_mode == "XGBoost Regressor":
            m1, m2, m3 = st.columns(3)
            m1.metric("Prediksi XGBoost Regressor", f"${pred_xgb:.2f}")
            m2.metric("Estimasi Biaya per Mil", f"${pred_xgb / max(trip_distance, 0.01):.2f} / mil")
            m3.metric("Estimasi Kecepatan Rata-rata", f"{(trip_distance / (trip_duration_min / 60.0)):.1f} mph")
        elif selected_model_mode == "Feedforward Neural Network (FNN)":
            m1, m2, m3 = st.columns(3)
            m1.metric("Prediksi Feedforward Neural Network", f"${pred_fnn:.2f}")
            m2.metric("Estimasi Biaya per Mil", f"${pred_fnn / max(trip_distance, 0.01):.2f} / mil")
            m3.metric("Estimasi Kecepatan Rata-rata", f"{(trip_distance / (trip_duration_min / 60.0)):.1f} mph")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("XGBoost Regressor", f"${pred_xgb:.2f}")
            m2.metric("Feedforward Neural Network", f"${pred_fnn:.2f}")
            m3.metric("Rata-rata Ensemble", f"${pred_avg:.2f}")
            m4.metric("Selisih Kedua Model", f"${diff_val:.2f}")

        st.subheader("Penjelasan Prediksi Model (TreeSHAP Feature Contribution)")
        st.caption(
            "Analisis Explainable AI (XAI) menggunakan nilai kontribusi SHAP dari model XGBoost. "
            "Nilai positif meningkatkan estimasi tarif dari rata-rata dasar (base value), sedangkan nilai negatif menurunkannya."
        )

        shap_vals, base_val = compute_xgb_shap(xgb_model, X_proc)
        shap_df = pd.DataFrame(
            {
                "Fitur": [FEATURE_LABELS.get(col, col) for col in feature_cols],
                "Kode Fitur": feature_cols,
                "Nilai Input": [raw_row.iloc[0][col] for col in feature_cols],
                "Kontribusi SHAP ($)": shap_vals,
            }
        )
        shap_df["Abs"] = shap_df["Kontribusi SHAP ($)"].abs()
        shap_df = shap_df.sort_values("Abs", ascending=True).drop(columns=["Abs"])

        col_chart, col_table = st.columns([3, 2])
        with col_chart:
            fig_shap, ax_shap = plt.subplots(figsize=(8, 4.8))
            colors = ["#1f2937" if v >= 0 else "#9ca3af" for v in shap_df["Kontribusi SHAP ($)"]]
            ax_shap.barh(shap_df["Fitur"], shap_df["Kontribusi SHAP ($)"], color=colors)
            ax_shap.axvline(0, color="#374151", linewidth=0.9)
            ax_shap.set_xlabel("Kontribusi terhadap Prediksi Tarif ($)")
            ax_shap.set_title(f"Kontribusi Fitur pada Prediksi (Base Value: ${base_val:.2f})")
            ax_shap.grid(axis="x", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_shap)
            plt.close(fig_shap)

        with col_table:
            display_shap = shap_df.sort_values("Kontribusi SHAP ($)", key=lambda s: s.abs(), ascending=False).copy()
            display_shap["Kontribusi SHAP ($)"] = display_shap["Kontribusi SHAP ($)"].map(lambda v: f"{v:+.2f}")
            st.dataframe(
                display_shap[["Fitur", "Nilai Input", "Kontribusi SHAP ($)"]],
                use_container_width=True,
                hide_index=True,
            )

with tab_batch:
    st.subheader("Prediksi Massal Melalui Berkas CSV")
    st.write(
        "Unggah berkas CSV yang memiliki 12 kolom fitur input untuk menjalankan prediksi secara sekaligus "
        "menggunakan model XGBoost Regressor dan Feedforward Neural Network."
    )

    sample_batch = pd.DataFrame(
        [
            {
                "passenger_count": 1,
                "trip_distance": 1.50,
                "trip_duration_min": 9.5,
                "pickup_hour": 9,
                "pickup_dayofweek": 1,
                "is_weekend": 0,
                "VendorID": 2,
                "RatecodeID": 1,
                "store_and_fwd_flag": "N",
                "PULocationID": 161,
                "DOLocationID": 237,
                "payment_type": 1,
            },
            {
                "passenger_count": 2,
                "trip_distance": 5.40,
                "trip_duration_min": 28.0,
                "pickup_hour": 18,
                "pickup_dayofweek": 4,
                "is_weekend": 0,
                "VendorID": 2,
                "RatecodeID": 1,
                "store_and_fwd_flag": "N",
                "PULocationID": 230,
                "DOLocationID": 79,
                "payment_type": 1,
            },
            {
                "passenger_count": 3,
                "trip_distance": 18.20,
                "trip_duration_min": 50.0,
                "pickup_hour": 11,
                "pickup_dayofweek": 6,
                "is_weekend": 1,
                "VendorID": 1,
                "RatecodeID": 2,
                "store_and_fwd_flag": "N",
                "PULocationID": 162,
                "DOLocationID": 132,
                "payment_type": 1,
            },
        ]
    )

    st.download_button(
        label="Unduh Contoh Template CSV",
        data=sample_batch.to_csv(index=False).encode("utf-8"),
        file_name="template_prediksi_taksi.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Pilih berkas CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            missing_cols = [c for c in feature_cols if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Kolom berikut tidak ditemukan pada berkas CSV: {', '.join(missing_cols)}")
            else:
                X_batch_proc = preprocess_input(batch_df, preprocessors)
                batch_result = batch_df.copy()
                batch_result["pred_xgboost_usd"] = np.round(
                    np.maximum(0.0, xgb_model.predict(X_batch_proc)), 2
                )
                batch_result["pred_fnn_usd"] = np.round(
                    np.maximum(0.0, fnn_model.predict(X_batch_proc.values, verbose=0).ravel()), 2
                )
                batch_result["pred_ensemble_usd"] = np.round(
                    (batch_result["pred_xgboost_usd"] + batch_result["pred_fnn_usd"]) / 2.0, 2
                )

                st.write(f"Berhasil memproses {len(batch_result)} baris data.")
                st.dataframe(batch_result, use_container_width=True)

                csv_buffer = io.StringIO()
                batch_result.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="Unduh Hasil Prediksi CSV",
                    data=csv_buffer.getvalue().encode("utf-8"),
                    file_name="hasil_prediksi_taksi.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Gagal memproses berkas CSV: {exc}")

with tab_eval:
    st.subheader("Perbandingan Metrik Evaluasi pada Data Uji (499.360 Sampel)")

    k1, k2, k3 = st.columns(3)
    k1.metric("Model Terbaik", "XGBoost Regressor", "R2: 0.9714")
    k2.metric("Selisih RMSE (XGB vs FNN)", "-$0.87", "Lebih rendah lebih baik")
    k3.metric("Selisih MAE (XGB vs FNN)", "-$0.63", "Lebih rendah lebih baik")

    st.dataframe(MODEL_METRICS, use_container_width=True, hide_index=True)

    chart_c1, chart_c2 = st.columns(2)

    with chart_c1:
        fig_comp, ax_comp = plt.subplots(figsize=(6.5, 4.2))
        x_idx = np.arange(len(MODEL_METRICS["Model"]))
        width = 0.34
        ax_comp.bar(x_idx - width / 2, MODEL_METRICS["RMSE ($)"], width, label="RMSE ($)", color="#1f2937")
        ax_comp.bar(x_idx + width / 2, MODEL_METRICS["MAE ($)"], width, label="MAE ($)", color="#9ca3af")
        ax_comp.set_xticks(x_idx)
        ax_comp.set_xticklabels(["XGBoost", "FNN"])
        ax_comp.set_ylabel("Nilai Error ($)")
        ax_comp.set_title("Perbandingan RMSE dan MAE")
        ax_comp.legend()
        ax_comp.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_comp)
        plt.close(fig_comp)

    with chart_c2:
        fig_lc, ax_lc = plt.subplots(figsize=(6.5, 4.2))
        ax_lc.plot(FNN_HISTORY["epoch"], FNN_HISTORY["train_loss"], label="Train Loss (MSE)", color="#1f2937", linewidth=1.8)
        ax_lc.plot(FNN_HISTORY["epoch"], FNN_HISTORY["val_loss"], label="Validation Loss (MSE)", color="#6b7280", linestyle="--", linewidth=1.8)
        ax_lc.set_xlabel("Epoch")
        ax_lc.set_ylabel("MSE Loss")
        ax_lc.set_title("Learning Curve Feedforward Neural Network")
        ax_lc.legend()
        ax_lc.grid( linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_lc)
        plt.close(fig_lc)

    chart_c3, chart_c4 = st.columns(2)

    with chart_c3:
        importances = xgb_model.feature_importances_
        imp_df = pd.DataFrame(
            {
                "Fitur": [FEATURE_LABELS.get(c, c) for c in feature_cols],
                "Importance": importances,
            }
        ).sort_values("Importance", ascending=True)

        fig_imp, ax_imp = plt.subplots(figsize=(6.5, 4.5))
        ax_imp.barh(imp_df["Fitur"], imp_df["Importance"], color="#374151")
        ax_imp.set_xlabel("Relative Importance (Gain)")
        ax_imp.set_title("Tingkat Kepentingan Fitur Global (XGBoost)")
        ax_imp.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)

    with chart_c4:
        fig_xgb, ax_xgb = plt.subplots(figsize=(6.5, 4.5))
        ax_xgb.plot(XGB_VAL_CURVE["iteration"], XGB_VAL_CURVE["val_rmse"], marker="o", color="#1f2937", linewidth=1.8)
        ax_xgb.set_xlabel("Boosting Iteration")
        ax_xgb.set_ylabel("Validation RMSE ($)")
        ax_xgb.set_title("Penurunan Validation RMSE pada XGBoost")
        ax_xgb.grid(linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_xgb)
        plt.close(fig_xgb)

    st.subheader("Analisis Perbandingan Model")
    st.markdown(
        """
1. **Keunggulan XGBoost pada Data Tabular**: XGBoost Regressor menghasilkan nilai R2 sebesar **0.9714** dengan MAE **$1.68** dan RMSE **$3.71**, mengungguli Feedforward Neural Network (R2 **0.9563**, MAE **$2.31**, RMSE **$4.58**). Arsitektur berbasis pohon keputusan (gradient boosted trees) mampu menangkap batas keputusan non-linear dan aturan tarif diskrit (seperti tarif tetap Bandara JFK pada `RatecodeID = 2` serta perbedaan tip pada `payment_type = 1` vs `2`) secara lebih tajam dibandingkan jaringan saraf padat.
2. **Stabilitas Pelatihan FNN**: Berdasarkan grafik learning curve, loss validasi FNN turun secara konsisten dari **36.35** pada epoch pertama hingga mencapai titik optimal **21.23** pada epoch ke-24 berkat kombinasi Batch Normalization, Dropout (0.2), ReduceLROnPlateau, dan EarlyStopping tanpa mengalami overfitting.
3. **Faktor Penentu Tarif**: Fitur jarak tempuh (`trip_distance`), kode tarif (`RatecodeID`), durasi perjalanan (`trip_duration_min`), metode pembayaran (`payment_type`), serta pasangan lokasi penjemputan-tujuan menjadi kontributor terbesar dalam menentukan `total_amount`.
"""
    )

with tab_info:
    st.subheader("Deskripsi Dataset dan Tahapan Preprocessing")
    st.write(
        "Dataset berasal dari rekaman resmi New York City Taxi and Limousine Commission (NYC TLC) "
        "Yellow Taxi Trip Records periode Januari 2026 (`yellow_tripdata_2026-01.parquet`)."
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Baris Data Mentah", "3.724.889")
    d2.metric("Baris Setelah Cleaning", "2.496.797")
    d3.metric("Data Latih (80%)", "1.997.437")
    d4.metric("Data Uji (20%)", "499.360")

    st.markdown("**Statistik Deskriptif Dataset Bersih**")
    st.dataframe(DATASET_STATS, use_container_width=True, hide_index=True)

    col_arch1, col_arch2 = st.columns(2)
    with col_arch1:
        st.markdown("**Konfigurasi XGBoost Regressor**")
        xgb_spec = pd.DataFrame(
            [
                {"Parameter": "n_estimators", "Nilai": "300"},
                {"Parameter": "max_depth", "Nilai": "8"},
                {"Parameter": "learning_rate", "Nilai": "0.05"},
                {"Parameter": "subsample", "Nilai": "0.8"},
                {"Parameter": "colsample_bytree", "Nilai": "0.8"},
                {"Parameter": "tree_method", "Nilai": "hist"},
            ]
        )
        st.dataframe(xgb_spec, use_container_width=True, hide_index=True)

    with col_arch2:
        st.markdown("**Arsitektur Feedforward Neural Network (FNN)**")
        fnn_spec = pd.DataFrame(
            [
                {"Layer": "Input Layer", "Konfigurasi": "12 fitur numerik & kategorikal terproses"},
                {"Layer": "Hidden Layer 1", "Konfigurasi": "Dense(128, ReLU) + BatchNorm + Dropout(0.2)"},
                {"Layer": "Hidden Layer 2", "Konfigurasi": "Dense(64, ReLU) + BatchNorm + Dropout(0.2)"},
                {"Layer": "Hidden Layer 3", "Konfigurasi": "Dense(32, ReLU)"},
                {"Layer": "Output Layer", "Konfigurasi": "Dense(1, Linear)"},
                {"Layer": "Optimizer & Callbacks", "Konfigurasi": "Adam (lr=1e-3), EarlyStopping, ReduceLROnPlateau"},
            ]
        )
        st.dataframe(fnn_spec, use_container_width=True, hide_index=True)

    st.markdown("**Aturan Pembersihan Data dan Rekayasa Fitur**")
    st.markdown(
        """
- Ekstraksi fitur waktu dari timestamp penjemputan dan pengantaran: `trip_duration_min`, `pickup_hour` (0-23), `pickup_dayofweek` (0-6), dan `is_weekend` (0/1).
- Penghapusan baris dengan nilai kosong pada 12 fitur utama dan target.
- Penyaringan anomali data: `0 < trip_distance <= 100` mil, `1 <= trip_duration_min <= 180` menit, `0 < total_amount <= 300` USD, dan `1 <= passenger_count <= 6`.
- Transformasi fitur kategorikal menggunakan `OrdinalEncoder` (dengan penanganan nilai baru `unknown_value = -1`) dan standarisasi fitur numerik menggunakan `StandardScaler`.
"""
    )
