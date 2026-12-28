from pathlib import Path
import tempfile
import zipfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import xgboost as xgb

try:
    import shap
    HAS_SHAP = True
except Exception:
    shap = None
    HAS_SHAP = False

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:
    go = None
    HAS_PLOTLY = False


st.set_page_config(
    page_title="NYC Yellow Taxi Fare Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

XGB_MAE = 1.68
XGB_RMSE = 3.71
XGB_R2 = 0.9714

FNN_MAE = 2.31
FNN_RMSE = 4.58
FNN_R2 = 0.9563

INT_CAT_COLS = {"VendorID", "RatecodeID", "PULocationID", "DOLocationID", "payment_type"}

FEATURE_LABELS = {
    "passenger_count": "Jumlah Penumpang",
    "trip_distance": "Jarak Tempuh (mil)",
    "trip_duration_min": "Durasi Perjalanan (menit)",
    "pickup_hour": "Jam Penjemputan",
    "pickup_dayofweek": "Hari Penjemputan",
    "is_weekend": " Akhir Pekan (is_weekend)".strip(),
    "VendorID": "Vendor Taksi (VendorID)",
    "RatecodeID": "Skema Tarif (RatecodeID)",
    "store_and_fwd_flag": "Store & Forward Flag",
    "PULocationID": "Zona Penjemputan (PULocationID)",
    "DOLocationID": "Zona Tujuan (DOLocationID)",
    "payment_type": "Metode Pembayaran",
}

DAY_NAMES = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

PAYMENT_LABELS = {
    1: "1: Credit Card",
    2: "2: Cash",
    3: "3: No Charge",
    4: "4: Dispute",
}

RATECODE_LABELS = {
    1: "1: Standard Rate",
    2: "2: JFK Airport",
    3: "3: Newark",
    4: "4: Nassau/Westchester",
    5: "5: Negotiated Fare",
    6: "6: Group Ride",
}

VENDOR_LABELS = {
    1: "1: Creative Mobile Technologies",
    2: "2: VeriFone Inc.",
}

STORE_FWD_LABELS = {
    "N": "N: Tidak",
    "Y": "Y: Ya",
}

KNOWN_ZONES = {
    1: "Newark Airport (EWR)",
    48: "Clinton East",
    68: "East Chelsea",
    79: "East Village",
    132: "JFK Airport",
    138: "LaGuardia Airport",
    142: "Lincoln Square East",
    161: "Midtown Center",
    162: "Midtown East",
    170: "Murray Hill",
    186: "Penn Station / Madison Sq West",
    230: "Times Sq / Theatre District",
    236: "Upper East Side North",
    237: "Upper East Side South",
    239: "Upper West Side South",
}

ZONE_HELP_TEXT = (
    "Contoh ID zona populer NYC TLC: "
    "132 = JFK Airport, 138 = LaGuardia Airport, 161 = Midtown Center, "
    "162 = Midtown East, 186 = Penn Station, 230 = Times Square, "
    "237 = Upper East Side South, 79 = East Village."
)

PRESETS = {
    "manhattan_short": {
        "label": "Rute Singkat Manhattan",
        "desc": "2.5 mil | 12 menit | Rabu 14:00 | Standard Rate | Credit Card",
        "values": {
            "inp_trip_distance": 2.5,
            "inp_trip_duration_min": 12.0,
            "inp_passenger_count": 1,
            "inp_pickup_hour": 14,
            "inp_pickup_dayofweek": 2,
            "inp_ratecode_id": 1,
            "inp_payment_type": 1,
            "inp_vendor_id": 2,
            "inp_store_and_fwd_flag": "N",
            "inp_pu_location_id": 161,
            "inp_do_location_id": 237,
        },
    },
    "jfk_flat": {
        "label": "Bandara JFK Flat-Rate",
        "desc": "18.0 mil | 45 menit | Jumat 17:00 | Ratecode JFK | Credit Card",
        "values": {
            "inp_trip_distance": 18.0,
            "inp_trip_duration_min": 45.0,
            "inp_passenger_count": 2,
            "inp_pickup_hour": 17,
            "inp_pickup_dayofweek": 4,
            "inp_ratecode_id": 2,
            "inp_payment_type": 1,
            "inp_vendor_id": 2,
            "inp_store_and_fwd_flag": "N",
            "inp_pu_location_id": 132,
            "inp_do_location_id": 161,
        },
    },
    "weekend_night": {
        "label": "Perjalanan Malam Akhir Pekan",
        "desc": "6.0 mil | 18 menit | Sabtu 23:00 | Standard Rate | Cash",
        "values": {
            "inp_trip_distance": 6.0,
            "inp_trip_duration_min": 18.0,
            "inp_passenger_count": 2,
            "inp_pickup_hour": 23,
            "inp_pickup_dayofweek": 5,
            "inp_ratecode_id": 1,
            "inp_payment_type": 2,
            "inp_vendor_id": 2,
            "inp_store_and_fwd_flag": "N",
            "inp_pu_location_id": 79,
            "inp_do_location_id": 230,
        },
    },
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .hero-banner {
            background-color: #0f172a;
            color: #f8fafc;
            padding: 1.35rem 1.6rem;
            border-radius: 10px;
            border-left: 6px solid #f59e0b;
            margin-bottom: 1.2rem;
        }
        .hero-banner h1 {
            color: #f8fafc;
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            padding: 0;
        }
        .hero-banner p {
            color: #cbd5e1;
            font-size: 0.95rem;
            margin: 0;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-top: 3px solid #f59e0b;
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }
        .range-card {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-top: 0.5rem;
        }
        .range-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.25rem;
        }
        .range-value {
            font-size: 1.05rem;
            font-weight: 600;
            color: #0f172a;
        }
        .analysis-box {
            background-color: #fffbeb;
            border: 1px solid #fde68a;
            border-left: 5px solid #d97706;
            border-radius: 8px;
            padding: 1.1rem 1.25rem;
            color: #1e293b;
            margin: 0.75rem 0 1.25rem 0;
            line-height: 1.6;
        }
        .status-badge {
            display: inline-block;
            background-color: #fef3c7;
            color: #92400e;
            border: 1px solid #fcd34d;
            border-radius: 4px;
            padding: 0.15rem 0.5rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 0.2rem;
        }
        div[data-testid="stFormSubmitButton"] > button {
            background-color: #d97706;
            color: #ffffff;
            font-weight: 600;
            border: none;
            border-radius: 6px;
            padding: 0.6rem 1.2rem;
        }
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #b45309;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_fallback_fnn(input_dim: int = 12) -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )


def _load_fnn_safely(keras_path: Path, input_dim: int) -> tf.keras.Model:
    try:
        return tf.keras.models.load_model(keras_path, compile=False)
    except Exception:
        model = _build_fallback_fnn(input_dim=input_dim)
        with zipfile.ZipFile(keras_path, "r") as zf:
            with tempfile.TemporaryDirectory() as tmpdir:
                weights_path = Path(tmpdir) / "model.weights.h5"
                weights_path.write_bytes(zf.read("model.weights.h5"))
                model.load_weights(weights_path)
        return model


@st.cache_resource(show_spinner="Memuat artefak model dan explainer...")
def load_resources():
    preprocessors = joblib.load(MODELS_DIR / "preprocessors.pkl")
    xgb_model = joblib.load(MODELS_DIR / "xgb_model.pkl")
    input_dim = len(preprocessors["feature_cols"])
    fnn_model = _load_fnn_safely(MODELS_DIR / "fnn_model.keras", input_dim=input_dim)

    explainer = None
    explainer_backend = "XGBoost Native TreeSHAP"
    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(xgb_model)
            explainer_backend = "shap.TreeExplainer"
        except Exception:
            explainer = None
            explainer_backend = "XGBoost Native TreeSHAP"

    return preprocessors, xgb_model, fnn_model, explainer, explainer_backend


def preprocess_input(raw_input, preprocessors: dict) -> pd.DataFrame:
    """
    Menyusun DataFrame dengan urutan pasti `feature_cols`, memastikan fitur kategorikal
    bertipe integer dikonversi ke string bilangan bulat (misal "1", "132", bukan "1.0"),
    serta menerapkan OrdinalEncoder dan StandardScaler ber-dtype float32.
    """
    feature_cols = preprocessors["feature_cols"]
    num_cols = preprocessors["num_cols"]
    cat_cols = preprocessors["cat_cols"]
    scaler = preprocessors["scaler"]
    encoder = preprocessors["encoder"]

    if isinstance(raw_input, dict):
        df = pd.DataFrame([raw_input])
    elif isinstance(raw_input, list):
        df = pd.DataFrame(raw_input)
    elif isinstance(raw_input, pd.DataFrame):
        df = raw_input.copy()
    else:
        raise TypeError("raw_input harus berupa dict, list of dict, atau pandas.DataFrame")

    df = df[feature_cols].copy()

    for col in cat_cols:
        if col in INT_CAT_COLS:
            df[col] = pd.to_numeric(df[col], errors="raise").round().astype("int64").astype(str)
        else:
            df[col] = df[col].astype(str).str.strip().str.upper()

    df[cat_cols] = encoder.transform(df[cat_cols].astype(str)).astype("float32")
    df[num_cols] = scaler.transform(df[num_cols].astype("float32")).astype("float32")
    return df[feature_cols].astype("float32")


def predict_both_models(X_proc: pd.DataFrame, xgb_model, fnn_model) -> tuple[np.ndarray, np.ndarray]:
    xgb_preds = np.maximum(0.0, xgb_model.predict(X_proc).astype("float64"))
    fnn_preds = np.maximum(0.0, fnn_model.predict(X_proc.values, verbose=0).ravel().astype("float64"))
    return xgb_preds, fnn_preds


def compute_local_shap(X_proc: pd.DataFrame, xgb_model, explainer) -> tuple[np.ndarray, float]:
    if explainer is not None:
        try:
            explanation = explainer(X_proc)
            vals = np.asarray(explanation.values[0], dtype="float64")
            base = explanation.base_values
            base_scalar = float(np.asarray(base).ravel()[0])
            return vals, base_scalar
        except Exception:
            pass

    booster = xgb_model.get_booster()
    try:
        dmat = xgb.DMatrix(X_proc, feature_names=list(X_proc.columns))
        contribs = booster.predict(dmat, pred_contribs=True)
    except Exception:
        dmat = xgb.DMatrix(X_proc.values)
        contribs = booster.predict(dmat, pred_contribs=True)
    return contribs[0, :-1].astype("float64"), float(contribs[0, -1])


def _state_to_raw_dict(state_vals: dict) -> dict:
    day = int(state_vals["inp_pickup_dayofweek"])
    return {
        "passenger_count": int(state_vals["inp_passenger_count"]),
        "trip_distance": float(state_vals["inp_trip_distance"]),
        "trip_duration_min": float(state_vals["inp_trip_duration_min"]),
        "pickup_hour": int(state_vals["inp_pickup_hour"]),
        "pickup_dayofweek": day,
        "is_weekend": 1 if day >= 5 else 0,
        "VendorID": int(state_vals["inp_vendor_id"]),
        "RatecodeID": int(state_vals["inp_ratecode_id"]),
        "store_and_fwd_flag": str(state_vals["inp_store_and_fwd_flag"]),
        "PULocationID": int(state_vals["inp_pu_location_id"]),
        "DOLocationID": int(state_vals["inp_do_location_id"]),
        "payment_type": int(state_vals["inp_payment_type"]),
    }


def init_session_defaults() -> None:
    defaults = PRESETS["manhattan_short"]["values"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "active_raw_input" not in st.session_state:
        st.session_state["active_raw_input"] = _state_to_raw_dict(defaults)
    if "prediction_source" not in st.session_state:
        st.session_state["prediction_source"] = f"Skenario Preset: {PRESETS['manhattan_short']['label']}"


def apply_preset(preset_key: str) -> None:
    vals = PRESETS[preset_key]["values"]
    for key, val in vals.items():
        st.session_state[key] = val
    st.session_state["active_raw_input"] = _state_to_raw_dict(vals)
    st.session_state["prediction_source"] = f"Skenario Preset: {PRESETS[preset_key]['label']}"


def format_zone_caption(zone_id: int) -> str:
    zone_name = KNOWN_ZONES.get(int(zone_id))
    if zone_name:
        return f"Zona dikenali: {zone_id} - {zone_name}"
    return f"Zona ID TLC: {zone_id}"


inject_custom_css()
init_session_defaults()
preprocessors, xgb_model, fnn_model, shap_explainer, explainer_backend = load_resources()
feature_cols = preprocessors["feature_cols"]

with st.sidebar:
    st.markdown("### NYC Taxi Fare Predictor")
    st.caption(
        "Aplikasi web kecerdasan buatan untuk estimasi total tarif perjalanan "
        "taksi kuning New York City (total_amount) berbasis pembelajaran mesin dan deep learning."
    )
    st.divider()

    st.markdown("**Status Artefak Aktif**")
    st.markdown('<span class="status-badge">Preprocessor: Siap (12 Fitur)</span>', unsafe_allow_html=True)
    st.markdown('<span class="status-badge">XGBoost Regressor: Aktif</span>', unsafe_allow_html=True)
    st.markdown('<span class="status-badge">Feedforward NN (Keras): Aktif</span>', unsafe_allow_html=True)
    st.markdown(f'<span class="status-badge">XAI: {explainer_backend}</span>', unsafe_allow_html=True)

    st.divider()
    st.markdown("**Ringkasan Model**")
    st.markdown(
        "- **XGBoost Regressor**: Ensemble pohon keputusan (*gradient boosted trees*, 300 pohon, `max_depth=8`). "
        "Unggul menangkap batas tarif diskrit dan interaksi lokasi.\n"
        "- **Feedforward Neural Network**: Jaringan saraf 4 lapis Dense (`128-64-32-1`) dengan "
        "`BatchNormalization` dan `Dropout(0.2)`."
    )

    st.divider()
    st.markdown("**Cakupan Data Pelatihan**")
    st.caption(
        "Dilatih menggunakan 2.496.797 rekaman perjalanan bersih NYC TLC Yellow Taxi "
        "(1.997.437 data latih dan 499.360 data uji)."
    )

st.markdown(
    """
    <div class="hero-banner">
        <h1>NYC Yellow Taxi Fare Predictor</h1>
        <p>Estimasi Tarif Perjalanan Interaktif, Analisis Explainable AI (SHAP), dan Simulasi Sensitivitas Model XGBoost vs Feedforward Neural Network</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Prediksi Tarif Interaktif",
        "Explainable AI (XAI - SHAP)",
        "Simulasi What-If",
        "Evaluasi & Perbandingan Model",
    ]
)

with tab1:
    st.subheader("Skenario Cepat (Quick Preset)")
    st.caption("Klik salah satu skenario di bawah untuk mengisi seluruh parameter perjalanan secara otomatis.")

    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        st.button(
            PRESETS["manhattan_short"]["label"],
            help=PRESETS["manhattan_short"]["desc"],
            on_click=apply_preset,
            args=("manhattan_short",),
            use_container_width=True,
        )
        st.caption(PRESETS["manhattan_short"]["desc"])
    with pcol2:
        st.button(
            PRESETS["jfk_flat"]["label"],
            help=PRESETS["jfk_flat"]["desc"],
            on_click=apply_preset,
            args=("jfk_flat",),
            use_container_width=True,
        )
        st.caption(PRESETS["jfk_flat"]["desc"])
    with pcol3:
        st.button(
            PRESETS["weekend_night"]["label"],
            help=PRESETS["weekend_night"]["desc"],
            on_click=apply_preset,
            args=("weekend_night",),
            use_container_width=True,
        )
        st.caption(PRESETS["weekend_night"]["desc"])

    st.divider()
    st.subheader("Form Input Manual Perjalanan")
    st.caption(
        "Ubah nilai parameter perjalanan di bawah sesuai kebutuhan, lalu klik tombol "
        "'Hitung Prediksi Tarif' untuk memperbarui hasil estimasi."
    )

    with st.form("manual_prediction_form"):
        fcol1, fcol2, fcol3 = st.columns(3)

        with fcol1:
            st.markdown("**Jarak, Durasi & Penumpang**")
            trip_distance = st.number_input(
                "Jarak Perjalanan / trip_distance (mil)",
                min_value=0.1,
                max_value=100.0,
                step=0.1,
                format="%.2f",
                key="inp_trip_distance",
            )
            trip_duration_min = st.number_input(
                "Durasi Perjalanan / trip_duration_min (menit)",
                min_value=1.0,
                max_value=180.0,
                step=1.0,
                format="%.1f",
                key="inp_trip_duration_min",
            )
            passenger_count = st.number_input(
                "Jumlah Penumpang / passenger_count",
                min_value=1,
                max_value=6,
                step=1,
                key="inp_passenger_count",
            )

        with fcol2:
            st.markdown("**Waktu & Lokasi Perjalanan**")
            pickup_hour = st.slider(
                "Jam Penjemputan / pickup_hour (0 - 23)",
                min_value=0,
                max_value=23,
                step=1,
                key="inp_pickup_hour",
            )
            pickup_dayofweek = st.selectbox(
                "Hari Penjemputan / pickup_dayofweek",
                options=list(DAY_NAMES.keys()),
                format_func=lambda d: f"{DAY_NAMES[d]} ({d})",
                key="inp_pickup_dayofweek",
            )
            st.caption("Catatan: Status akhir pekan (is_weekend) dihitung otomatis dari hari penjemputan.")

            pu_location_id = st.number_input(
                "Zona Penjemputan / PULocationID (1 - 265)",
                min_value=1,
                max_value=265,
                step=1,
                help=ZONE_HELP_TEXT,
                key="inp_pu_location_id",
            )
            do_location_id = st.number_input(
                "Zona Tujuan / DOLocationID (1 - 265)",
                min_value=1,
                max_value=265,
                step=1,
                help=ZONE_HELP_TEXT,
                key="inp_do_location_id",
            )
            st.caption("Arahkan kursor ke ikon (?) untuk daftar ID zona populer seperti 132 (JFK) atau 161 (Midtown).")

        with fcol3:
            st.markdown("**Skema Tarif, Pembayaran & Vendor**")
            ratecode_id = st.selectbox(
                "Skema Tarif / RatecodeID",
                options=list(RATECODE_LABELS.keys()),
                format_func=lambda k: RATECODE_LABELS[k],
                key="inp_ratecode_id",
            )
            payment_type = st.selectbox(
                "Metode Pembayaran / payment_type",
                options=list(PAYMENT_LABELS.keys()),
                format_func=lambda k: PAYMENT_LABELS[k],
                key="inp_payment_type",
            )
            vendor_id = st.selectbox(
                "Penyedia Taksi / VendorID",
                options=list(VENDOR_LABELS.keys()),
                format_func=lambda k: VENDOR_LABELS[k],
                key="inp_vendor_id",
            )
            store_and_fwd_flag = st.selectbox(
                "Store and Forward Flag",
                options=list(STORE_FWD_LABELS.keys()),
                format_func=lambda k: STORE_FWD_LABELS[k],
                key="inp_store_and_fwd_flag",
            )

        submitted = st.form_submit_button(
            "Hitung Prediksi Tarif",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        is_weekend_sub = 1 if int(pickup_dayofweek) >= 5 else 0
        st.session_state["active_raw_input"] = {
            "passenger_count": int(passenger_count),
            "trip_distance": float(trip_distance),
            "trip_duration_min": float(trip_duration_min),
            "pickup_hour": int(pickup_hour),
            "pickup_dayofweek": int(pickup_dayofweek),
            "is_weekend": int(is_weekend_sub),
            "VendorID": int(vendor_id),
            "RatecodeID": int(ratecode_id),
            "store_and_fwd_flag": str(store_and_fwd_flag),
            "PULocationID": int(pu_location_id),
            "DOLocationID": int(do_location_id),
            "payment_type": int(payment_type),
        }
        st.session_state["prediction_source"] = "Input Manual Pengguna"

    active_raw_input = st.session_state["active_raw_input"]
    X_active = preprocess_input(active_raw_input, preprocessors)
    xgb_arr, fnn_arr = predict_both_models(X_active, xgb_model, fnn_model)
    pred_xgb = float(xgb_arr[0])
    pred_fnn = float(fnn_arr[0])
    diff_models = abs(pred_xgb - pred_fnn)

    st.divider()
    st.subheader("Hasil Estimasi Total Tarif (total_amount)")
    st.caption(f"Sumber parameter aktif saat ini: {st.session_state['prediction_source']}")

    m1, m2, m3 = st.columns(3)
    m1.metric(
        label="Prediksi XGBoost Regressor ($)",
        value=f"${pred_xgb:.2f}",
        delta=f"MAE ±${XGB_MAE:.2f}",
        delta_color="off",
    )
    m2.metric(
        label="Prediksi Feedforward Neural Network ($)",
        value=f"${pred_fnn:.2f}",
        delta=f"MAE ±${FNN_MAE:.2f}",
        delta_color="off",
    )
    m3.metric(
        label="Selisih Kedua Model ($)",
        value=f"${diff_models:.2f}",
        delta=f"Rata-rata: ${(pred_xgb + pred_fnn) / 2.0:.2f}",
        delta_color="off",
    )

    rcol1, rcol2 = st.columns(2)
    with rcol1:
        xgb_low = max(0.0, pred_xgb - XGB_MAE)
        xgb_high = pred_xgb + XGB_MAE
        st.markdown(
            f"""
            <div class="range-card">
                <div class="range-title">Estimasi Rentang Wajar XGBoost (±${XGB_MAE:.2f})</div>
                <div class="range-value">${xgb_low:.2f} &ndash; ${xgb_high:.2f} USD</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with rcol2:
        fnn_low = max(0.0, pred_fnn - FNN_MAE)
        fnn_high = pred_fnn + FNN_MAE
        st.markdown(
            f"""
            <div class="range-card">
                <div class="range-title">Estimasi Rentang Wajar FNN (±${FNN_MAE:.2f})</div>
                <div class="range-value">${fnn_low:.2f} &ndash; ${fnn_high:.2f} USD</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Ringkasan Profil Perjalanan Aktif")
    act_dist = float(active_raw_input["trip_distance"])
    act_dur = float(active_raw_input["trip_duration_min"])
    act_pu = int(active_raw_input["PULocationID"])
    act_do = int(active_raw_input["DOLocationID"])
    act_day = int(active_raw_input["pickup_dayofweek"])
    act_hour = int(active_raw_input["pickup_hour"])
    act_wknd = int(active_raw_input["is_weekend"])
    act_pass = int(active_raw_input["passenger_count"])
    act_vend = int(active_raw_input["VendorID"])
    act_flag = str(active_raw_input["store_and_fwd_flag"])
    act_rate = int(active_raw_input["RatecodeID"])
    act_pay = int(active_raw_input["payment_type"])

    avg_speed_mph = act_dist / (act_dur / 60.0)
    pu_desc = f"{act_pu} ({KNOWN_ZONES[act_pu]})" if act_pu in KNOWN_ZONES else str(act_pu)
    do_desc = f"{act_do} ({KNOWN_ZONES[act_do]})" if act_do in KNOWN_ZONES else str(act_do)

    profile_df = pd.DataFrame(
        [
            {"Parameter": "Rute Zona (Pickup -> Dropoff)", "Nilai": f"{pu_desc} -> {do_desc}"},
            {"Parameter": "Jarak & Durasi", "Nilai": f"{act_dist:.2f} mil | {act_dur:.1f} menit (Kecepatan rata-rata {avg_speed_mph:.1f} mph)"},
            {"Parameter": "Waktu Penjemputan", "Nilai": f"{DAY_NAMES[act_day]}, pukul {act_hour:02d}:00 ({'Akhir Pekan (is_weekend = 1)' if act_wknd else 'Hari Kerja (is_weekend = 0)'})"},
            {"Parameter": "Penumpang & Vendor", "Nilai": f"{act_pass} penumpang | {VENDOR_LABELS[act_vend]} | Store & Fwd: {STORE_FWD_LABELS[act_flag]}"},
            {"Parameter": "Skema Tarif & Pembayaran", "Nilai": f"{RATECODE_LABELS[act_rate]} | {PAYMENT_LABELS[act_pay]}"},
        ]
    )
    st.dataframe(profile_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Penjelasan Lokal Prediksi Saat Ini (SHAP Feature Contribution)")
    st.caption(
        "Visualisasi di bawah menjelaskan bagaimana setiap fitur pada input Tab 1 menggeser prediksi "
        "model XGBoost dari nilai rata-rata dasar (base value). Warna oranye/merah menunjukkan fitur yang "
        "mendorong tarif naik, sedangkan biru menunjukkan fitur yang menurunkan tarif."
    )

    local_shap_vals, base_value = compute_local_shap(X_active, xgb_model, shap_explainer)

    shap_table = pd.DataFrame(
        {
            "Fitur": [FEATURE_LABELS.get(c, c) for c in feature_cols],
            "Nama Kolom": feature_cols,
            "Nilai Input": [str(active_raw_input[c]) for c in feature_cols],
            "Kontribusi ($)": local_shap_vals,
        }
    )
    shap_plot_df = shap_table.reindex(
        shap_table["Kontribusi ($)"].abs().sort_values(ascending=True).index
    )

    xcol1, xcol2 = st.columns([3, 2])
    with xcol1:
        fig_local, ax_local = plt.subplots(figsize=(8.2, 5.2))
        bar_colors = ["#d97706" if v >= 0 else "#2563eb" for v in shap_plot_df["Kontribusi ($)"]]
        bars = ax_local.barh(shap_plot_df["Fitur"], shap_plot_df["Kontribusi ($)"], color=bar_colors, height=0.68)
        ax_local.axvline(0.0, color="#0f172a", linewidth=1.0)
        ax_local.set_xlabel("Kontribusi SHAP terhadap Tarif (USD)")
        ax_local.set_title(
            f"Kontribusi Fitur Lokal | Base Value: ${base_value:.2f} -> Prediksi: ${pred_xgb:.2f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_local.grid(axis="x", linestyle="--", alpha=0.35)
        ax_local.spines["top"].set_visible(False)
        ax_local.spines["right"].set_visible(False)

        max_span = max(float(shap_plot_df["Kontribusi ($)"].abs().max()), 1.0)
        ax_local.set_xlim(
            min(float(shap_plot_df["Kontribusi ($)"].min()), 0.0) - 0.18 * max_span,
            max(float(shap_plot_df["Kontribusi ($)"].max()), 0.0) + 0.18 * max_span,
        )
        for bar, val in zip(bars, shap_plot_df["Kontribusi ($)"]):
            offset = 0.03 * max_span if val >= 0 else -0.03 * max_span
            ha = "left" if val >= 0 else "right"
            ax_local.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:+.2f}",
                va="center",
                ha=ha,
                fontsize=8.5,
                color="#0f172a",
            )

        plt.tight_layout()
        st.pyplot(fig_local, clear_figure=True)

    with xcol2:
        shap_sorted = shap_table.reindex(
            shap_table["Kontribusi ($)"].abs().sort_values(ascending=False).index
        ).copy()
        shap_sorted["Kontribusi Dolar"] = shap_sorted["Kontribusi ($)"].map(lambda v: f"${v:+.2f}")
        st.dataframe(
            shap_sorted[["Fitur", "Nilai Input", "Kontribusi Dolar"]],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            f"Rekonsiliasi nilai: Base Value (${base_value:.2f}) + Total Kontribusi SHAP "
            f"(${local_shap_vals.sum():+.2f}) = ${base_value + local_shap_vals.sum():.2f}."
        )

    st.divider()
    st.subheader("Pengaruh Fitur Global (XGBoost Feature Importance)")
    st.caption(
        "Urutan fitur paling dominan secara keseluruhan berdasarkan proporsi gain pada seluruh pohon keputusan XGBoost."
    )

    global_imp = pd.DataFrame(
        {
            "Fitur": [FEATURE_LABELS.get(c, c) for c in feature_cols],
            "Nama Kolom": feature_cols,
            "Importance": xgb_model.feature_importances_.astype("float64"),
        }
    ).sort_values("Importance", ascending=False)
    global_imp["Proporsi (%)"] = (global_imp["Importance"] / global_imp["Importance"].sum() * 100.0).round(2)

    gcol1, gcol2 = st.columns([3, 2])
    with gcol1:
        imp_asc = global_imp.sort_values("Importance", ascending=True)
        fig_glob, ax_glob = plt.subplots(figsize=(8.2, 4.8))
        ax_glob.barh(imp_asc["Fitur"], imp_asc["Importance"], color="#0f172a", edgecolor="#f59e0b", linewidth=0.8)
        ax_glob.set_xlabel("Relative Feature Importance (Gain)")
        ax_glob.set_title("Peringkat Kepentingan Fitur Global pada XGBoost", fontsize=10.5, fontweight="bold")
        ax_glob.grid(axis="x", linestyle="--", alpha=0.35)
        ax_glob.spines["top"].set_visible(False)
        ax_glob.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_glob, clear_figure=True)

    with gcol2:
        disp_imp = global_imp[["Fitur", "Nama Kolom", "Proporsi (%)"]].copy()
        disp_imp["Proporsi (%)"] = disp_imp["Proporsi (%)"].map(lambda v: f"{v:.2f}%")
        st.dataframe(disp_imp, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Simulasi Sensitivitas Jam Penjemputan (00:00 - 23:00)")
    st.caption(
        "Menggunakan rute dan parameter aktif di Tab 1, simulasi ini memvariasikan jam penjemputan dari "
        "pukul 0 hingga 23 untuk membandingkan respons tarif XGBoost dan FNN sepanjang hari."
    )

    hours = list(range(24))
    hourly_rows = []
    for h in hours:
        row_copy = dict(active_raw_input)
        row_copy["pickup_hour"] = int(h)
        hourly_rows.append(row_copy)

    X_hourly = preprocess_input(hourly_rows, preprocessors)
    xgb_hourly, fnn_hourly = predict_both_models(X_hourly, xgb_model, fnn_model)

    hourly_df = pd.DataFrame(
        {
            "Jam": hours,
            "Label Jam": [f"{h:02d}:00" for h in hours],
            "XGBoost ($)": xgb_hourly,
            "FNN ($)": fnn_hourly,
        }
    )

    min_xgb_idx = int(np.argmin(xgb_hourly))
    max_xgb_idx = int(np.argmax(xgb_hourly))
    min_fnn_idx = int(np.argmin(fnn_hourly))
    max_fnn_idx = int(np.argmax(fnn_hourly))

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Jam Termurah (XGBoost)", f"{hours[min_xgb_idx]:02d}:00", f"${xgb_hourly[min_xgb_idx]:.2f}", delta_color="off")
    h2.metric("Jam Termahal (XGBoost)", f"{hours[max_xgb_idx]:02d}:00", f"${xgb_hourly[max_xgb_idx]:.2f}", delta_color="off")
    h3.metric("Jam Termurah (FNN)", f"{hours[min_fnn_idx]:02d}:00", f"${fnn_hourly[min_fnn_idx]:.2f}", delta_color="off")
    h4.metric("Jam Termahal (FNN)", f"{hours[max_fnn_idx]:02d}:00", f"${fnn_hourly[max_fnn_idx]:.2f}", delta_color="off")

    if HAS_PLOTLY:
        fig_hour = go.Figure()
        fig_hour.add_trace(
            go.Scatter(
                x=hourly_df["Jam"],
                y=hourly_df["XGBoost ($)"],
                mode="lines+markers",
                name="XGBoost Regressor",
                line=dict(color="#d97706", width=3),
                marker=dict(size=7),
            )
        )
        fig_hour.add_trace(
            go.Scatter(
                x=hourly_df["Jam"],
                y=hourly_df["FNN ($)"],
                mode="lines+markers",
                name="Feedforward Neural Network (FNN)",
                line=dict(color="#0f172a", width=2.5, dash="dash"),
                marker=dict(size=6),
            )
        )
        fig_hour.add_vline(
            x=int(active_raw_input["pickup_hour"]),
            line_dash="dot",
            line_color="#64748b",
            annotation_text=f"Jam Aktif ({active_raw_input['pickup_hour']:02d}:00)",
            annotation_position="top right",
        )
        fig_hour.update_layout(
            title="Perbandingan Estimasi Tarif Berdasarkan Jam Penjemputan (0 - 23)",
            xaxis=dict(title="Jam Penjemputan", tickmode="linear", dtick=1),
            yaxis=dict(title="Prediksi Total Tarif (USD)"),
            template="plotly_white",
            hovermode="x unified",
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_hour, use_container_width=True)
    else:
        fig_hm, ax_hm = plt.subplots(figsize=(9, 4))
        ax_hm.plot(hourly_df["Jam"], hourly_df["XGBoost ($)"], marker="o", color="#d97706", linewidth=2, label="XGBoost Regressor")
        ax_hm.plot(hourly_df["Jam"], hourly_df["FNN ($)"], marker="s", linestyle="--", color="#0f172a", linewidth=1.8, label="FNN")
        ax_hm.set_xticks(hours)
        ax_hm.set_xlabel("Jam Penjemputan (0 - 23)")
        ax_hm.set_ylabel("Prediksi Total Tarif (USD)")
        ax_hm.set_title("Perbandingan Estimasi Tarif Berdasarkan Jam Penjemputan")
        ax_hm.grid(linestyle="--", alpha=0.35)
        ax_hm.legend()
        plt.tight_layout()
        st.pyplot(fig_hm, clear_figure=True)

    st.divider()
    st.subheader("Simulasi Sensitivitas Jarak Tempuh (1 - 30 Mil)")
    base_dist = max(float(active_raw_input["trip_distance"]), 0.1)
    base_dur = max(float(active_raw_input["trip_duration_min"]), 1.0)
    min_per_mile = base_dur / base_dist
    implied_mph = 60.0 / min_per_mile
    st.caption(
        f"Memvariasikan jarak dari 1 hingga 30 mil dengan durasi perjalanan diskalakan secara proporsional "
        f"mengikuti kecepatan rata-rata input saat ini ({implied_mph:.1f} mph atau {min_per_mile:.2f} menit/mil, "
        f"dibatasi dalam rentang valid 1 - 180 menit)."
    )

    distances = list(range(1, 31))
    dist_rows = []
    scaled_durations = []
    for d in distances:
        row_copy = dict(active_raw_input)
        scaled_dur = float(np.clip(d * min_per_mile, 1.0, 180.0))
        row_copy["trip_distance"] = float(d)
        row_copy["trip_duration_min"] = scaled_dur
        scaled_durations.append(round(scaled_dur, 1))
        dist_rows.append(row_copy)

    X_dist = preprocess_input(dist_rows, preprocessors)
    xgb_dist, fnn_dist = predict_both_models(X_dist, xgb_model, fnn_model)

    if HAS_PLOTLY:
        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Scatter(
                x=distances,
                y=xgb_dist,
                customdata=scaled_durations,
                mode="lines+markers",
                name="XGBoost Regressor",
                line=dict(color="#d97706", width=3),
                hovertemplate="Jarak: %{x} mil<br>Durasi: %{customdata} menit<br>XGBoost: $%{y:.2f}<extra></extra>",
            )
        )
        fig_dist.add_trace(
            go.Scatter(
                x=distances,
                y=fnn_dist,
                customdata=scaled_durations,
                mode="lines+markers",
                name="Feedforward Neural Network (FNN)",
                line=dict(color="#0f172a", width=2.5, dash="dash"),
                hovertemplate="Jarak: %{x} mil<br>Durasi: %{customdata} menit<br>FNN: $%{y:.2f}<extra></extra>",
            )
        )
        fig_dist.update_layout(
            title="Kurva Respons Tarif terhadap Pertambahan Jarak (1 - 30 Mil)",
            xaxis=dict(title="Jarak Perjalanan (mil)", dtick=2),
            yaxis=dict(title="Prediksi Total Tarif (USD)"),
            template="plotly_white",
            hovermode="x unified",
            height=430,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_dist, use_container_width=True)
    else:
        fig_dm, ax_dm = plt.subplots(figsize=(9, 4))
        ax_dm.plot(distances, xgb_dist, marker="o", color="#d97706", linewidth=2, label="XGBoost Regressor")
        ax_dm.plot(distances, fnn_dist, marker="s", linestyle="--", color="#0f172a", linewidth=1.8, label="FNN")
        ax_dm.set_xlabel("Jarak Perjalanan (mil)")
        ax_dm.set_ylabel("Prediksi Total Tarif (USD)")
        ax_dm.set_title("Kurva Respons Tarif terhadap Pertambahan Jarak (1 - 30 Mil)")
        ax_dm.grid(linestyle="--", alpha=0.35)
        ax_dm.legend()
        plt.tight_layout()
        st.pyplot(fig_dm, clear_figure=True)

    if int(active_raw_input["RatecodeID"]) == 2:
        st.info(
            "Catatan: Skema tarif aktif saat ini adalah RatecodeID = 2 (JFK Airport Flat-Rate), "
            "sehingga model pohon keputusan (XGBoost) mempertahankan pita tarif tetap bandara yang relatif datar "
            "dibandingkan skema tarif argo standar."
        )

with tab4:
    st.subheader("Perbandingan Metrik Evaluasi Model (499.360 Data Uji)")

    eval_df = pd.DataFrame(
        [
            {
                "Model": "XGBoost Regressor",
                "RMSE ($)": 3.7061,
                "MAE ($)": 1.6786,
                "R² Score": 0.9714,
            },
            {
                "Model": "Feedforward Neural Network (FNN)",
                "RMSE ($)": 4.5805,
                "MAE ($)": 2.3051,
                "R² Score": 0.9563,
            },
        ]
    )

    ek1, ek2, ek3 = st.columns(3)
    ek1.metric("Model Unggulan", "XGBoost Regressor", f"R² = {XGB_R2:.4f}", delta_color="off")
    ek2.metric("Penurunan RMSE oleh XGBoost", "-$0.87 (-19.1%)", f"${XGB_RMSE:.2f} vs ${FNN_RMSE:.2f}", delta_color="off")
    ek3.metric("Penurunan MAE oleh XGBoost", "-$0.63 (-27.2%)", f"${XGB_MAE:.2f} vs ${FNN_MAE:.2f}", delta_color="off")

    ecol1, ecol2 = st.columns([5, 6])
    with ecol1:
        st.markdown("**Tabel Metrik Hasil Evaluasi**")
        formatted_eval = eval_df.copy()
        formatted_eval["RMSE ($)"] = formatted_eval["RMSE ($)"].map(lambda v: f"${v:.2f} ({v:.4f})")
        formatted_eval["MAE ($)"] = formatted_eval["MAE ($)"].map(lambda v: f"${v:.2f} ({v:.4f})")
        formatted_eval["R² Score"] = formatted_eval["R² Score"].map(lambda v: f"{v:.4f}")
        st.dataframe(formatted_eval, use_container_width=True, hide_index=True)

    with ecol2:
        if HAS_PLOTLY:
            fig_eval = go.Figure()
            fig_eval.add_trace(
                go.Bar(
                    name="RMSE ($)",
                    x=["XGBoost Regressor", "Feedforward Neural Network"],
                    y=[3.7061, 4.5805],
                    marker_color="#0f172a",
                    text=["$3.71", "$4.58"],
                    textposition="outside",
                )
            )
            fig_eval.add_trace(
                go.Bar(
                    name="MAE ($)",
                    x=["XGBoost Regressor", "Feedforward Neural Network"],
                    y=[1.6786, 2.3051],
                    marker_color="#f59e0b",
                    text=["$1.68", "$2.31"],
                    textposition="outside",
                )
            )
            fig_eval.update_layout(
                title="Perbandingan Error Prediksi (RMSE & MAE)",
                yaxis=dict(title="USD ($)", range=[0, 5.4]),
                barmode="group",
                template="plotly_white",
                height=340,
                margin=dict(t=45, b=25, l=40, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_eval, use_container_width=True)
        else:
            fig_em, ax_em = plt.subplots(figsize=(6.5, 3.6))
            idx = np.arange(2)
            w = 0.34
            ax_em.bar(idx - w / 2, [3.7061, 4.5805], w, label="RMSE ($)", color="#0f172a")
            ax_em.bar(idx + w / 2, [1.6786, 2.3051], w, label="MAE ($)", color="#f59e0b")
            ax_em.set_xticks(idx)
            ax_em.set_xticklabels(["XGBoost", "FNN"])
            ax_em.set_ylabel("USD ($)")
            ax_em.set_title("Perbandingan Error Prediksi (RMSE & MAE)")
            ax_em.legend()
            ax_em.grid(axis="y", linestyle="--", alpha=0.35)
            plt.tight_layout()
            st.pyplot(fig_em, clear_figure=True)

    st.markdown(
        """
        <div class="analysis-box">
            <strong>Analisis Mengapa XGBoost Unggul atas FNN pada Data Tabular NYC Yellow Taxi:</strong><br>
            1. <strong>Batas Aturan Tarif yang Tajam (Sharp Decision Boundaries)</strong>: Sistem tarif taksi NYC memuat aturan diskrit seperti tarif tetap (<em>flat-rate</em>) Bandara JFK pada <code>RatecodeID = 2</code>, biaya tambahan bandara, serta perbedaan pola pemberian tip otomatis pada pembayaran kartu kredit (<code>payment_type = 1</code>) dibanding tunai (<code>payment_type = 2</code>). Pohon keputusan bertingkat pada XGBoost memotong ambang batas tersebut secara presisi, sedangkan fungsi aktivasi kontinu pada FNN cenderung memperhalus transisi tajam.<br>
            2. <strong>Penanganan Fitur Kategorikal Kardinalitas Tinggi</strong>: Fitur <code>PULocationID</code> dan <code>DOLocationID</code> mencakup ratusan kode zona lokasi yang dikodekan secara ordinal (<code>OrdinalEncoder</code>). Pohon keputusan dengan mudah mengisolasi rentang ID zona tertentu (seperti bandara atau pusat bisnis Manhattan) melalui pencabangan bertingkat, sementara FNN memperlakukan angka ordinal sebagai nilai kontinu setelah <code>StandardScaler</code>.<br>
            3. <strong>Ketahanan terhadap Variansi Residual & Pencilan</strong>: Meskipun FNN sudah mencapai konvergensi sangat baik (R² = 0.9563), XGBoost menekan RMSE dari $4.58 menjadi $3.71 (R² = 0.9714) karena 300 tahap <em>gradient boosting</em> secara spesifik mengoreksi residu perjalanan rute khusus dan kemacetan ekstrem.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Learning Curve Pelatihan Model (XGBoost vs FNN)")
    st.caption(
        "Perbandingan kurva Train Loss vs Validation Loss sepanjang proses pelatihan pada kedua model: "
        "XGBoost Regressor (Train vs Validation RMSE selama 300 iterasi boosting) dan "
        "Feedforward Neural Network (Train vs Validation MSE selama 29 epoch)."
    )

    xgb_iters = [0, 50, 100, 150, 200, 250, 299]
    xgb_train_rmse = None
    xgb_val_rmse = [20.85877, 4.42757, 3.85589, 3.77340, 3.74251, 3.71845, 3.70612]
    try:
        evals_res = xgb_model.evals_result()
        if evals_res:
            if "validation_0" in evals_res and "validation_1" in evals_res:
                tr_list = [float(v) for v in evals_res["validation_0"]["rmse"]]
                va_list = [float(v) for v in evals_res["validation_1"]["rmse"]]
                if len(va_list) > 0:
                    xgb_iters = list(range(1, len(va_list) + 1))
                    xgb_train_rmse = tr_list
                    xgb_val_rmse = va_list
            elif "validation_0" in evals_res and "rmse" in evals_res["validation_0"]:
                va_list = [float(v) for v in evals_res["validation_0"]["rmse"]]
                if len(va_list) > 0:
                    xgb_iters = list(range(1, len(va_list) + 1))
                    xgb_val_rmse = va_list
    except Exception:
        pass

    fnn_epochs = list(range(1, 30))
    fnn_train_mse = [
        152.1893, 43.6205, 38.1151, 35.4768, 33.1155, 31.1014, 29.5902, 28.4096,
        26.6177, 25.9956, 25.6664, 25.6903, 25.0474, 24.3770, 24.2508, 23.8337,
        23.8255, 23.6912, 23.7329, 23.4795, 23.5162, 23.4545, 23.4807, 23.3529,
        23.4254, 23.3285, 23.1626, 23.2320, 23.1848,
    ]
    fnn_val_mse = [
        36.3529, 27.6201, 27.3329, 27.0267, 26.2387, 24.3490, 25.2828, 26.0611,
        24.2209, 25.1495, 23.2603, 23.8514, 23.3347, 23.4522, 23.8338, 22.2300,
        21.9604, 22.4791, 22.2891, 21.4546, 21.8144, 21.6187, 21.2792, 21.2326,
        21.4936, 21.3792, 21.4721, 21.3105, 21.4354,
    ]

    lcc1, lcc2 = st.columns(2)
    with lcc1:
        if HAS_PLOTLY:
            fig_xgb_lc = go.Figure()
            if xgb_train_rmse is not None:
                fig_xgb_lc.add_trace(
                    go.Scatter(
                        x=xgb_iters,
                        y=xgb_train_rmse,
                        mode="lines",
                        name="Train Loss (RMSE)",
                        line=dict(color="#0f172a", width=2.5),
                        hovertemplate="Iterasi: %{x}<br>Train RMSE: $%{y:.4f}<extra></extra>",
                    )
                )
            fig_xgb_lc.add_trace(
                go.Scatter(
                    x=xgb_iters,
                    y=xgb_val_rmse,
                    mode="lines",
                    name="Validation Loss (RMSE)",
                    line=dict(color="#f59e0b", width=2.5, dash="dash" if xgb_train_rmse is not None else "solid"),
                    hovertemplate="Iterasi: %{x}<br>Validation RMSE: $%{y:.4f}<extra></extra>",
                )
            )
            fig_xgb_lc.update_layout(
                title=f"XGBoost Learning Curve (Best Val RMSE: ${min(xgb_val_rmse):.2f})",
                xaxis=dict(title="Boosting Iteration (Trees)"),
                yaxis=dict(title="RMSE Loss (USD)"),
                template="plotly_white",
                hovermode="x unified",
                height=380,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_xgb_lc, use_container_width=True)
        else:
            fig_xlc, ax_xlc = plt.subplots(figsize=(6.5, 4.0))
            if xgb_train_rmse is not None:
                ax_xlc.plot(xgb_iters, xgb_train_rmse, color="#0f172a", linewidth=2.0, label="Train Loss (RMSE)")
            ax_xlc.plot(xgb_iters, xgb_val_rmse, color="#f59e0b", linestyle="--", linewidth=2.0, label="Validation Loss (RMSE)")
            ax_xlc.set_xlabel("Boosting Iteration (Trees)")
            ax_xlc.set_ylabel("RMSE Loss (USD)")
            ax_xlc.set_title(f"XGBoost Learning Curve (Best Val RMSE: ${min(xgb_val_rmse):.2f})")
            ax_xlc.grid(linestyle="--", alpha=0.35)
            ax_xlc.legend()
            plt.tight_layout()
            st.pyplot(fig_xlc, clear_figure=True)

    with lcc2:
        if HAS_PLOTLY:
            fig_fnn_lc = go.Figure()
            fig_fnn_lc.add_trace(
                go.Scatter(
                    x=fnn_epochs,
                    y=fnn_train_mse,
                    mode="lines+markers",
                    name="Train Loss (MSE)",
                    line=dict(color="#0f172a", width=2.5),
                    marker=dict(size=5),
                )
            )
            fig_fnn_lc.add_trace(
                go.Scatter(
                    x=fnn_epochs,
                    y=fnn_val_mse,
                    mode="lines+markers",
                    name="Validation Loss (MSE)",
                    line=dict(color="#f59e0b", width=2.5, dash="dash"),
                    marker=dict(size=5),
                )
            )
            fig_fnn_lc.update_layout(
                title=f"FNN Learning Curve (Best Val MSE: {min(fnn_val_mse):.2f} pada Epoch 24)",
                xaxis=dict(title="Epoch"),
                yaxis=dict(title="MSE Loss"),
                template="plotly_white",
                hovermode="x unified",
                height=380,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_fnn_lc, use_container_width=True)
        else:
            fig_flc, ax_flc = plt.subplots(figsize=(6.5, 4.0))
            ax_flc.plot(fnn_epochs, fnn_train_mse, color="#0f172a", linewidth=2.0, label="Train Loss (MSE)")
            ax_flc.plot(fnn_epochs, fnn_val_mse, color="#f59e0b", linestyle="--", linewidth=2.0, label="Validation Loss (MSE)")
            ax_flc.set_xlabel("Epoch")
            ax_flc.set_ylabel("MSE Loss")
            ax_flc.set_title("FNN Learning Curve (Train vs Validation MSE)")
            ax_flc.grid(linestyle="--", alpha=0.35)
            ax_flc.legend()
            plt.tight_layout()
            st.pyplot(fig_flc, clear_figure=True)

    eda_single = ASSETS_DIR / "eda_corr.png"
    eda_wide = [
        (ASSETS_DIR / "eda_distributions.png", "Distribusi Total Amount serta Hubungan Jarak & Durasi Perjalanan"),
        (ASSETS_DIR / "eda_categories.png", "Rata-rata Tarif Berdasarkan Jam Penjemputan, Metode Pembayaran, dan RatecodeID"),
    ]
    existing_wide = [(p, cap) for p, cap in eda_wide if p.is_file()]

    if eda_single.is_file() or existing_wide:
        st.divider()
        st.subheader("Visualisasi Eksplorasi Dataset (EDA)")
        if eda_single.is_file():
            _, center_col, _ = st.columns([1, 3, 1])
            with center_col:
                st.markdown("**Correlation Heatmap Antar Fitur Numerik dan Total Amount**")
                st.image(str(eda_single), use_container_width=True)
        for img_path, caption in existing_wide:
            st.markdown(f"**{caption}**")
            st.image(str(img_path), use_container_width=True)
