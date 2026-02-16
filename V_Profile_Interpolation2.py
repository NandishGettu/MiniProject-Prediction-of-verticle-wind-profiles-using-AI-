import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.base import clone
import pickle
import os

# ===============================
# IMPROVED MODEL TRAINING (returns DB too for exact lookup)
# ===============================
@st.cache_resource
def train_models():
    # Load data
    df = pd.read_csv('V_Profiles.csv')

    target_cols = [
        'Pressure(Pa)', 'Speed(m/s)', 'Temperature(K)',
        'Turbulent KE(J/Kg)', 'Turbulent Epsilon(J/Kg.s)'
    ]

    # Drop rows missing inputs/targets
    df = df.dropna(subset=['Heights', 'Wind_Speed'] + target_cols).reset_index(drop=True)

    # ----------------------------
    # FEATURE ENGINEERING
    # ----------------------------
    X_base = df[['Heights', 'Wind_Speed']].copy()
    X_base["log_height"] = np.log1p(X_base["Heights"])
    X_base["sqrt_height"] = np.sqrt(X_base["Heights"].clip(lower=0))
    X_base["height_wind"] = X_base["Heights"] * X_base["Wind_Speed"]

    # Polynomial (degree 2) features
    poly = PolynomialFeatures(2, include_bias=False)
    X_poly = poly.fit_transform(X_base)
    feature_names = poly.get_feature_names_out(X_base.columns)
    X = pd.DataFrame(X_poly, columns=feature_names)

    y = df[target_cols].copy()

    # TRAIN/TEST SPLIT for model selection
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Scale features
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # ------------------------------------
    # CANDIDATE MODELS (strong regressors)
    # ------------------------------------
    candidates = {
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=300, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=300, random_state=42, objective='reg:squarederror', n_jobs=-1)
    }

    scalers_y = {}
    best_models = {}
    results = {}

    # ------------------------------------
    # PER-OUTPUT MODEL SELECTION + PRINT ACCURACY TO CONSOLE
    # ------------------------------------
    for col in target_cols:
        best_r2 = -np.inf
        best_model = None
        best_name = None
        y_train_col = y_train[col].values

        print("\n====================================")
        print(f"[MODEL SELECTION] Target: {col}")
        print("====================================")

        for name, est in candidates.items():
            try:
                scores = cross_val_score(est, X_train_scaled, y_train_col, cv=5, scoring="r2", n_jobs=-1)
                mean_r2 = scores.mean()
                print(f"  {name}: R2 = {mean_r2:.4f}")  # <-- PRINT ACCURACY
            except Exception:
                mean_r2 = -np.inf
                print(f"  {name}: ERROR during training")

            if mean_r2 > best_r2:
                best_r2 = mean_r2
                best_model = clone(est)
                best_name = name

        print(f"👉 Best Model for {col}: {best_name} (R2 = {best_r2:.4f})")  # <-- PRINT BEST MODEL

        # Fit target scaler and train model on scaled target
        sy = StandardScaler()
        y_train_scaled_col = sy.fit_transform(y_train[col].values.reshape(-1, 1)).ravel()
        best_model.fit(X_train_scaled, y_train_scaled_col)

        scalers_y[col] = sy
        best_models[col] = (best_model, best_name)

    # ------------------------------------
    # RETRAIN SELECTED MODELS ON FULL DATA
    # ------------------------------------
    X_scaled_full = scaler_X.fit_transform(X)
    final_models = {}
    final_scalers_y = {}

    for col in target_cols:
        model, mdl_name = best_models[col]
        sy = StandardScaler()
        y_full_scaled = sy.fit_transform(y[col].values.reshape(-1, 1)).ravel()
        model.fit(X_scaled_full, y_full_scaled)

        final_models[col] = (model, mdl_name)
        final_scalers_y[col] = sy

    # ------------------------------------
    # SAVE MODELS (one file per output)
    # ------------------------------------
    saved_models_info = {}

    os.makedirs("saved_models", exist_ok=True)

    for col in target_cols:
        model, mdl_name = final_models[col]
        safe_col = col.replace('(', '').replace(')', '').replace('/', '_').replace(' ', '_').replace('.', '')
        filename = os.path.join("saved_models", f"best_model_{safe_col}.pkl")

        with open(filename, "wb") as f:
            pickle.dump({
                "model": model,
                "scaler_X": scaler_X,
                "scaler_y": final_scalers_y[col],
                "model_name": mdl_name,
                "output_column": col,
                "feature_columns": list(feature_names)
            }, f)

        saved_models_info[col] = filename

    base_feature_cols = ['Heights', 'Wind_Speed', 'log_height', 'sqrt_height', 'height_wind']
    return saved_models_info, scaler_X, df, base_feature_cols



# ===============================
# STREAMLIT UI (UNCHANGED)
# ===============================
st.markdown(
    """
    <style>
        .main-title {
            font-size: 38px !important;
            font-weight: 700 !important;
            text-align: center !important;
            color: #4FC3F7;
            margin-bottom: 10px;
        }
        .section-title {
            font-size: 20px !important;
            font-weight: 600 !important;
            margin-top: 20px;
            margin-bottom: -5px;
            color: #E0E0E0;
        }
        .divider {
            border-top: 1px solid #3E3E3E;
            margin-top: 8px;
            margin-bottom: 15px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="main-title">🌪 Vertical Wind Profile Prediction</div>', unsafe_allow_html=True)
st.write("Predict atmospheric profile parameters based on height and reference wind speed.")

st.markdown('<div class="section-title">Height Input Options</div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

height_container = st.container()
c1, c2 = height_container.columns([1, 1])

with c1:
    st.write("**Manual Height Entry (m)**")
    height = st.number_input("", min_value=0.0, max_value=2000.0, value=50.0, step=1.0)

with c2:
    st.write("**Upload Height File (.dat)**")
    uploaded_file = st.file_uploader(" ", type=["dat"], label_visibility="collapsed")

st.markdown('<div class="section-title">Reference Wind Speed</div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

wind_speed = st.number_input(
    "Wind speed measured @10m height (m/s)",
    min_value=0.0, max_value=100.0,
    value=2.0, step=0.1
)

center_col = st.columns([3, 2, 3])
with center_col[1]:
    predict_btn = st.button("🔮 Predict", use_container_width=True)

# ------------------------------------
# PREDICTION LOGIC (HYBRID: exact-match -> ML)
# ------------------------------------
if predict_btn:

    with st.spinner("Loading models and preparing predictions..."):
        saved_models_info, scaler_X, df_db, base_feature_cols = train_models()

    if uploaded_file is not None:
        raw = uploaded_file.read().decode("utf-8").strip()
        heights = [float(x) for x in raw.replace("\n", ",").split(",") if x.strip()]
    else:
        heights = [height]

    sample_input_base = pd.DataFrame({
        "Heights": heights,
        "Wind_Speed": [wind_speed] * len(heights)
    })

    sample_input_base["log_height"] = np.log1p(sample_input_base["Heights"])
    sample_input_base["sqrt_height"] = np.sqrt(sample_input_base["Heights"].clip(lower=0))
    sample_input_base["height_wind"] = sample_input_base["Heights"] * sample_input_base["Wind_Speed"]

    poly = PolynomialFeatures(2, include_bias=False)
    sample_input_poly = poly.fit_transform(sample_input_base[base_feature_cols])
    sample_input_poly_df = pd.DataFrame(sample_input_poly, columns=poly.get_feature_names_out(base_feature_cols))

    sample_input_scaled = scaler_X.transform(sample_input_poly_df)

    predictions = {}
    target_cols = [
        'Pressure(Pa)', 'Speed(m/s)', 'Temperature(K)',
        'Turbulent KE(J/Kg)', 'Turbulent Epsilon(J/Kg.s)'
    ]
    for col in target_cols:
        predictions[col] = np.full(len(heights), np.nan, dtype=float)

    tol = 1e-8
    for i, h in enumerate(heights):
        mask_h = np.isclose(df_db['Heights'].values.astype(float), float(h), atol=tol, rtol=0)
        mask_w = np.isclose(df_db['Wind_Speed'].values.astype(float), float(wind_speed), atol=tol, rtol=0)
        mask = mask_h & mask_w
        if mask.any():
            matched_row = df_db.loc[mask].iloc[0]
            for col in target_cols:
                predictions[col][i] = float(matched_row[col])

    to_predict_idx = [i for i in range(len(heights)) if np.isnan(predictions[target_cols[0]][i])]

    if len(to_predict_idx) > 0:
        X_to_pred = sample_input_scaled[to_predict_idx, :]

        for col, filename in saved_models_info.items():
            with open(filename, "rb") as f:
                saved = pickle.load(f)
            model = saved["model"]
            scaler_y = saved["scaler_y"]

            y_pred_scaled = model.predict(X_to_pred)
            y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(-1)

            for idx_local, global_i in enumerate(to_predict_idx):
                predictions[col][global_i] = float(y_pred[idx_local])

    predictions_df = pd.DataFrame(predictions)
    predictions_df.insert(0, "Height(m)", heights)

    st.success("✅ Prediction Completed!")
    st.dataframe(predictions_df.style.format(precision=6))

    csv = predictions_df.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Results (CSV)", csv, "predictions.csv", "text/csv")
