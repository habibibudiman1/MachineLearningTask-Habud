import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Chocolate Sales Revenue Predictor",
    page_icon="🍫",
    layout="centered",
)

# ─────────────────────────────────────────────
#  Load artefak (cached agar tidak reload tiap interaksi)
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    artifacts = {}
    missing = []
    for name, fname in [
        ("model",          "best_random_forest_model.pkl"),
        ("scaler",         "scaler.pkl"),
        ("label_encoders", "label_encoders.pkl"),
    ]:
        if os.path.exists(fname):
            artifacts[name] = joblib.load(fname)
        else:
            missing.append(fname)
    return artifacts, missing

artifacts, missing_files = load_artifacts()

# ─────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────
st.title("🍫 Chocolate Sales Revenue Predictor")
st.markdown(
    """
    Aplikasi ini memprediksi **Revenue (USD)** penjualan cokelat berdasarkan
    informasi produk, harga, dan saluran penjualan menggunakan model
    **Random Forest Regressor** yang telah dilatih sebelumnya.
    """
)
st.divider()

# ─────────────────────────────────────────────
#  Cek artefak tersedia
# ─────────────────────────────────────────────
if missing_files:
    st.error(
        f"⚠️ File berikut tidak ditemukan di direktori yang sama dengan `app.py`:\n\n"
        + "\n".join(f"- `{f}`" for f in missing_files)
        + "\n\nPastikan ketiga file `.pkl` tersebut berada satu folder dengan `app.py`."
    )
    st.stop()

model          = artifacts["model"]
scaler         = artifacts["scaler"]
label_encoders = artifacts["label_encoders"]

# ─────────────────────────────────────────────
#  Ambil kelas valid dari setiap encoder
# ─────────────────────────────────────────────
def get_classes(col: str):
    """Kembalikan list kelas yang diketahui encoder untuk kolom tertentu."""
    if col in label_encoders:
        return list(label_encoders[col].classes_)
    return []

categorical_cols = ["Brand", "Product_Type", "Country", "Sales_Channel", "Payment_Method"]
feature_cols     = ["Price_USD", "Units_Sold"] + [c + "_encoded" for c in categorical_cols]

# ─────────────────────────────────────────────
#  Form input
# ─────────────────────────────────────────────
st.subheader("📋 Input Data Penjualan")

with st.form(key="prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        price_usd  = st.number_input(
            "Price per Unit (USD)",
            min_value=0.0,
            step=0.01,
            format="%.2f",
            help="Harga per unit produk dalam USD",
        )
        units_sold = st.number_input(
            "Units Sold",
            min_value=0,
            step=1,
            help="Jumlah unit yang terjual",
        )
        brand_opts   = get_classes("Brand")
        brand        = st.selectbox(
            "Brand",
            options=brand_opts if brand_opts else ["(tidak tersedia)"],
            help="Merek produk cokelat",
        )
        product_opts  = get_classes("Product_Type")
        product_type  = st.selectbox(
            "Product Type",
            options=product_opts if product_opts else ["(tidak tersedia)"],
            help="Jenis / kategori produk cokelat",
        )

    with col2:
        country_opts  = get_classes("Country")
        country       = st.selectbox(
            "Country",
            options=country_opts if country_opts else ["(tidak tersedia)"],
            help="Negara tujuan penjualan",
        )
        channel_opts  = get_classes("Sales_Channel")
        sales_channel = st.selectbox(
            "Sales Channel",
            options=channel_opts if channel_opts else ["(tidak tersedia)"],
            help="Saluran penjualan (mis. Online, Supermarket)",
        )
        payment_opts   = get_classes("Payment_Method")
        payment_method = st.selectbox(
            "Payment Method",
            options=payment_opts if payment_opts else ["(tidak tersedia)"],
            help="Metode pembayaran yang digunakan",
        )

    predict_btn = st.form_submit_button("🔮 Predict Revenue", use_container_width=True)

# ─────────────────────────────────────────────
#  Logika prediksi
# ─────────────────────────────────────────────
if predict_btn:
    # ---------- validasi input ----------
    errors = []

    if price_usd <= 0:
        errors.append("• **Price per Unit** harus lebih besar dari 0.")
    if units_sold <= 0:
        errors.append("• **Units Sold** harus lebih besar dari 0.")

    # Cek kategori valid
    cat_inputs = {
        "Brand":          brand,
        "Product_Type":   product_type,
        "Country":        country,
        "Sales_Channel":  sales_channel,
        "Payment_Method": payment_method,
    }
    for col, val in cat_inputs.items():
        classes = get_classes(col)
        if not classes:
            errors.append(f"• Encoder untuk **{col}** tidak tersedia.")
        elif val not in classes:
            errors.append(f"• Nilai **'{val}'** tidak dikenal oleh encoder **{col}**.")

    if errors:
        st.error("❌ Input tidak valid:\n\n" + "\n".join(errors))
        st.stop()

    # ---------- encoding & scaling ----------
    try:
        encoded_cats = {
            col + "_encoded": int(label_encoders[col].transform([val])[0])
            for col, val in cat_inputs.items()
        }

        input_dict = {"Price_USD": price_usd, "Units_Sold": units_sold, **encoded_cats}
        input_df   = pd.DataFrame([input_dict])[feature_cols]

        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled)[0]

    except Exception as e:
        st.error(f"❌ Terjadi kesalahan saat memproses input:\n\n`{e}`")
        st.stop()

    # ---------- tampilkan hasil ----------
    st.divider()
    st.subheader("📊 Hasil Prediksi")

    res_col1, res_col2, res_col3 = st.columns([1, 2, 1])
    with res_col2:
        st.metric(
            label="💰 Predicted Revenue (USD)",
            value=f"$ {prediction:,.2f}",
        )

    with st.expander("🔍 Detail Input yang Diproses"):
        display_data = {
            "Field": [
                "Price per Unit (USD)", "Units Sold",
                "Brand", "Product Type", "Country",
                "Sales Channel", "Payment Method",
            ],
            "Value": [
                f"${price_usd:,.2f}", units_sold,
                brand, product_type, country,
                sales_channel, payment_method,
            ],
        }
        st.table(pd.DataFrame(display_data))

# ─────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────
st.divider()
st.caption(
    "Model: Random Forest Regressor · "
    "Preprocessing: StandardScaler + LabelEncoder · "
    "Target: Revenue_USD"
)