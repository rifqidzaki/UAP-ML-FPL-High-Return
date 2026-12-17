import streamlit as st

st.set_page_config(
    page_title="FPL High Return Predictor",
    page_icon="⚽",
    layout="wide",
)

st.title("⚽ FPL High Return Predictor")
st.subheader(
    "Prediksi Pemain Fantasy Premier League 'High Return' pada Gameweek Berikutnya "
    "Menggunakan Feedforward Neural Network dan XGBoost"
)

st.info(
    "🚧 Versi awal repositori berhasil dibuat. "
    "Model terlatih (FNN & XGBoost) serta visualisasi Explainable AI (SHAP) "
    "akan diintegrasikan setelah tahap training dan evaluasi selesai."
)

st.markdown(
    """
    ### Informasi Proyek
    - **Nama:** Muchammad Rifqi Dzaki Arrafi (`202310370311441`)
    - **Dataset:** [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League)
    - **Model:** Feedforward Neural Network (FNN) & XGBoost
    - **Explainable AI:** SHAP
    """
)
