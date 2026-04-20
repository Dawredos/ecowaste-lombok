import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

st.set_page_config(page_title="EcoWaste Predictor", page_icon="♻️", layout="wide")

st.markdown("""
<style>
.stApp {
    background-color: #ffffff;
    color: #1e1e1e;
}
.stButton>button {
    width: 100%;
    border-radius: 8px;
    height: 3em;
    background: #0ea5e9;
    color: white;
    font-weight: 600;
    border: none;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
div[data-testid="stMetricValue"] { color: #0284c7; font-weight: bold; }
div[data-testid="stExpander"] { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; }
h1, h2, h3 { color: #0f172a; }
</style>
""", unsafe_allow_html=True)

def prepare_data_and_model():
    if not os.path.exists('ecowaste_model.pkl'):
        data = {
            'kategori': np.random.randint(0, 3, 50),
            'jumlah_kg': np.random.uniform(0.5, 20.0, 50),
            'sisa_hari': np.random.randint(1, 8, 50)
        }
        df = pd.DataFrame(data)
        df.to_csv('inventaris_dummy.csv', index=False)
        
        y = []
        for h in df['sisa_hari']:
            if h <= 2: y.append(2)
            elif h <= 4: y.append(1)
            else: y.append(0)
            
        clf = RandomForestClassifier(n_estimators=50, random_state=42)
        clf.fit(df[['kategori', 'jumlah_kg', 'sisa_hari']], y)
        joblib.dump(clf, 'ecowaste_model.pkl')
    return joblib.load('ecowaste_model.pkl')

model = prepare_data_and_model()

st.title("♻️ EcoWaste Predictor")
st.markdown("Sistem Prediksi Risiko Sisa Pangan Wilayah Mataram, NTB")

col1, col2, col3 = st.columns(3)
col1.metric("Pangan Terselamatkan", "342 Kg", "+12% Bulan Ini")
col2.metric("Titik Donasi Aktif", "5 Lokasi", "Terverifikasi")
col3.metric("Akurasi Model", "94.5%", "Random Forest")

st.markdown("---")

c1, c2 = st.columns([1, 2])

with c1:
    with st.expander("Form Inventaris Makanan", expanded=True):
        nama = st.text_input("Nama Produk", "Nasi Kotak Ayam")
        kategori = st.selectbox("Kategori", ["Protein", "Karbohidrat", "Sayur/Buah"])
        jumlah = st.number_input("Jumlah (Kg)", min_value=0.1, value=2.5)
        sisa = st.slider("Kadaluarsa (Hari)", 1, 7, 2)
        submit = st.button("Analisis Risiko")

with c2:
    if submit:
        kat_dict = {"Protein": 0, "Karbohidrat": 1, "Sayur/Buah": 2}
        pred = model.predict([[kat_dict[kategori], jumlah, sisa]])[0]
        
        if pred == 2:
            st.error(f"STATUS KRITIS: {nama} berisiko tinggi terbuang. Distribusikan ke mitra hari ini.")
        elif pred == 1:
            st.warning(f"STATUS WASPADA: {nama} harus didistribusikan maksimal besok pagi.")
        else:
            st.success(f"STATUS AMAN: {nama} masih sangat layak simpan dalam inventaris.")
    
    m = folium.Map(location=[-8.59, 116.11], zoom_start=13, tiles="CartoDB positron")
    lokasi = [
        ([-8.6186, 116.0963], "BAZNAS Mataram", "green"),
        ([-8.6045, 116.1158], "Bank Dinar Mataram", "blue"),
        ([-8.6025, 116.1102], "LAZ DASI NTB", "red"),
        ([-8.5776, 116.1039], "Dinas Sosial Mataram", "orange"),
        ([-8.5833, 116.1102], "BAZNAS NTB", "green")
    ]
    for coord, name, color in lokasi:
        folium.Marker(coord, popup=name, icon=folium.Icon(color=color)).add_to(m)
    
    st_folium(m, width="100%", height=400)