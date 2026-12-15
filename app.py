import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Gym Member Churn Prediction", page_icon="🏋️", layout="centered")
MODEL_PATH = Path(__file__).parent / "gym_churn_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("🏋️ Gym Member Churn Prediction")
st.caption("Aplikasi prediksi risiko member berhenti menggunakan layanan gym.")
st.info("Masukkan data member. Model Random Forest akan memperkirakan apakah member termasuk kelompok berisiko churn.")

with st.form("member_form"):
    st.subheader("Data Member")
    c1,c2=st.columns(2)
    with c1:
        age=st.number_input("Usia (tahun)", min_value=10, max_value=100, value=25)
        gender=st.selectbox("Gender", ["Male","Female"])
        membership=st.selectbox("Jenis Membership", ["Monthly","Quarterly","Yearly"])
        exercise=st.selectbox("Olahraga Favorit", ["Cardio","Cycling","Deadlifts","Elliptical","Planks","Pull-ups","Running","Squats","Treadmill","Weightlifting","Yoga"])
        visits=st.number_input("Kunjungan per bulan", min_value=0.0, max_value=60.0, value=12.0, step=1.0)
    with c2:
        duration=st.number_input("Rata-rata durasi workout (menit)", min_value=0, max_value=600, value=60)
        calories=st.number_input("Rata-rata kalori terbakar", min_value=0.0, max_value=5000.0, value=350.0)
        lifted=st.number_input("Total beban yang diangkat (kg)", min_value=0.0, max_value=100000.0, value=5000.0)
        member_days=st.number_input("Lama keanggotaan (hari)", min_value=0, max_value=10000, value=180)
        last_visit_days=st.number_input("Hari sejak kunjungan terakhir", min_value=0, max_value=3650, value=7)
    submitted=st.form_submit_button("Prediksi Churn", type="primary", use_container_width=True)

if submitted:
    row=pd.DataFrame([{
        'Age':float(age),'Gender':gender,'Membership_Type':membership,
        'Favorite_Exercise':exercise,'Avg_Workout_Duration_Min':int(duration),
        'Avg_Calories_Burned':float(calories),'Total_Weight_Lifted_kg':float(lifted),
        'Visits_Per_Month':float(visits),'Membership_Duration_Days':int(member_days),
        'Days_Since_Last_Visit':int(last_visit_days)
    }])
    model=load_model()
    pred=int(model.predict(row)[0])
    prob=float(model.predict_proba(row)[0,1])
    st.divider()
    st.subheader("Hasil Prediksi")
    st.metric("Probabilitas churn", f"{prob*100:.1f}%")
    if pred==1:
        st.error("Prediksi: Berisiko Churn (Yes)")
        st.write("Saran tindak lanjut: hubungi member, tanyakan kendala latihan, dan tawarkan program retensi yang sesuai.")
    else:
        st.success("Prediksi: Tidak terindikasi Churn (No)")
        st.write("Tetap pantau frekuensi kunjungan dan kepuasan member secara berkala.")
    st.caption("Hasil merupakan estimasi model, bukan kepastian. Gunakan sebagai alat bantu pengambilan keputusan.")
