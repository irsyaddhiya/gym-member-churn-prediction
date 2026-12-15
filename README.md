# Gym Member Churn Prediction

Aplikasi Streamlit untuk prediksi risiko churn anggota gym menggunakan Random Forest dari proyek Machine Learning Part 1 dan Part 2.

## Struktur
- `app.py`: antarmuka pengguna dan proses prediksi.
- `gym_churn_model.joblib`: model Random Forest beserta preprocessing pipeline.
- `model_metadata.json`: informasi fitur dan parameter model.
- `requirements.txt`: dependensi.

## Menjalankan secara lokal
1. Install Python 3.10 atau lebih baru.
2. Buka terminal pada folder proyek.
3. Jalankan `pip install -r requirements.txt`.
4. Jalankan `streamlit run app.py`.
5. Buka alamat lokal yang ditampilkan Streamlit (biasanya http://localhost:8501).

## Deploy
Source code dapat diunggah ke repository GitHub. Untuk deployment mudah, hubungkan repository tersebut ke Streamlit Community Cloud dan pilih `app.py` sebagai main file.

## Model dan format file
Model Part 2 dibuat menggunakan scikit-learn, bukan PyTorch. Karena itu format yang benar untuk menyimpan seluruh pipeline preprocessing + model adalah `.joblib` (atau `.pkl`), bukan `.pth`. Jangan sekadar mengganti ekstensi file menjadi `.pth`, karena itu tidak mengubah format serialisasi. Jika dosen mewajibkan `.pth`, perlu konfirmasi apakah algoritma harus diimplementasikan ulang dengan PyTorch.

## Fitur input
Age, Gender, Membership_Type, Favorite_Exercise, Avg_Workout_Duration_Min, Avg_Calories_Burned, Total_Weight_Lifted_kg, Visits_Per_Month, Membership_Duration_Days, Days_Since_Last_Visit.

Identitas langsung seperti nama, nomor telepon, alamat, dan Member_ID tidak digunakan sebagai fitur. Prediksi adalah estimasi dan bukan kepastian. Validasi definisi operasional churn serta tanggal snapshot sebelum penggunaan operasional.
