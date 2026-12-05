import time
import gradio as gr
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import shap

# 1. Data Historis Nyata Kejadian Cuaca & Banjir di Indonesia
data_nyata = [
    [3.85, 88, 260, 0.45, 1, 1], # Banjir Jakarta 1 Jan 2020
    [3.90, 92, 280, 0.50, 1, 1], # Puncak Ciliwung 1 Jan 2020
    [3.60, 82, 210, 0.40, 1, 1], # Banjir Feb 2020
    [3.15, 18, 205, 0.45, 1, 1], # Banjir Kiriman Feb 2021
    [3.55, 75, 195, 0.38, 1, 1], # Banjir Feb 2023
    [3.70, 84, 240, 0.42, 1, 1], # Banjir Semarang/Demak 2024
    [3.40, 68, 185, 0.35, 1, 1], # Banjir Makassar 2023
    [3.65, 81, 220, 0.41, 1, 1], # Banjir Nov 2022
    [1.40,  0,   0, 0.01, 0, 0],
    [1.65,  5,  12, 0.03, 0, 0],
    [2.10, 15,  30, 0.08, 0, 0],
    [2.65, 32,  55, 0.12, 0, 0],
    [2.80, 40,  70, 0.15, 0, 0],
    [2.45, 22,  45, 0.10, 1, 0],
    [2.95, 48,  85, 0.18, 0, 0],
    [1.80, 10,  20, 0.05, 0, 0],
    [2.30, 19,  35, 0.07, 0, 0],
    [2.75, 35,  60, 0.14, 0, 0],
]

kolom = ['TMA', 'hujan_1jam', 'hujan_6jam', 'laju_TMA', 'tanah_jenuh', 'banjir']
df_real = pd.DataFrame(data_nyata, columns=kolom)

np.random.seed(42)
aug_list = [df_real]
for _ in range(5):
    df_copy = df_real.copy()
    df_copy['TMA'] += np.random.normal(0, 0.08, len(df_real))
    df_copy['hujan_1jam'] = np.clip(df_copy['hujan_1jam'] + np.random.normal(0, 4, len(df_real)), 0, None)
    df_copy['hujan_6jam'] = np.clip(df_copy['hujan_6jam'] + np.random.normal(0, 10, len(df_real)), 0, None)
    df_copy['laju_TMA'] = np.clip(df_copy['laju_TMA'] + np.random.normal(0, 0.03, len(df_real)), 0, None)
    aug_list.append(df_copy)

dataset = pd.concat(aug_list, ignore_index=True)
X = dataset[['TMA', 'hujan_1jam', 'hujan_6jam', 'laju_TMA', 'tanah_jenuh']]
y = dataset['banjir']

model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
explainer = shap.TreeExplainer(model)

def prediksi_banjir(wilayah, tma, h1, h6, laju, tanah_str, sinyal_str):
    # taruh di awal fungsi prediksi_banjir
    TMA_MIN, TMA_MAX = 0.0, 6.0   # rentang_valid sensor; sesuaikan dan beri alasannya di laporan
    if not (TMA_MIN <= tma <= TMA_MAX):
        return ("⚠️ DATA SENSOR TIDAK VALID",
                f"TMA {tma} m di luar rentang valid ({TMA_MIN}-{TMA_MAX} m), data dibuang.",
                "Tidak ada peringatan dikirim; sensor ditandai bermasalah.",
                "-")
    start = time.time()
    tanah = 1 if tanah_str == "Jenuh" else 0
    input_df = pd.DataFrame([[tma, h1, h6, laju, tanah]], columns=X.columns)
    
    # 1. Inferensi Aturan Pakar (R1-R4)
    if tma > 3.5 and h1 > 80 and tanah == 1:
        status_rule = "BAHAYA (R4)"
        level_rule = 3
    elif tma > 3.0 and h1 > 50:
        status_rule = "SIAGA ORANYE (R3)"
        level_rule = 2
    elif tma > 2.5 or (20 <= h1 <= 50):
        status_rule = "SIAGA KUNING (R2)"
        level_rule = 1
    else:
        status_rule = "NORMAL (R1)"
        level_rule = 0

    # 2. Inferensi Machine Learning
    prob = model.predict_proba(input_df)[0][1]
    if prob >= 0.85:
        status_ml = f"BAHAYA ({prob*100:.1f}%)"
        level_ml = 3
    elif prob >= 0.60:
        status_ml = f"SIAGA ORANYE ({prob*100:.1f}%)"
        level_ml = 2
    elif prob >= 0.30:
        status_ml = f"SIAGA KUNING ({prob*100:.1f}%)"
        level_ml = 1
    else:
        status_ml = f"NORMAL ({prob*100:.1f}%)"
        level_ml = 0

    # 3. Fusi Konservatif (Ambil Status Tertinggi)
    level_akhir = max(level_rule, level_ml)
    nama_status = ["🟢 NORMAL", "🟡 SIAGA KUNING", "🟠 SIAGA ORANYE", "🔴 BAHAYA"][level_akhir]

    # 4. Pemicu Kanal Aksi (R5-R7)
    if level_akhir == 0:
        aksi = "Pemantauan rutin setiap 1 jam. Tidak ada peringatan dikirim."
    elif level_akhir in [1, 2]:
        aksi = "Aturan R5 Aktif: Notifikasi & peta risiko dikirim ke Dashboard Petugas BPBD."
    else:
        if sinyal_str == "Lemah / Mati Listrik":
            aksi = "Aturan R6 & R7 Aktif: Sinyal seluler terganggu! Otomatis membunyikan SIRENE BENDUNG & siaran RADIO KOMUNITAS + Dashboard BPBD. Estimasi luapan: 45–60 menit."
        else:
            aksi = "Aturan R6 Aktif: Mengirim SMS/Notifikasi Aplikasi darurat ke warga & membunyikan SIRENE + Dashboard BPBD. Estimasi luapan: 45–60 menit."

    # 5. Penjelasan SHAP
    shap_vals = explainer.shap_values(input_df)
    vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0, :, 1]
    penjelasan = "\n".join([f"• {f}: {v:+.4f}" for f, v in zip(X.columns, vals)])
    waktu_ms = (time.time() - start) * 1000

    return (
        f"{nama_status}\n(Waktu proses: {waktu_ms:.2f} ms)",
        f"• Aturan Pakar: {status_rule}\n• Prediksi ML: {status_ml}",
        aksi,
        penjelasan
    )

demo = gr.Interface(
    fn=prediksi_banjir,
    inputs=[
        gr.Dropdown(["Wilayah A - Kampung Melayu (Hilir)", "Wilayah B - Cisarua (Hulu)"], label="Lokasi Pantau", value="Wilayah A - Kampung Melayu (Hilir)"),
        gr.Slider(1.0, 15.0, value=3.85, step=0.05, label="Tinggi Muka Air / TMA (meter)"),
        gr.Slider(0, 120, value=88, step=1, label="Curah Hujan 1 Jam (mm)"),
        gr.Slider(0, 300, value=260, step=5, label="Akumulasi Hujan 6 Jam (mm)"),
        gr.Slider(0.0, 0.8, value=0.45, step=0.01, label="Laju Kenaikan Air (m/jam)"),
        gr.Radio(["Belum Jenuh", "Jenuh"], value="Jenuh", label="Kondisi Tanah Hulu"),
        gr.Radio(["Normal (Ada)", "Lemah / Mati Listrik"], value="Normal (Ada)", label="Status Jaringan Seluler")
    ],
    outputs=[
        gr.Textbox(label="Keputusan Akhir Sistem (Fusi Hybrid)"),
        gr.Textbox(label="Rincian Penalaran (Aturan vs Machine Learning)"),
        gr.Textbox(label="Tindakan & Kanal Peringatan Otomatis"),
        gr.Textbox(label="Penjelasan AI (Kontribusi Fitur SHAP)")
    ],
    title="Sistem Deteksi Dini Bencana Banjir Berbasis Hybrid AI (Kelompok 3)",
    description="Simulasi Interaktif Projek Akhir Matakuliah Kecerdasan Artifisial"
)

if __name__ == "__main__":
    demo.launch()