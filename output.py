import time, statistics
from app import prediksi_banjir

args = ("Wilayah A - Kampung Melayu (Hilir)", 3.85, 88, 260, 0.45, "Jenuh", "Normal (Ada)")
prediksi_banjir(*args)  # pemanasan, tidak dihitung
waktu = []
for _ in range(20):
    t = time.perf_counter()
    prediksi_banjir(*args)
    waktu.append((time.perf_counter() - t) * 1000)
print(f"rata-rata {statistics.mean(waktu):.2f} ms, min {min(waktu):.2f}, maks {max(waktu):.2f}")