import numpy as np

data_evaluasi = [
    {"parameter": "Tinggi Subjek (Orang)", "manual_cm": 168.0, "program_cm": 165.79},
    {"parameter": "Panjang Objek",         "manual_cm": 13.0,  "program_cm": 30.74},
    {"parameter": "Lebar Objek",           "manual_cm": 17.0,  "program_cm": 33.44},
    {"parameter": "Tinggi Objek",          "manual_cm": 23.5,  "program_cm": 32.33},
]

print("=" * 75)
print(f"{'Parameter':<25} | {'Manual (cm)':<12} | {'Program (cm)':<12} | {'Error (cm)':<10} | {'Error (%)'}")
print("=" * 75)

errors_pct = []
for item in data_evaluasi:
    manual = item["manual_cm"]
    prog = item["program_cm"]
    abs_err = abs(prog - manual)
    pct_err = (abs_err / manual) * 100.0
    errors_pct.append(pct_err)
    print(f"{item['parameter']:<25} | {manual:<12.2f} | {prog:<12.2f} | {abs_err:<10.2f} | {pct_err:.2f}%")

print("=" * 75)
print(f"Rata-rata Persentase Error (MAPE): {np.mean(errors_pct):.2f}%")
print(f"Akurasi Rata-rata Sistem         : {100.0 - np.mean(errors_pct):.2f}%")