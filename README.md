# Sistem Pengukuran Dimensi Objek & Subjek Berbasis Stereo Vision

Proyek ini merupakan implementasi sistem *Computer Vision* (Pengolahan Citra & Visi Komputer) menggunakan konfigurasi **dual-camera (Stereo Vision)** untuk mengestimasi kedalaman ($Z$) serta mengukur dimensi dunia nyata (dalam sentimeter) dari subjek manusia (tinggi badan) dan objek 3D (panjang, lebar, tinggi) pada rekaman video.

## Struktur Direktori Proyek

```
pcv2/
├── 00_record.py
├── 01_stereo_calibration.py
├── 02_measure_video.py
├── 03_evaluation.py
├── stereo_calib_params.npz
├── verifikasi_rectification.png
├── hasil_disparity.png
├── hasil_pertama.png
├── hasil_kedua.png
├── pengukuran_tinggi.png
├── hasil_pengukuran.txt
├── .gitignore
└── README.md
```

## Alur Kerja & Cara Penggunaan

### 1. Kalibrasi Kamera Stereo (`01_stereo_calibration.py`)

Tahap ini bertujuan mencari parameter intrinsik masing-masing lensa, matriks rotasi ($R$) dan translasi ($T$) antar kedua kamera, serta matriks proyeksi ulang $Q$.

* **Konfigurasi:** Sesuaikan `CAM_ID_LEFT`, `CAM_ID_RIGHT`, `CHESSBOARD_SIZE = (8, 5)` (untuk papan pola $9 \times 6$ kotak), dan `SQUARE_SIZE_CM` sesuai ukuran fisik sisi kotak pada kertas kalibrasi.
* **Menjalankan Program:**
  ```
  python 01_stereo_calibration.py
  ```
* **Output:**
  * `stereo_calib_params.npz`: Menyimpan peta *undistort-rectify* (`map_l1`, `map_l2`, `map_r1`, `map_r2`) dan matriks $Q$.
  * `verifikasi_rectification.png`: Menampilkan pasangan gambar kiri dan kanan yang telah disejajarkan dengan garis horizontal hijau (*epipolar lines*) untuk memastikan fitur objek berada pada baris piksel ($y$) yang sama.

### 2. Perekaman Video Stereo (`00_record.py`) *(Opsional)*

Digunakan apabila ingin merekam video uji baru secara *real-time* dari dua kamera USB dalam format *side-by-side* ($1280 \times 480$ piksel).

```
python 00_record.py
```

* Tekan **`[R]`** untuk mulai/berhenti merekam, dan **`[Q]`** untuk keluar.

### 3. Pengukuran Dimensi pada Video (`02_measure_video.py`)

Memuat parameter kalibrasi untuk melakukan *rectification* pada setiap frame video, menghitung *disparity map* menggunakan algoritma **StereoSGBM**, memproyeksikan piksel ke ruang 3D (`cv2.reprojectImageTo3D`), dan menghitung jarak Euclidean antar titik ukur.

```
python 02_measure_video.py
```

**Kontrol Interaktif:**

| Tombol | Fungsi |
| ----- | ----- |
| **`SPACE`** | *Pause* / *Play* video untuk mengambil titik pengukuran |
| **`1`** | Mode ukur **Tinggi Subjek (Orang)** |
| **`2`** | Mode ukur **Panjang Objek** |
| **`3`** | Mode ukur **Lebar Objek** |
| **`4`** | Mode ukur **Tinggi Objek** |
| **`X`** | Menukar urutan frame kamera Kiri dan Kanan (*Swap L/R*) |
| **`C`** | Menghapus titik pengukuran pada mode yang sedang aktif |
| **`S`** | Menyimpan tangkapan layar hasil pengukuran, *disparity map*, dan laporan `.txt` |
| **`Q`** | Keluar dari program |

### 4. Evaluasi Akurasi (`03_evaluation.py`)

Membandingkan hasil pengukuran sistem (*stereo vision*) terhadap pengukuran manual (penggaris/meteran) untuk menghitung selisih absolut (cm), persentase kesalahan (*MAPE*), dan *Root Mean Square Error* (*RMSE*).

```
python 03_evaluation.py
```

## Hasil Pengujian & Analisis Artefak

Berdasarkan seluruh artefak keluaran yang tersimpan pada direktori proyek, tahapan eksekusi sistem menghasilkan luaran kuantitatif dan kualitatif sebagai berikut:

### 1. Hasil Kalibrasi & Rectification (`stereo_calib_params.npz` & `verifikasi_rectification.png`)

* Matriks intrinsik, koefisien distorsi lensa, rotasi ($R$), translasi ($T$), serta matriks proyeksi ulang $Q$ berhasil diekstraksi dan disimpan dalam `stereo_calib_params.npz` dengan nilai kalibrasi panjang fokus $f_x \approx 286,55\text{ px}$ dan *baseline* $B \approx 11,96\text{ cm}$.
* Pada `verifikasi_rectification.png`, citra dari kamera kiri dan kanan telah terbebas dari distorsi lengkungan lensa dan disejajarkan secara horizontal (*epipolar alignment*). Garis-garis hijau mendatar memotong fitur sudut papan catur maupun latar belakang pada baris ketinggian piksel ($y$) yang sama di kedua sisi, menandakan pasangan piksel siap dicocokkan oleh algoritma *stereo matching*.

### 2. Analisis Peta Kedalaman (`hasil_disparity.png`)

* **Zona Buta Tepi Kiri (*Invalid Disparity*):** Area biru tua polos selebar $128\text{ px}$ di sisi paling kiri merupakan area tanpa pasangan korespondensi akibat rentang pencarian `numDisparities = 128`, yang merupakan karakteristik normal pada algoritma `StereoSGBM`.
* **Stabilitas Permukaan Objek Bermotif:** Bagian kardus yang dipegang subjek menampilkan blok warna biru yang solid dan merata karena memiliki tekstur visual yang jelas, sehingga kedalaman permukaannya terbaca konsisten di kisaran $Z = 185,0 - 197,9\text{ cm}$.
* ***False Matching* pada Lantai dan Plafon:** Bercak warna merah, oranye, dan kuning di bagian paling atas (lampu plafon) serta bawah (lantai keramik putih polos/mengkilap) menunjukkan lonjakan *disparity* palsu akibat permukaan minim tekstur (*textureless*) dan pantulan cahaya (*specular reflection*).

### 3. Hasil Pengukuran Visual & Numerik (`hasil_pertama.png`, `hasil_kedua.png`, `pengukuran_tinggi.png`, `hasil_pengukuran.txt`)

Dengan mengaktifkan penukaran orientasi kamera (`Swap[X]: ON`), hasil rekonstruksi 3D dan pengukuran dimensi pada `hasil_kedua.png` tercatat sebagai berikut:

| Parameter Pengukuran | Hasil Program (cm) | Jarak Kedalaman $Z$ (cm) | Keterangan Hasil |
| ----- | ----- | ----- | ----- |
| **Tinggi Subjek (Orang)** | **165,79 cm** | $117,6\text{ cm}$ (rata-rata) | Mendekati tinggi manual ($168,00\text{ cm}$, galat $2,21\text{ cm}$ / $1,32\%$). Titik kepala terbaca pada $Z = 180\text{ cm}$, sedangkan titik kaki terbaca pada $Z = 55\text{ cm}$ akibat pantulan lantai. |
| **Panjang Objek** | **30,74 cm** | $197,9\text{ cm}$ | Diukur pada bidang permukaan depan objek pada jarak $\approx 1,98\text{ m}$. |
| **Lebar Objek** | **33,44 cm** | $190,6\text{ cm}$ | Permukaan bermotif menghasilkan estimasi kedalaman $Z$ yang stabil. |
| **Tinggi Objek** | **32,33 cm** | $185,0\text{ cm}$ | Konsisten pada rentang jarak $1,85 - 1,98\text{ m}$ dari kamera. |

![image](pengukuran_tinggi.png)
![image](hasil_kedua.png)
![image](hasil_disparity.png)

### 4. Faktor Teknis yang Memengaruhi Akurasi Sistem

* **Pengaruh Permukaan Minim Tekstur (*Textureless Surface*):** Algoritma pencocokan blok (*StereoSGBM*) mengandalkan variasi intensitas piksel antar blok. Pada area lantai keramik putih dan plafon yang homogen serta memantulkan cahaya, algoritma mengalami *false matching* sehingga titik kaki terbaca jauh lebih dekat ($Z = 55\text{ cm}$) dibandingkan posisi berdiri sebenarnya ($Z \approx 180\text{ cm}$).
* **Skala Proyeksi Kalibrasi ($f_x$ dan `SQUARE_SIZE_CM`):** Berdasarkan hubungan proyeksi antara piksel dan dimensi fisik, nilai panjang fokus terkalibrasi ($f_x \approx 286,55\text{ px}$) pada jarak objek $Z \approx 190\text{ cm}$ menghasilkan resolusi spasial sekitar $0,66\text{ cm/piksel}$, sehingga lebar objek $\approx 50\text{ px}$ terproyeksi menjadi $\approx 33\text{ cm}$. Ketepatan skala absolut dalam sentimeter bergantung langsung pada kesesuaian parameter `SQUARE_SIZE_CM` dengan ukuran fisik kotak papan catur saat kalibrasi, serta dapat dikalibrasi ulang menggunakan `SCALE_FACTOR`.
* **Sensitivitas Kedalaman di Tepi Objek (*Boundary Bleeding*):** Resolusi kedalaman ($\Delta Z$) menurun secara kuadratik seiring bertambahnya jarak subjek dari kamera. Pengambilan titik klik yang terlalu dekat dengan batas terluar objek berisiko mencampur nilai disparitas objek dengan latar belakang, sehingga titik ukur optimal ditempatkan sedikit masuk ke dalam permukaan objek yang bertekstur.