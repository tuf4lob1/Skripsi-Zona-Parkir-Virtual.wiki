# Panduan Belajar Lengkap Seminar Hasil Skripsi
**Judul Skripsi:** Implementasi YOLO11n dan Poligon ROI untuk Estimasi Keterisian Zona Parkir Virtual Sepeda Motor Berbasis Citra Statis di Pelabuhan Semut Kota Ternate  
**Penulis:** Fatorahman A. Saadu (`07352211031`) — Program Studi Informatika, Universitas Khairun  

Dokumen ini adalah **pegangan utama persiapan Seminar Hasil** yang merangkum **seluruh isi program, fungsi setiap folder & file, cara menjalankan modul secara terpisah di terminal, cara kerja YOLO11n–Centroid–Poligon ROI, rumus matematika, angka kunci naskah Bab I–V, hingga simulasi 20 pertanyaan kritis dosen penguji**.

---

## Daftar Isi Cepat
1. [MODUL 1: Cara Kerja Sistem dari Awal sampai Akhir (YOLO11n, Centroid, & Poligon ROI)](#modul-1-cara-kerja-sistem-dari-awal-sampai-akhir-yolo11n-centroid--poligon-roi)
2. [MODUL 2: Penjelasan Lengkap Setiap Folder dan File Proyek](#modul-2-penjelasan-lengkap-setiap-folder-dan-file-proyek)
3. [MODUL 3: Bedah Tuntas Setiap File Kode Python (`src/` dan `app.py`)](#modul-3-bedah-tuntas-setiap-file-kode-python-src-dan-apppy)
4. [MODUL 4: Cara Menjalankan Evaluasi & Modul ROI/YOLO Secara Terpisah di Terminal](#modul-4-cara-menjalankan-evaluasi--modul-roiyolo-secara-terpisah-di-terminal)
5. [MODUL 5: Ringkasan Angka Kunci & Keselarasan Gambar Naskah (Bab I – Bab V)](#modul-5-ringkasan-angka-kunci--keselarasan-gambar-naskah-bab-i--bab-v)
6. [MODUL 6: Rumus Matematika & Simulasi Hitung Manual (Persiapan Papan Tulis)](#modul-6-rumus-matematika--simulasi-hitung-manual-persiapan-papan-tulis)
7. [MODUL 7: Bank 20 Pertanyaan Kritis Dosen Penguji & Jawaban Tegas](#modul-7-bank-20-pertanyaan-kritis-dosen-penguji--jawaban-tegas)
8. [MODUL 8: Urutan Demo Program 5 Menit Saat Seminar Hasil](#modul-8-urutan-demo-program-5-menit-saat-seminar-hasil)

---

## MODUL 1: Cara Kerja Sistem dari Awal sampai Akhir (YOLO11n, Centroid, & Poligon ROI)

Secara garis besar, sistem Anda bekerja dalam **5 tahap berurutan** yang menghubungkan Bab III (Metodologi) dan Bab IV (Hasil & Pembahasan) langsung ke kode Python:

```text
[1. Citra Statis Masuk] (.jpg / .png)
         │
         ▼
[2. Deteksi YOLO11n] (src/detector.py + models/best.pt)
    -> Menghasilkan kotak bounding box [x1, y1, x2, y2] & skor confidence (>= 0.35)
         │
         ▼
[3. Hitung Titik Pusat / Centroid] (src/detector.py -> calculate_centroid)
    -> Mengubah tiap kotak motor menjadi 1 titik koordinat (Cx, Cy)
         │
         ▼
[4. Pemetaan Poligon ROI & Point-in-Polygon] (src/roi_evaluator.py + config/roi_presets.json)
    -> Menyesuaikan skala poligon Zona_01..Zona_05 ke resolusi foto
    -> Mengecek apakah titik (Cx, Cy) berada di dalam poligon dengan Shapely: polygon.covers(point)
    -> >= 1 titik centroid = "Terisi" (Occupied) | 0 titik centroid = "Kosong" (Vacant)
         │
         ▼
[5. Visualisasi OpenCV & Antarmuka Streamlit] (src/visualizer.py + app.py)
    -> Menggambar poligon Hijau (Terisi) / Merah (Kosong), kotak motor, titik centroid, & persentase keterisian
```

### Konsep Inti 3 Komponen Utama yang Wajib Anda Pahami

#### A. Bagaimana YOLO11n Bekerja pada Sistem Anda?
1. **Peran YOLO11n:** Bertugas sebagai **pendeteksi objek (*object detector*) satu kelas (`motor`)**. Inputnya adalah matriks piksel gambar, dan keluarannya adalah daftar kotak pembatas (*bounding box*) `[x1, y1, x2, y2]` beserta nilai keyakinan (*confidence score* `0.00–1.00`).
2. **Arsitektur Singkat YOLO11n (Bab II):** Terdiri atas 3 bagian utama:
   - **Backbone:** Mengekstrak fitur visual dari citra (garis tepi, tekstur roda, bodi motor, spion/stang) menggunakan blok `C3k2` dan `C2PSA` (*Spatial Attention* yang membantu model fokus pada bagian motor meskipun terhalang sebagian/*occlusion*).
   - **Neck (PANet/FPN):** Menggabungkan fitur dari berbagai skala (kecil, sedang, besar) agar motor yang agak jauh maupun dekat sama-sama terdeteksi.
   - **Head:** Memprediksi posisi kotak `[x1, y1, x2, y2]` dan skor kelas `motor` secara langsung (*one-stage anchor-free detector*), lalu menyaring kotak bertumpuk menggunakan **NMS (*Non-Maximum Suppression*)**.
3. **Kenapa varian `n` (*Nano*)?** Varian paling ringan dan cepat dari keluarga YOLO11 (~2,6 juta parameter), sehingga sangat responsif dijalankan pada laptop biasa (CPU) melalui Streamlit tanpa memerlukan komputer berspesifikasi server.
4. **Apa yang terjadi saat `imgsz=640` padahal foto asli `2400 × 1792`?**  
   Di balik layar, pustaka `Ultralytics` mengecilkan salinan gambar secara proporsional (*letterbox resize*) ke lebar `640` piksel agar sesuai ukuran input jaringan saraf saat pelatihan. Setelah jaringan selesai menebak posisi kotak, **Ultralytics otomatis mengembalikan (menskalakan balik) koordinat `[x1, y1, x2, y2]` ke ukuran piksel foto asli (`2400 × 1792`)**. Itulah sebabnya koordinat *centroid* Anda angkanya ribuan (misal `(1577, 1229)`), bukan di bawah `640`.

#### B. Bagaimana Titik *Centroid* Bekerja dan Mengapa Penting?
- *Bounding box* adalah area empat persegi panjang dari sudut kiri-atas `(x1, y1)` ke kanan-bawah `(x2, y2)`.
- Jika sistem mengecek keterisian zona memakai seluruh kotak *bounding box*, satu sepeda motor yang diparkir agak miring di dekat perbatasan zona akan menyentuh **dua zona sekaligus** (menyebabkan *double counting*).
- Dengan mereduksi kotak menjadi **satu titik pusat (*centroid*)** $(C_x, C_y)$ tepat di tengah bodi motor, **1 motor dijamin hanya merepresentasikan 1 posisi titik** dan hanya masuk ke 1 zona parkir.

#### C. Bagaimana Poligon ROI (*Region of Interest*) & *Shapely* Bekerja?
1. **Apa itu Poligon ROI?** Area bidang tertutup bersudut banyak (pada sistem ini memakai **4 titik sudut / trapesium**) yang membatasi ruang parkir virtual `Zona_01` sampai `Zona_05` pada lantai parkir Pelabuhan Semut.
2. **Mengapa disimpan di `config/roi_presets.json` per *Framing*?** Karena area parkir sepanjang $\pm 50$ meter diambil dari 5 titik kamera berbeda (`Framing_Titik_1` s.d. `Framing_Titik_5`). Setiap titik kamera punya posisi perspektif lantai dan pilar tembok yang sedikit berbeda, sehingga masing-masing memiliki 5 poligon terkalibrasi pada resolusi acuan `1920 × 1080`.
3. **Bagaimana pengecekan *Point-in-Polygon* dilakukan?** Menggunakan pustaka geometri **`Shapely`**:
   - Koordinat 4 sudut zona diubah menjadi objek `Polygon(scaled_coords)`.
   - Koordinat *centroid* motor diubah menjadi objek `Point(cx, cy)`.
   - Fungsi `polygon.covers(point)` dipanggil untuk menguji apakah titik berada **di dalam** atau **tepat pada garis tepi** poligon.
   - Jika minimal ada 1 titik di dalam poligon (`motor_count >= 1`), status zona menjadi **`Terisi`**. Jika `0`, status zona menjadi **`Kosong`**.

---

## MODUL 2: Penjelasan Lengkap Setiap Folder dan File Proyek

Berikut struktur utuh direktori proyek Anda di `d:\Unkhair_Informatika\Semester 8\Program Skripsi`:

```text
Program Skripsi/
├── .streamlit/
│   └── config.toml                         # Pengaturan tema terang (light theme) & warna Streamlit
├── .venv/                                  # Virtual environment Python (tempat pustaka terinstal)
├── config/
│   └── roi_presets.json                    # Koordinat poligon Zona_01..Zona_05 untuk 5 titik framing
├── models/
│   └── best.pt                             # Bobot model YOLO11n hasil pelatihan terbaik (100 epoch)
├── src/                                    # Folder paket kode inti (backend logika sistem)
│   ├── __init__.py                         # Penanda bahwa folder src/ adalah package Python
│   ├── detector.py                         # Modul deteksi YOLO11n & perhitungan titik centroid
│   ├── roi_evaluator.py                    # Modul penskalaan poligon ROI & uji Point-in-Polygon Shapely
│   ├── visualizer.py                       # Modul penggambaran poligon warna, bbox, & centroid (OpenCV)
│   ├── evaluate_yolo_test.py               # Modul evaluasi metrik YOLO11n pada 55 citra data test
│   └── evaluate_zones.py                   # Modul evaluasi Confusion Matrix 275 zona terhadap Ground Truth
├── data/                                   # Folder seluruh data pengujian & hasil evaluasi
│   ├── data_test.yaml                      # Konfigurasi path data uji & nama kelas ('motor') untuk YOLO
│   ├── ground_truth_zona.csv               # Kunci jawaban status aktual 275 zona (55 citra x 5 zona)
│   ├── test_images/                        # 55 citra data test beserta file label YOLO (.txt)
│   │   ├── Framing_Titik_1/                # 11 citra (.jpg) + 11 label anotasi (.txt) Titik 1
│   │   ├── Framing_Titik_2/                # 11 citra (.jpg) + 11 label anotasi (.txt) Titik 2
│   │   ├── Framing_Titik_3/                # 11 citra (.jpg) + 11 label anotasi (.txt) Titik 3
│   │   ├── Framing_Titik_4/                # 11 citra (.jpg) + 11 label anotasi (.txt) Titik 4
│   │   └── Framing_Titik_5/                # 11 citra (.jpg) + 11 label anotasi (.txt) Titik 5
│   └── hasil_evaluasi_yolo_test/           # Output resmi evaluasi YOLO11n pada data test & gambar Bab IV
│       ├── metrik_yolo_test.json           # Angka Precision, Recall, mAP@50, mAP@50-95 (Tabel 4.9)
│       ├── BoxPR_curve.png                 # Grafik Precision-Recall Curve (Gambar 4.4)
│       ├── BoxF1_curve.png                 # Grafik F1-Confidence Curve (bukti sweet spot conf 0.35-0.50)
│       ├── BoxP_curve.png                  # Grafik Precision-Confidence Curve
│       ├── BoxR_curve.png                  # Grafik Recall-Confidence Curve
│       ├── confusion_matrix.png            # Confusion matrix deteksi objek bawaan Ultralytics
│       ├── confusion_matrix_normalized.png # Confusion matrix ternormalisasi bawaan Ultralytics
│       ├── val_batch0..2_labels/pred.jpg   # Perbandingan visual label asli vs prediksi batch uji
│       ├── Gambar_4_6_Centroid_dan_Poligon.jpg # Visualisasi khusus Gambar 4.6 naskah Bab IV
│       └── Gambar_4_7_Estimasi_Status_Zona.jpg # Visualisasi khusus Gambar 4.7 naskah Bab IV
├── app.py                                  # File utama aplikasi web antarmuka Streamlit
├── jalankan_aplikasi.bat                   # Pintasan klik-dua-kali di Windows untuk membuka aplikasi
├── requirements.txt                        # Daftar 6 pustaka Python sesuai Subbab 2.6 naskah
└── PANDUAN_BELAJAR_SEMINAR.md              # Dokumen panduan belajar seminar hasil ini
```

### Penjelasan Detail File-File Data & Konfigurasi Penting

1. **`models/best.pt`**
   - File biner PyTorch hasil pelatihan terbaik (*best checkpoint*) model `YOLO11n` selama 100 *epoch* di Ultralytics Platform menggunakan GPU NVIDIA Tesla T4 pada 440 citra *training* dan 55 citra *validation*.
2. **`config/roi_presets.json`**
   - File JSON berisi 5 objek utama: `Framing_Titik_1` s.d. `Framing_Titik_5`.
   - Masing-masing menyimpan `"image_resolution": [1920, 1080]` dan `"zones"` berisi `Zona_01` s.d. `Zona_05`. Setiap zona memiliki **4 pasang koordinat `[x, y]`** berurutan: `[kiri-atas, kanan-atas, kanan-bawah, kiri-bawah]`.
3. **`data/test_images/Framing_Titik_1..5/*.jpg` dan `*.txt`**
   - Berisi total **55 citra data *test*** (masing-masing titik *framing* ada **11 citra**, $5 \times 11 = 55$ citra).
   - Setiap foto `.jpg` didampingi file `.txt` bernama sama dalam format standar YOLO: `kelas x_center y_center width height` (nilai ternormalisasi `0.0` s.d. `1.0`).
   - **Fakta Penting 4 Citra Kosong:** Di dalam 55 citra uji ini terdapat **4 citra parkir kosong tanpa sepeda motor** yang file `.txt`-nya berukuran `0 byte` (kosong), yaitu:
     1. `titik1_img03.jpg` (`Framing_Titik_1`)
     2. `titik2_img02.jpg` (`Framing_Titik_2`)
     3. `titik4_img03.jpg` (`Framing_Titik_4`)
     4. `titik5_img04.jpg` (`Framing_Titik_5`)  
     *(Keempat citra kosong ini berhasil dideteksi `0 motor` dan `5/5 Zona Kosong` dengan akurasi 100% oleh sistem Anda!)*
4. **`data/data_test.yaml`**
   - File konfigurasi 6 baris yang dibaca oleh Ultralytics saat menjalankan `model.val(..., split="test")`. Menunjuk lokasi `test: test_images` dan mendefinisikan kelas `0: motor`.
5. **`data/ground_truth_zona.csv`**
   - Tabel kebenaran aktual (*ground truth*) manual untuk menguji keterisian zona.
   - Berisi **275 baris data** ($55 \text{ citra} \times 5 \text{ zona}$) plus 1 baris judul kolom: `nama_file, kelompok_framing, skenario_kepadatan, zona_id, status_aktual, jumlah_motor_aktual`.
6. **`data/hasil_evaluasi_yolo_test/metrik_yolo_test.json`**
   - Menyimpan hasil angka pengujian `evaluate_yolo_test.py` agar Tab 2 di `app.py` dapat menampilkan metrik YOLO11n secara instan tanpa harus mengulang validasi berat setiap kali halaman web dibuka.
7. **`requirements.txt`**
   - Berisi tepat **6 pustaka inti** yang tertulis di Bab II Subbab 2.6: `ultralytics`, `opencv-python`, `shapely`, `streamlit`, `pandas`, dan `numpy`.
8. **`.streamlit/config.toml` & `jalankan_aplikasi.bat`**
   - `config.toml` memastikan tampilan Streamlit selalu bertema terang (*light mode*) yang bersih dan rapi di komputer mana pun.
   - `jalankan_aplikasi.bat` memanggil `streamlit.exe run app.py` di dalam `.venv` hanya dengan klik dua kali.

---

## MODUL 3: Bedah Tuntas Setiap File Kode Python (`src/` dan `app.py`)

Pelajari isi tiap file Python berikut agar jika penguji meminta Anda membuka kode sumber di VS Code, Anda tahu persis fungsi tiap bagiannya.

---

### 1. `src/detector.py` (81 Baris) — Deteksi Motor & Titik Centroid
File ini membungkus model YOLO11n ke dalam kelas `MotorcycleDetector`:
- **`DEFAULT_MODEL_PATH` (Baris 12):** Menunjuk otomatis ke `models/best.pt`.
- **`__init__(self, model_path)` (Baris 18–24):** Mengecek apakah `best.pt` ada; jika ada, memuat model dengan `self.model = YOLO(str(self.model_path))`.
- **`calculate_centroid(bbox)` (Baris 27–35):** Fungsi statis penerapan Persamaan (2.1) & (4.1):
  ```python
  x1, y1, x2, y2 = bbox
  cx = int((x1 + x2) / 2)
  cy = int((y1 + y2) / 2)
  return (cx, cy)
  ```
- **`detect(self, image, conf_threshold=0.35, imgsz=640)` (Baris 37–81):**
  1. Menjalankan prediksi: `self.model.predict(source=image, conf=conf_threshold, imgsz=imgsz, verbose=False)`.
  2. Mengambil koordinat kotak piksel asli (`boxes.xyxy`), nilai keyakinan (`boxes.conf`), dan ID kelas (`boxes.cls`), lalu memindahkannya dari tensor PyTorch ke array NumPy (`.cpu().numpy()`).
  3. Melakukan perulangan untuk setiap motor yang terdeteksi, membulatkan `[x1, y1, x2, y2]`, menghitung `centroid`, dan mengembalikan `List[Dict]` dengan struktur:
     ```python
     {
         "id": idx,                # Nomor urut motor (1, 2, 3, ...)
         "bbox": [x1, y1, x2, y2], # Koordinat kotak piksel
         "confidence": float(conf),# Skor keyakinan (misal 0.864)
         "centroid": (cx, cy),     # Titik tengah motor (misal (1577, 1229))
         "class_id": 0,
         "class_name": "motor",
     }
     ```

---

### 2. `src/roi_evaluator.py` (122 Baris) — Poligon ROI & Point-in-Polygon
File ini murni mengurus geometri poligon tanpa ketergantungan pada YOLO (modular):
- **`load_roi_presets(presets_path)` (Baris 15–21):** Membaca `config/roi_presets.json` menjadi *dictionary* Python.
- **`scale_polygon_coords(coords, ref_resolution, target_resolution)` (Baris 24–45):**
  - Menghitung rasio `scale_x = target_w / ref_w` dan `scale_y = target_h / ref_h`.
  - Mengalikan tiap titik sudut poligon preset (`1920 × 1080`) agar pas dengan ukuran citra asli (misal `2400 × 1792`). Jika ukurannya sudah sama, koordinat langsung dipakai tanpa dihitung ulang.
- **`evaluate_parking_zones(detections, framing_config, image_resolution)` (Baris 48–122):**
  1. Mengatur awal `det["assigned_zone"] = None` pada semua deteksi motor.
  2. Melakukan *loop* untuk setiap zona (`Zona_01` s.d. `Zona_05`):
     - Menskalakan koordinat poligon dengan `scale_polygon_coords(...)`.
     - Membentuk poligon geometri: `polygon = Polygon(scaled_coords)`.
     - Mengecek setiap motor: `point = Point(cx, cy)` lalu **`if polygon.covers(point):`**.
     - Jika `True`, titik dimasukkan ke daftar `centroids_inside`, dan `det["assigned_zone"] = zone_id` dicatat agar visualisasi tahu motor tersebut berada di dalam zona parkir.
  3. Menentukan status zona biner:
     - `motor_count = len(centroids_inside)`
     - `is_occupied = motor_count >= 1`
     - Status: `"Terisi"` jika `is_occupied == True`, `"Kosong"` jika `False`.
  4. Menghitung ringkasan keseluruhan citra: `occupied_zones`, `vacant_zones`, dan persentase keterisian `occupancy_rate_pct = (occupied_zones / total_zones) * 100.0`.

---

### 3. `src/visualizer.py` (171 Baris) — Penggambaran Visualisasi OpenCV
Bertugas menggambar hasil deteksi & evaluasi ke atas foto:
- **Catatan Warna BGR (Baris 11–19):** Pustaka `OpenCV` membaca warna dengan urutan **Blue-Green-Red (BGR)**, bukan RGB. Maka `(0, 200, 0)` adalah Hijau (*Terisi*) dan `(0, 80, 255)` adalah Merah/Oranye (*Kosong*).
- **`_draw_label_badge(...)` (Baris 22–47):** Fungsi bantu untuk membuat kotak latar belakang teks (`Z03 Terisi (2)` atau `motor 0.86`) serta menjaga agar teks tidak terpotong keluar pinggir gambar.
- **`draw_parking_visualization(...)` (Baris 50–170):**
  1. Menghitung `scale_factor = w_img / 1600.0` agar ketebalan garis dan ukuran teks otomatis proporsional baik di foto kecil maupun foto resolusi tinggi `2400 × 1792`.
  2. **Layer 1 (Isian Poligon Transparan):** Menggambar poligon penuh pada kanvas salinan `overlay` dengan `cv2.fillPoly`, lalu mencampurnya dengan gambar asli memakai **`cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)`** sehingga aspal dan bodi motor di balik warna poligon tetap terlihat jelas.
  3. **Layer 2 (Garis Tepi & Titik Sudut Poligon):** Menggambar garis batas tegas dengan `cv2.polylines` dan bulatan kecil di ke-4 titik sudut trapesium.
  4. **Layer 3 (Bounding Box & Centroid):** Jika *toggle* aktif, menggambar kotak motor `cv2.rectangle` (hijau terang jika di dalam zona, biru muda/cyan jika motor berada di luar zona ROI!) dan menggambar titik *centroid* kuning bercincin merah dengan dua `cv2.circle`.
  5. **Layer 4 (Badge Label Zona):** Menulis label seperti `Z01 Kosong`, `Z03 Terisi (2)` tepat di atas tengah tiap poligon.

---

### 4. `src/evaluate_yolo_test.py` (95 Baris) — Pengujian Model YOLO11n di Data Test
Mengukur kualitas murni model detektor objek `best.pt` pada 55 citra data *test* (sebelum masuk ke poligon ROI):
- **`load_saved_yolo_test_metrics()` (Baris 22–26):** Membaca file JSON hasil evaluasi jika sudah tersedia.
- **`run_yolo_test_evaluation(imgsz=640, batch=16)` (Baris 29–91):**
  - Memanggil fungsi resmi Ultralytics: `metrics = model.val(data=str(DATA_TEST_YAML), split="test", imgsz=640, batch=16, plots=True)`.
  - Mengambil 4 metrik standar Bab III/IV: `metrics.box.mp` (*Mean Precision*), `metrics.box.mr` (*Mean Recall*), `metrics.box.map50` (*mAP@50*), dan `metrics.box.map` (*mAP@50-95*).
  - Menyimpan angka tersebut ke `data/hasil_evaluasi_yolo_test/metrik_yolo_test.json` sekaligus menghasilkan kurva `BoxPR_curve.png`, `BoxF1_curve.png`, dll.

---

### 5. `src/evaluate_zones.py` (357 Baris) — Pengujian Sistem 275 Zona (Confusion Matrix)
Mengukur ketepatan sistem secara utuh (YOLO11n + Centroid + Poligon ROI) dibandingkan pengamatan manual manusia (`data/ground_truth_zona.csv`):
- **`infer_framing_group(filename, available_presets)` (Baris 25–33):** Mengenali otomatis nama file berawalan `titik1_` $\rightarrow$ `Framing_Titik_1`, dst.
- **`classify_density_scenario(occupied_zones_count)` (Baris 36–47):** Mengelompokkan kepadatan sesuai Subbab 4.5.2: `<= 1` zona terisi = **Sepi**, `2–3` zona = **Sedang**, `4–5` zona = **Padat**.
- **`compute_confusion_metrics(df_eval)` (Baris 63–105):** Menghitung jumlah **TP, TN, FP, FN** serta **Akurasi Zona, Precision Zona, dan Recall Zona**.
- **`run_batch_evaluation(...)` (Baris 125–326):**
  - Membaca `ground_truth_zona.csv` (55 citra, 275 baris zona).
  - Untuk setiap citra: membaca file gambar dari `data/test_images/`, menjalankan `detector.detect(...)`, menjalankan `evaluate_parking_zones(...)`, lalu mencocokkan `status_estimasi` dengan `status_aktual` zona demi zona.
  - Menyusun otomatis tabel-tabel yang persis sama dengan naskah Bab IV:
    - `overall`: Ringkasan Confusion Matrix keseluruhan (**Tabel 4.10**).
    - `df_rekap_bab4`: Rekap per *Framing* Titik 1–5 + per Kepadatan Sepi/Sedang/Padat + Total (**Tabel 4.11**).
    - `df_errors`: Daftar 6 kasus kesalahan *False Positive* (**Tabel 4.12**).
    - `df_per_image`: Rincian per 55 citra uji.
- **`main()` (Baris 329–354):** Menyediakan antarmuka baris perintah (*CLI*) dengan argumen `--gt` dan `--conf` agar skrip ini bisa dijalankan mandiri lewat terminal.

---

### 6. `app.py` (763 Baris) — Antarmuka Web Interaktif Streamlit
Menyatukan seluruh modul di `src/` ke dalam tampilan web 2 Tab:
- **Caching Pintar (Baris 354–361):**
  - `@st.cache_resource` pada `get_detector()`: Memastikan model `models/best.pt` **hanya dimuat 1 kali ke memori** saat pertama dipakai, sehingga saat Anda menggeser *slider* atau mengganti *toggle*, aplikasi merespons dalam hitungan milidetik.
  - `@st.cache_data` pada `get_cached_batch_evaluation()`: Menyimpan hasil evaluasi 55 citra uji di Tab 2 agar berpindah tab tidak mengulang komputasi dari awal.
- **Tab 1 — `Inspeksi Zona` (Baris 471–640):**
  - **Saat baru dibuka:** `uploaded_file` bernilai `None`, sehingga Panel Tengah menampilkan kotak *Menunggu Input Citra Statis* dan Panel Kanan menampilkan `render_empty_right_panel_html()` (`0%`, `Belum Diuji`).
  - **Saat foto diunggah:** Sistem membaca byte foto menjadi matriks BGR OpenCV (`cv2.imdecode`), mendeteksi otomatis `Titik 1..5` dari nama file (`infer_framing_group`), menjalankan `detector.detect()` $\rightarrow$ `evaluate_parking_zones()` $\rightarrow$ `draw_parking_visualization()`, lalu mengubah `BGR` ke `RGB` (`cv2.cvtColor`) untuk ditampilkan di `st.image(...)`.
  - **Panel Kanan:** Menampilkan persentase keterisian, 4 kartu ringkasan (`Motor Terdeteksi`, `Jumlah Zona`, `Zona Terisi`, `Zona Kosong`), daftar status `Zona 01`–`Zona 05`, dan *expander* tabel `Koordinat Centroid`.
- **Tab 2 — `Evaluasi Pengujian` (Baris 644–760):**
  - Bagian 1 memuat `metrik_yolo_test.json` & `BoxPR_curve.png` (Tabel 4.9 & Gambar 4.4).
  - Bagian 2 memuat hasil `get_cached_batch_evaluation()` untuk menampilkan *Confusion Matrix* 275 zona (Tabel 4.10), Rekapitulasi Status Zona (Tabel 4.11), Daftar 6 Kasus Kesalahan (Tabel 4.12), serta Rekap 55 Citra Uji.

---

## MODUL 4: Cara Menjalankan Evaluasi & Modul ROI/YOLO Secara Terpisah di Terminal

Dosen penguji kadang menguji penguasaan kode Anda dengan berkata:  
> *"Coba tutup dulu web Streamlit-nya. Jalankan evaluasi atau tes modul YOLO dan ROI-nya secara terpisah lewat terminal!"*

Buka **PowerShell / Terminal** di folder proyek (`d:\Unkhair_Informatika\Semester 8\Program Skripsi`), lalu gunakan perintah-perintah di bawah ini.

---

### 1. Menjalankan Aplikasi Web Streamlit Utuh
- **Cara paling cepat (klik 2x dari File Explorer):** Klik dua kali file `jalankan_aplikasi.bat`.
- **Cara lewat Terminal PowerShell:**
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py
  ```

---

### 2. Menjalankan Evaluasi Confusion Matrix 275 Zona Secara Terpisah (`evaluate_zones.py`)
Perintah ini menguji seluruh **55 citra uji (275 zona)** tanpa membuka Streamlit dan langsung mencetak **Tabel 4.10, Tabel 4.11, dan Tabel 4.12** di layar terminal:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_zones
```

- **Jika penguji meminta uji coba ambang *confidence* lain secara langsung dari terminal** (misalnya `0.50` atau `0.25`), cukup tambahkan argumen `--conf`:
  ```powershell
  .\.venv\Scripts\python.exe -m src.evaluate_zones --conf 0.50
  ```
- **Contoh Output Terminal (`--conf 0.35`):**
  ```text
  ========================================================================
  HASIL EVALUASI CONFUSION MATRIX TINGKAT ZONA (BAB IV SKRIPSI)
  ========================================================================
  Total Citra Uji   : 55 citra
  Total Sampel Zona : 275 zona
  TP: 164, TN: 105, FP: 6, FN: 0
  Akurasi Zona      : 97.82%
  Precision Zona    : 96.47%
  Recall Zona       : 100.00%
  ========================================================================
  ```

---

### 3. Menjalankan Evaluasi Model Deteksi YOLO11n Secara Terpisah (`evaluate_yolo_test.py`)
Perintah ini menguji khusus **model YOLO11n (`models/best.pt`)** terhadap **247 kotak anotasi asli** pada 55 citra data *test* (tanpa melibatkan Poligon ROI sama sekali), memperbarui `metrik_yolo_test.json` dan grafik kurva di `data/hasil_evaluasi_yolo_test/`:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_yolo_test
```

- **Contoh Output Terminal:**
  ```text
  ============================================================
  HASIL PENGUJIAN MODEL YOLO11n PADA 55 CITRA DATA TEST
  ============================================================
  Precision  : 98.72% (0.9872)
  Recall     : 100.00% (1.0000)
  mAP@50     : 99.47% (0.9947)
  mAP@50-95  : 75.52% (0.7552)
  ============================================================
  ```

---

### 4. Menjalankan Deteksi YOLO11n & Centroid Saja Secara Terpisah (`src/detector.py`)
Jika penguji ingin melihat keluaran mentah detektor YOLO11n pada 1 foto (misal `titik1_img07.jpg` yang dipakai pada Tabel 4.5 naskah) **sebelum masuk ke ROI**:

```powershell
.\.venv\Scripts\python.exe -c "import cv2; from src.detector import MotorcycleDetector; img = cv2.imread('data/test_images/Framing_Titik_1/titik1_img07.jpg'); dets = MotorcycleDetector().detect(img, conf_threshold=0.35); [print(d) for d in dets]"
```

- **Output yang muncul (persis sama dengan Tabel 4.5 Naskah Bab IV!):**
  ```text
  {'id': 1, 'bbox': [1412, 973, 1742, 1486], 'confidence': 0.8640..., 'centroid': (1577, 1229), 'class_id': 0, 'class_name': 'motor'}
  {'id': 2, 'bbox': [1191, 974, 1470, 1530], 'confidence': 0.8632..., 'centroid': (1330, 1252), 'class_id': 0, 'class_name': 'motor'}
  {'id': 3, 'bbox': [981, 997, 1205, 1562], 'confidence': 0.8449..., 'centroid': (1093, 1279), 'class_id': 0, 'class_name': 'motor'}
  ```

---

### 5. Menjalankan Poligon ROI (`src/roi_evaluator.py`) Saja Secara Terpisah (Murni Tanpa YOLO!)
Karena kode Anda modular, Anda bisa membuktikan bahwa modul **Poligon ROI (`roi_evaluator.py`) bekerja mandiri** hanya dengan memberinya titik koordinat *centroid* buatan/manual tanpa menjalankan YOLO sama sekali:

```powershell
.\.venv\Scripts\python.exe -c "from src.roi_evaluator import load_roi_presets, evaluate_parking_zones; presets = load_roi_presets(); dummy_dets = [{'id': 1, 'centroid': (1577, 1229)}, {'id': 2, 'centroid': (1330, 1252)}, {'id': 3, 'centroid': (1093, 1279)}]; res = evaluate_parking_zones(dummy_dets, presets['Framing_Titik_1'], (2400, 1792)); print('Keterisian:', res['occupancy_rate_pct'], '%'); [print(z, info['status'], info['motor_count'], 'motor') for z, info in res['zones'].items()]"
```

- **Output yang muncul (persis sama dengan Tabel 4.6 Naskah Bab IV!):**
  ```text
  Keterisian: 40.0 %
  Zona_01 Kosong 0 motor
  Zona_02 Kosong 0 motor
  Zona_03 Terisi 2 motor
  Zona_04 Terisi 1 motor
  Zona_05 Kosong 0 motor
  ```

---

### 6. Menjalankan Gabungan YOLO + ROI + Simpan Gambar Hasil Tanpa Streamlit (`visualizer.py`)
Jika diminta memproses 1 gambar dan langsung menyimpan hasil gambarnya ke file `.jpg` lewat terminal:

```powershell
.\.venv\Scripts\python.exe -c "import cv2; from src.detector import MotorcycleDetector; from src.roi_evaluator import load_roi_presets, evaluate_parking_zones; from src.visualizer import draw_parking_visualization; img = cv2.imread('data/test_images/Framing_Titik_1/titik1_img07.jpg'); dets = MotorcycleDetector().detect(img, 0.35); res = evaluate_parking_zones(dets, load_roi_presets()['Framing_Titik_1'], (img.shape[1], img.shape[0])); out = draw_parking_visualization(img, dets, res); cv2.imwrite('hasil_tes_mandiri.jpg', out); print('Berhasil disimpan ke hasil_tes_mandiri.jpg')"
```

---

## MODUL 5: Ringkasan Angka Kunci & Keselarasan Gambar Naskah (Bab I – Bab V)

### A. Tabel Contekan Angka Kunci Skripsi (Wajib Hafal!)

| Aspek Penelitian | Angka / Parameter Resmi di Naskah & Program |
| :--- | :--- |
| **Lokasi & Panjang Area Parkir** | Pelabuhan Semut Kota Ternate, panjang area $\pm 50\text{ meter}$ tanpa markah fisik |
| **Pembagian Titik Kamera (*Framing*)** | **5 titik *framing*** (`Framing_Titik_1` s.d. `Framing_Titik_5`), tiap titik mencakup $\pm 10\text{ meter}$ |
| **Jumlah Zona per *Framing*** | **5 sub-zona** (`Zona_01` s.d. `Zona_05`), lebar tiap zona $\pm 2\text{ meter}$ (muat rata-rata 2–3 motor) |
| **Total Dataset Citra** | **550 citra** (`440 training` [80%], `55 validation` [10%], `55 test` [10%]) |
| **Rincian Anotasi (Gambar 4.2)** | **546 citra terlabel** menghasilkan **4.158 *bounding box*** kelas `motor` + **4 citra parkir kosong tanpa label** untuk uji kondisi kosong |
| **4 Citra Kosong Tanpa Label di Data Uji** | `titik1_img03.jpg`, `titik2_img02.jpg`, `titik4_img03.jpg`, `titik5_img04.jpg` (semuanya terestimasi 100% benar `0 motor` / `5 Kosong`) |
| **Konfigurasi Pelatihan YOLO11n** | Bobot awal `yolo11n.pt` (*transfer learning*), `100 epoch`, `imgsz = 640`, `batch = 16`, GPU Tesla T4 (Ultralytics Platform) |
| **Hasil Evaluasi Validasi (55 Citra)** | `Precision = 98,60%`, `Recall = 96,00%`, `mAP@50 = 98,90%`, `mAP@50-95 = 76,90%` |
| **Hasil Evaluasi Data Test YOLO11n (55 Citra, 247 Motor)** | `Precision = 98,72%`, `Recall = 100,00%`, `mAP@50 = 99,47%`, `mAP@50-95 = 75,52%` |
| **Ambang *Confidence* Inferensi Sistem** | **`0,35`** (slider aplikasi `0,10 – 0,90`, bawaan `0,35`) |
| **Resolusi Acuan Preset vs Foto Uji** | Preset JSON `1920 × 1080` piksel; foto uji `2400 × 1792` piksel (otomatis diskalakan oleh `scale_polygon_coords`) |
| **Total Sampel Pengujian Zona** | **275 zona** ($55\text{ citra uji} \times 5\text{ zona}$) |
| **Rincian Kepadatan 55 Citra Uji** | **Sepi** ($\le 1$ zona): 12 citra / 60 zona (`95,00%`) · **Sedang** (2–3 zona): 25 citra / 125 zona (`97,60%`) · **Padat** (4–5 zona): 18 citra / 90 zona (`100,00%`) |
| **Confusion Matrix Tingkat Zona (Tabel 4.10)** | **`TP = 164`**, **`TN = 105`**, **`FP = 6`**, **`FN = 0`** (Total benar = 269 dari 275 zona) |
| **Metrik Akhir Tingkat Zona** | **Akurasi Zona = `97,82%`** · **Precision Zona = `96,47%`** · **Recall Zona = `100,00%`** |

### B. Fungsi Masing-Masing Gambar di Naskah (Agar Tidak Tertukar Saat Menjelaskan)
1. **Gambar 3.4 (Bab III — Rancangan Antarmuka):** Desain konsep/*wireframe* awal 3 panel (Kiri: Input & Parameter, Tengah: Kanvas Visualisasi, Kanan: Ringkasan Status Zona).
2. **Gambar 4.2 (Subbab 4.1.2 — Anotasi Ultralytics Platform):** Bukti anotasi 546 citra terlabel (4.158 kotak `motor`) dan 4 citra tanpa label dari total 550 citra.
3. **Gambar 4.3 & 4.4 (Subbab 4.2 — Grafik Pelatihan & Kurva PR Data Test):** Bukti konvergensi *loss* pelatihan 100 *epoch* (tidak *overfitting*) dan kurva *Precision-Recall* pada data *test* (`mAP@50 = 99,47%`).
4. **Gambar 4.6 (Subbab 4.3.2 — Titik Centroid & Poligon ROI):** Menunjukkan tahap **sebelum** warna status zona ditentukan—menampilkan 3 titik *centroid* `(1577, 1229)`, `(1330, 1252)`, `(1093, 1279)` pada `titik1_img07.jpg` beserta kerangka poligon `Zona_01`–`Zona_05`.
5. **Gambar 4.7 (Subbab 4.3.3 — Estimasi Status Zona):** Menunjukkan tahap **sesudah** uji *point-in-polygon*—poligon berubah warna menjadi **Hijau** (`Z03 Terisi (2)`, `Z04 Terisi (1)`) dan **Merah** (`Z01`, `Z02`, `Z05 Kosong`).
6. **Gambar 4.8 & 4.9 (Subbab 4.4 & 4.5):** Tampilan utuh antarmuka aplikasi Streamlit (`conf = 0,35`) dan perbandingan hasil pengujian pada variasi kepadatan Sepi, Sedang, dan Padat.

---

## MODUL 6: Rumus Matematika & Simulasi Hitung Manual (Persiapan Papan Tulis)

Hafalkan cara berhitung manual berikut. Dosen penguji sangat menyukai mahasiswa yang mampu menjabarkan angka dari rumus sampai ketemu hasil persis seperti di tabel naskah.

### 1. Membaca Format File Label YOLO (`.txt`) ke Koordinat Piksel
Di dalam `data/test_images/Framing_Titik_1/titik1_img07.txt`, baris pertamanya adalah:
```text
0 0.651960 0.671730 0.135130 0.320900
```
Artinya pada citra `2400 × 1792`:
- `0` = ID kelas (`motor`)
- `0.651960` = titik tengah horizontal ternormalisasi $\rightarrow x_{\text{center}} = 0,651960 \times 2400 \approx 1565\text{ px}$
- `0.671730` = titik tengah vertikal ternormalisasi $\rightarrow y_{\text{center}} = 0,671730 \times 1792 \approx 1204\text{ px}$
- `0.135130` = lebar kotak ternormalisasi $\rightarrow w = 0,135130 \times 2400 \approx 324\text{ px}$
- `0.320900` = tinggi kotak ternormalisasi $\rightarrow h = 0,320900 \times 1792 \approx 575\text{ px}$

### 2. Rumus Titik Tengah (*Centroid*) — Persamaan (2.1) & (4.1)
$$C_x = \left\lfloor \frac{x_{\min} + x_{\max}}{2} \right\rfloor, \quad C_y = \left\lfloor \frac{y_{\min} + y_{\max}}{2} \right\rfloor$$

- **Contoh Hitung (`titik1_img07.jpg` — Objek 1 pada Tabel 4.5):**  
  Prediksi kotak YOLO11n = `[1412, 973, 1742, 1486]`
  - $C_x = \lfloor (1412 + 1742) / 2 \rfloor = \lfloor 3154 / 2 \rfloor = \mathbf{1577}$
  - $C_y = \lfloor (973 + 1486) / 2 \rfloor = \lfloor 2459 / 2 \rfloor = \lfloor 1229,5 \rfloor = \mathbf{1229}$ *(dibulatkan ke bawah oleh fungsi `int()` di Python)*.

### 3. Rumus Penskalaan Koordinat Poligon (`scale_polygon_coords`)
$$x_{\text{skala}} = \text{round}\left(x_{\text{preset}} \times \frac{W_{\text{aktual}}}{W_{\text{acuan}}}\right), \quad y_{\text{skala}} = \text{round}\left(y_{\text{preset}} \times \frac{H_{\text{aktual}}}{H_{\text{acuan}}}\right)$$

- **Contoh Hitung (`Framing_Titik_1` $\rightarrow$ `Zona_04` pada `titik1_img07.jpg`):**  
  Resolusi acuan preset = `1920 × 1080`, resolusi foto = `2400 × 1792`.  
  Rasio skala: $s_x = \frac{2400}{1920} = 1,25$ dan $s_y = \frac{1792}{1080} \approx 1,65926$.  
  Keempat titik sudut `Zona_04` pada preset `[[1185, 555], [1540, 555], [1560, 930], [1190, 930]]` menjadi:
  - Kiri-atas: $(1185 \times 1,25,\; 555 \times 1,65926) = \mathbf{(1481, 921)}$
  - Kanan-atas: $(1540 \times 1,25,\; 555 \times 1,65926) = \mathbf{(1925, 921)}$
  - Kanan-bawah: $(1560 \times 1,25,\; 930 \times 1,65926) = \mathbf{(1950, 1543)}$
  - Kiri-bawah: $(1190 \times 1,25,\; 930 \times 1,65926) = \mathbf{(1488, 1543)}$  
  Karena *centroid* Objek 1 adalah **`(1577, 1229)`**—yang berada di antara $x \in [1481, 1950]$ dan $y \in [921, 1543]$—maka titik tersebut **masuk ke dalam `Zona_04`**!

### 4. Logika Matematika di Balik *Point-in-Polygon* (`polygon.covers(point)`)
Jika dosen bertanya: *"Secara algoritma geometri komputasional, bagaimana komputer tahu sebuah titik berada di dalam poligon?"*
- Pustaka `Shapely` (berbasis mesin geometri C++ `GEOS`) menguji relasi topologi titik terhadap poligon (setara dengan konsep algoritma ***Ray Casting* / *Even-Odd Rule***):
  - Bayangkan menarik garis lurus (sinar) dari titik $(C_x, C_y)$ ke satu arah sampai keluar gambar.
  - Hitung berapa kali sinar tersebut **memotong garis sisi poligon**:
    - Jika memotong **jumlah ganjil** (1 kali) $\rightarrow$ Titik berada **DI DALAM** poligon.
    - Jika memotong **jumlah genap** (0 atau 2 kali) $\rightarrow$ Titik berada **DI LUAR** poligon.
  - Ditambah pemeriksaan batas tepi (*boundary*): karena memakai `polygon.covers(point)`, jika titik jatuh **tepat di atas garis atau sudut poligon**, hasilnya tetap dianggap **`True` (Di Dalam)**.

### 5. Rumus Persentase Keterisian Zona (*Occupancy Rate*)
$$\text{Persentase Keterisian} = \frac{\text{Jumlah Zona Terisi}}{\text{Total Zona}} \times 100\%$$
- Contoh pada `titik1_img07.jpg`: 2 zona terisi (`Zona_03` dan `Zona_04`) dari 5 zona $\rightarrow \frac{2}{5} \times 100\% = \mathbf{40\%}$.

### 6. Rumus Metrik Evaluasi Deteksi Objek YOLO11n — Persamaan (2.2) – (2.5)
- **Intersection over Union (IoU):**
  $$\text{IoU} = \frac{\text{Luas Irisan } (B_{\text{pred}} \cap B_{\text{gt}})}{\text{Luas Gabungan } (B_{\text{pred}} \cup B_{\text{gt}})}$$
  Kotak prediksi dianggap benar (*True Positive* deteksi) apabila $\text{IoU} \ge 0,50$.
- **Precision Deteksi (`98,72%`):** $\frac{\text{TP}}{\text{TP} + \text{FP}}$ $\rightarrow$ Dari seluruh kotak yang ditebak sebagai motor oleh YOLO11n, `98,72%` benar-benar motor asli.
- **Recall Deteksi (`100,00%`):** $\frac{\text{TP}}{\text{TP} + \text{FN}}$ $\rightarrow$ Dari seluruh `247` motor asli di 55 citra uji, `100%` berhasil ditemukan tanpa ada yang terlewat.
- **AP & mAP (`mAP@50 = 99,47%`, `mAP@50–95 = 75,52%`):** Luas di bawah kurva *Precision-Recall* (*Average Precision*). Karena penelitian ini menggunakan satu kelas (`motor`), nilai `mAP` sama dengan `AP` kelas `motor`.

### 7. Rumus *Confusion Matrix* Tingkat Zona (275 Sampel) — Subbab 3.2.8 & 4.6.2
Dengan `TP = 164`, `TN = 105`, `FP = 6`, `FN = 0`, dan total $N = 275$:
- **Akurasi Zona:**
  $$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}} \times 100\% = \frac{164 + 105}{275} \times 100\% = \frac{269}{275} \times 100\% = \mathbf{97,82\%}$$
- **Precision Zona:**
  $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} \times 100\% = \frac{164}{164 + 6} \times 100\% = \frac{164}{170} \times 100\% = \mathbf{96,47\%}$$
- **Recall Zona:**
  $$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} \times 100\% = \frac{164}{164 + 0} \times 100\% = \frac{164}{164} \times 100\% = \mathbf{100,00\%}$$

---

## MODUL 7: Bank 20 Pertanyaan Kritis Dosen Penguji & Jawaban Tegas

Latih pengucapan jawaban-jawaban berikut dengan tenang, terstruktur, dan percaya diri.

---

### A. Pertanyaan Seputar Pemilihan Model YOLO11n & Pelatihan Dataset

#### **1. Kenapa memilih YOLO11n? Kenapa bukan YOLOv8, YOLOv10, atau varian YOLO11s/m/l/x?**
> **Jawaban:**  
> "Saya memilih arsitektur **YOLO11** karena memiliki pembaruan blok ekstraksi fitur `C3k2` yang lebih efisien serta modul atensi spasial `C2PSA` yang sangat membantu mengenali objek sepeda motor yang saling berhimpitan (*partial occlusion*) di area parkir. Adapun pemilihan varian **Nano (`YOLO11n`)** didasarkan pada kebutuhan efisiensi komputasi: jumlah parameternya paling ringan (~2,6 juta parameter) sehingga inferensi pada aplikasi web Streamlit berjalan sangat cepat di perangkat standar/CPU, namun terbukti tetap memberikan akurasi deteksi sangat tinggi pada kelas tunggal sepeda motor (`mAP@50 = 99,47%`)."

#### **2. Apa maksud *Transfer Learning* dari `yolo11n.pt` pada penelitian Anda?**
> **Jawaban:**  
> "Daripada melatih bobot jaringan saraf dari nol (*random weights*) yang membutuhkan puluhan ribu gambar, pelatihan dimulai dari bobot pralatih resmi **`yolo11n.pt`** yang sebelumnya telah mengenali fitur visual dasar seperti tepi, roda, dan bentuk kendaraan dari dataset skala besar COCO. Melalui *transfer learning* selama 100 *epoch* pada dataset Pelabuhan Semut, model beradaptasi dengan cepat dan akurat khusus pada satu kelas objek `motor`."

#### **3. Pada Gambar 4.2 tertulis total 550 citra, tetapi yang terlabel hanya 546 citra. Ke mana 4 citra sisanya?**
> **Jawaban:**  
> "Keempat citra tersebut (`titik1_img03.jpg`, `titik2_img02.jpg`, `titik4_img03.jpg`, dan `titik5_img04.jpg`) memang **sengaja tidak diberi label *bounding box*** karena merupakan citra kondisi area parkir yang **benar-benar kosong tanpa sepeda motor**. Dalam format dataset YOLO, citra tanpa objek target (*background images*) memang memiliki file anotasi kosong tanpa kotak pembatas. Keempat citra ini ditempatkan pada skenario pengujian kondisi kosong di data *test*, dan seluruhnya berhasil diestimasi 100% akurat (`0 motor`, ke-5 zona berstatus `Kosong`)."

#### **4. Mengapa Anda menetapkan ambang *confidence* bawaan sebesar `0,35`? Kenapa bukan `0,50`, `0,70`, atau `1,00`?**
> **Jawaban:**  
> "Pemilihan nilai `0,35` didasarkan pada karakter deteksi objek teroklusi dan kurva evaluasi model:
> 1. Nilai `1,00` tidak mungkin digunakan pada *deep learning* karena motor yang paling jelas sekalipun skornya berkisar `0,84–0,92`; pada ambang di atas `0,90` deteksi langsung jatuh menjadi `0`.
> 2. Nilai `0,70` terlalu ketat untuk area parkir padat tanpa markah, di mana motor yang tertutup sebagian bodi motor lain memiliki skor *confidence* di kisaran `0,40–0,69`, sehingga ambang `0,70` berisiko menyebabkan motor terlewat (*False Negative*).
> 3. Berdasarkan kurva **F1-Confidence** (`BoxF1_curve.png`), performa optimal model berada pada rentang dataran tinggi `0,35–0,50`. Penetapan `0,35` dipilih untuk memprioritaskan kelengkapan deteksi motor yang berhimpitan (**Recall = 100,00%**) sambil tetap menjaga ketepatan tinggi (**Precision = 98,72%**). Pada antarmuka Streamlit juga disediakan *slider* `0,10–0,90` untuk keperluan simulasi sensitivitas secara langsung."

#### **5. Ukuran input pelatihan Anda `imgsz = 640`, sedangkan ukuran foto pengujian `2400 × 1792`. Apakah gambar tidak gepeng, dan kenapa koordinat *centroid* Anda angkanya di atas `640`?**
> **Jawaban:**  
> "Gambar tidak gepeng karena Ultralytics menerapkan teknik ***letterbox resizing***, yaitu mengecilkan sisi terpanjang menjadi `640` piksel sambil mempertahankan rasio aspek asli gambar dan memberi bantalan (*padding*) pada tepinya saat masuk ke jaringan saraf. Setelah prediksi kotak selesai, Ultralytics secara otomatis memetakan kembali koordinat `[x1, y1, x2, y2]` ke dimensi asli citra `2400 × 1792` piksel. Itulah alasan mengapa koordinat *centroid* berada dalam skala resolusi asli citra."

---

### B. Pertanyaan Seputar Desain Poligon ROI, Centroid, & Zona Parkir Virtual

#### **6. Kenapa tidak membuat poligon sempit seukuran 1 motor per kotak seperti garis parkir mal, melainkan zona yang memuat 2–3 motor?**
> **Jawaban:**  
> "Karena karakteristik lokasi di Pelabuhan Semut adalah **area parkir tanpa markah fisik (tanpa garis pembatas satuan)**. Di lapangan, pengendara memarkir motor secara bebas—bisa rapat, renggang, atau miring. Jika dibuat kotak sempit ukuran 1 motor, pergeseran posisi parkir sedikit saja akan membuat motor melintas batas dua kotak sekaligus dan menimbulkan kesalahan sistematis. Oleh sebab itu, pemetaan dilakukan berbasis **segmen sub-zona virtual** (`Zona_01`–`Zona_05`) selebar $\pm 2$ meter per zona mengacu pada pendekatan pemetaan sub-area parkir virtual (Makmur et al., 2025)."

#### **7. Kenapa jumlah titik *framing* ada 5 dan jumlah zona di tiap *framing* juga ada 5? Dasarnya apa?**
> **Jawaban:**  
> "Didasarkan pada pengukuran fisik lokasi dan geometri tangkapan kamera (Subbab 3.2.2):
> 1. Panjang bentang area parkir sepeda motor yang diteliti adalah **$\pm 50$ meter**. Agar seluruh motor terlihat jelas tanpa distorsi lensa berlebihan, bentang 50 meter tersebut dibagi menjadi **5 titik *framing*** yang berurutan, masing-masing mencakup **$\pm 10$ meter**.
> 2. Pada tiap bentang 10 meter terdapat struktur pilar/segmen tembok pembatas pelabuhan yang membagi ruang secara proporsional. Pada lebar acuan `1920` piksel, bentang 10 meter tersebut dibagi menjadi **5 sub-zona (`Zona_01`–`Zona_05`)**, masing-masing selebar $\pm 2$ meter (`350–400` piksel) yang ideal merepresentasikan satu segmen ruang parkir berkapasitas 2–3 motor."

#### **8. Kenapa ketika di dalam zona baru ada 1 titik *centroid* (1 motor), zona langsung berstatus *Terisi*, padahal masih muat 1–2 motor lagi?**
> **Jawaban:**  
> "Sesuai batasan dan rumusan masalah pada Subbab 3.2.5, penelitian ini memodelkan **status keterisian zona secara biner (*Occupied* vs *Vacant*)**: zona dikatakan **Kosong** hanya apabila benar-benar bebas kendaraan (`0 centroid`), dan **Terisi** apabila terdapat minimal 1 unit kendaraan (`>= 1 centroid`). Menentukan sisa kapasitas pasti tanpa markah fisik tidak dapat dilakukan secara konsisten karena ukuran motor, kemiringan standar samping, dan jarak antar-motor sangat bervariasi. Namun untuk melengkapi informasi bagi pengguna, antarmuka aplikasi **tetap menampilkan jumlah unit motor aktual di setiap zona** (contoh: `Zona 03: 2 motor — Terisi`)."

#### **9. Kenapa harus menggunakan Poligon ROI? Kenapa tidak cukup YOLO11n saja, dan kenapa bentuknya poligon trapesium bukan persegi panjang?**
> **Jawaban:**  
> "Pertama, `YOLO11n` hanya mendeteksi keberadaan sepeda motor di seluruh bidang foto—termasuk motor yang sedang melintas di jalan raya belakang tembok atau parkir di luar batas segmen—tetapi tidak memiliki informasi pembagian ruang `Zona 1` sampai `Zona 5`. Poligon ROI memberi batas spasial hanya pada lantai parkir yang sah. Kedua, bentuk poligon 4 titik (trapesium) dipilih karena sudut pengambilan kamera menghasilkan efek perspektif di mana lantai bagian bawah tampak lebih lebar dibanding bagian pangkal tembok, sehingga poligon jauh lebih presisi mengikuti kontur lantai dibanding persegi panjang kaku."

#### **10. Kenapa posisi motor diwakili oleh titik *centroid* tengah kotak, bukan mengecek irisan kotak *bounding box* atau titik bawah ban?**
> **Jawaban:**  
> "Jika menggunakan irisan luas *bounding box*, motor yang parkir rapat di dekat garis batas zona akan memiliki kotak yang melebar masuk ke dua zona bersebelahan dan menyebabkan satu motor terhitung dua kali (*double counting*). Dengan satu titik *centroid* $(C_x, C_y)$ sesuai Persamaan (4.1), satu motor pasti hanya jatuh ke satu poligon zona. Titik pusat bodi motor juga lebih stabil daripada titik bawah kotak ketika bagian bawah roda tertutup bayangan atau terpotong tepi bawah *frame*."

#### **11. Apa perbedaan `polygon.covers(point)` dengan `polygon.contains(point)` di pustaka Shapely?**
> **Jawaban:**  
> "Pada pustaka `Shapely`, `polygon.contains(point)` menghasilkan nilai `False` apabila titik *centroid* jatuh persis di atas garis batas (*boundary*) atau titik sudut poligon. Sebaliknya, **`polygon.covers(point)`** menghasilkan `True` baik saat titik berada di bagian dalam poligon maupun tepat menempel pada garis batas poligon, sehingga mencegah objek di garis tepi zona terabaikan."

#### **12. Bagaimana sistem menangani foto yang resolusinya berbeda dengan resolusi preset `1920 × 1080`?**
> **Jawaban:**  
> "Di dalam `src/roi_evaluator.py` terdapat fungsi `scale_polygon_coords()` yang membaca lebar dan tinggi aktual citra yang masuk, lalu mengalikan setiap titik $(x, y)$ poligon dengan rasio $\frac{W_{\text{aktual}}}{1920}$ dan $\frac{H_{\text{aktual}}}{1080}$. Contohnya pada citra uji `2400 × 1792`, poligon otomatis membesar secara proporsional dengan faktor `1,25` pada sumbu X dan `1,659` pada sumbu Y."

---

### C. Pertanyaan Kasus Ekstrem, Batasan Masalah, & Analisis Evaluasi

#### **13. Bagaimana jika di dalam area poligon ROI ada pejalan kaki, gerobak, kucing, atau mobil?**
> **Jawaban:**  
> "Objek-objek tersebut tidak akan mengubah status zona menjadi *Terisi*, karena model `YOLO11n` dilatih secara spesifik sebagai detektor *single-class* khusus objek **`motor`**. Hal ini dibuktikan oleh nilai **Precision pengujian sebesar 98,72%**, yang menunjukkan model sangat selektif terhadap fitur visual sepeda motor."

#### **14. Bagaimana jika pengguna mengunggah foto sembarang di luar lokasi Pelabuhan Semut (misalnya foto ruang kelas atau parkiran toko lain)?**
> **Jawaban:**  
> "Jika foto tidak memuat sepeda motor (misal ruang kelas), sistem mendeteksi `0 motor` dan kelima zona berstatus `Kosong`. Namun jika foto lokasi lain memuat sepeda motor, `YOLO11n` tetap mampu mendeteksi motornya, tetapi letak poligon `Zona_01`–`Zona_05` tidak lagi sesuai dengan geometri fisik lokasi tersebut karena koordinat `roi_presets.json` dikalibrasi khusus untuk 5 titik *framing* Pelabuhan Semut, sebagaimana dinyatakan pada Batasan Masalah di Bab I."

#### **15. Kenapa penelitian ini menggunakan citra statis, bukan video *real-time* CCTV, dan tidak membahas sistem tiket/manajemen parkir?**
> **Jawaban:**  
> "Di lokasi Pelabuhan Semut Kota Ternate saat ini belum tersedia infrastruktur kamera pengawas (CCTV) permanen di area parkir sepeda motor. Oleh karena itu, sesuai Batasan Masalah poin 2 dan poin 7, penelitian ini berfokus terlebih dahulu pada pembuktian metode komputasi visi—yaitu mengintegrasikan deteksi objek `YOLO11n` dan geometri `Poligon ROI` berbasis citra statis dengan visualisasi `Streamlit`—sebagai fondasi awal sebelum dikembangkan ke pemantauan *real-time* atau sistem informasi manajemen parkir pada penelitian lanjutan."

#### **16. Nilai Recall deteksi dan Recall zona Anda mencapai `100,00%` (`FN = 0`). Apakah model tidak mengalami *overfitting*?**
> **Jawaban:**  
> "Tidak *overfitting*, Pak/Bu, berdasarkan dua bukti empiris:
> 1. Grafik pelatihan 100 *epoch* (Gambar 4.3) menunjukkan kurva *validation loss* (`val/box_loss` dan `val/cls_loss`) menurun stabil seiring *training loss* tanpa mengalami kenaikan balik (*divergensi*) di akhir *epoch*.
> 2. Pengujian dilakukan pada **55 citra data *test*** yang terpisah penuh dari data *training* dan *validation*. Capaian `mAP@50` pada data *test* (`99,47%`) konsisten dengan capaian pada data *validation* (`98,90%`), membuktikan kemampuan generalisasi model yang sangat baik pada domain lokasi penelitian."

#### **17. Mengapa pada Tabel 4.9 nilai `mAP@50` sangat tinggi (`99,47%`), tetapi `mAP@50–95` nilainya `75,52%`? Kenapa selisihnya sekitar 24%?**
> **Jawaban:**  
> "Itu perilaku yang sangat wajar pada deteksi objek *deep learning*. `mAP@50` menganggap prediksi benar selama tumpang tindih kotak (*IoU*) minimal `50%`, sedangkan `mAP@50–95` merata-ratakan performa hingga ambang super ketat `IoU = 95%` (kotak prediksi harus hampir identik milimeter demi milimeter dengan kotak anotasi manual). Pada parkir padat di mana stang atau roda motor saling menutupi, batas tepi kotak sedikit bergeser beberapa piksel sehingga skor pada `IoU 0,85–0,95` menurun. Namun untuk kebutuhan sistem parkir ini, pergeseran tipis tepi kotak sama sekali tidak mengganggu selama titik tengah (*centroid*) tetap berada di dalam zona yang benar."

#### **18. (Pertanyaan Jebakan Tabel 4.11!) Mengapa justru pada Kondisi Padat akurasinya `100,00%`, sedangkan pada Kondisi Sepi (`95,00%`) dan Sedang (`97,60%`) muncul 6 kesalahan? Bukannya parkir padat lebih sulit?**
> **Jawaban:**  
> "Pertanyaan yang sangat menarik, Pak/Bu. Ada dua alasan logisnya:
> 1. Pada kondisi **Padat**, model `YOLO11n` tetap berhasil mendeteksi kendaraan meskipun berhimpitan (`Recall = 100%`, `FN = 0`), dan karena hampir semua zona memang aktualnya sudah **Terisi**, sedikit pergeseran *centroid* di dekat tepi tetap berada pada zona yang memang berstatus *Terisi* (`True Positive`).
> 2. Sebaliknya, kesalahan *False Positive* (`FP`) secara definisi **hanya mungkin terjadi pada zona yang aktualnya masih Kosong** (`Aktual Kosong -> Estimasi Terisi`). Zona kosong jauh lebih banyak terdapat pada skenario **Sepi** dan **Sedang**, sehingga ketika ada objek/motor di luar batas pinggir yang titik *centroid*-nya menyentuh tepi zona kosong, kesalahan tercatat pada skenario Sepi (3 kasus) dan Sedang (3 kasus)."

#### **19. Jelaskan penyebab spesifik ke-6 kasus kesalahan *False Positive* (`FP = 6`) pada Tabel 4.12! Kenapa semuanya di `Zona_01` atau `Zona_05`?**
> **Jawaban:**  
> "Seluruh 6 kesalahan dari 275 zona (hanya `2,18%` dari total sampel) terjadi pada zona paling ujung kiri (`Zona_01`: 2 kasus di Titik 5) dan paling ujung kanan (`Zona_05`: 4 kasus di Titik 1, 2, dan 4). Penyebabnya ada dua faktor lapangan:
> 1. **Efek batas tepi *framing* & pengambilan citra *handheld* (4 kasus: `titik1_img10`, `titik4_img12`, `titik5_img09`, `titik5_img10`):** Pengambilan citra dilakukan tanpa tripod/tiang permanen sehingga terdapat sedikit pergeseran sudut pandang, serta adanya bagian roda/ujung motor yang parkir di luar segmen namun terpotong tepi gambar sehingga titik *centroid*-nya jatuh beberapa piksel di dalam garis tepi `Zona_01` atau `Zona_05`.
> 2. **Deteksi semu latar belakang tepi beton (2 kasus pada sudut yang sama: `titik2_img09` dan `titik2_img10` di `Zona_05`):** Bentuk sudut undakan beton gelap di tepi kanan bawah memiliki kemiripan pola bayangan dengan bagian bawah roda motor dengan skor *confidence* menengah (`~0,56–0,58`)."

#### **20. Apa kesimpulan utama dan saran pengembangan dari penelitian Anda (Bab V)?**
> **Jawaban:**  
> "Kesimpulannya, integrasi `YOLO11n` dan `Poligon ROI` berhasil mendeteksi sepeda motor dengan `mAP@50` sebesar `99,47%` dan mengestimasi keterisian 275 sampel zona parkir virtual di Pelabuhan Semut dengan akurasi `97,82%` (`TP = 164`, `TN = 105`, `FP = 6`, `FN = 0`). Untuk pengembangan selanjutnya, disarankan: (1) memasang kamera tetap (*fixed camera*/CCTV) pada ketinggian yang lebih tinggi (*bird's-eye/high-angle view*) agar menghilangkan pergeseran *framing* di zona tepi dan mendukung pemantauan video *real-time*, serta (2) menguji variasi pencahayaan malam hari atau cuaca hujan."

---

## MODUL 8: Urutan Demo Program 5 Menit Saat Seminar Hasil

Agar saat sesi demo aplikasi Anda terlihat sangat siap, profesional, dan tidak gugup, ikuti alur **5 langkah** ini:

1. **Langkah 1 — Tunjukkan Kondisi Awal Aplikasi (`30 detik`):**
   - Buka aplikasi lewat `jalankan_aplikasi.bat`.
   - Jelaskan singkat: *"Saat pertama dibuka, antarmuka terdiri atas 3 panel sesuai perancangan Bab III dan berada pada kondisi menunggu input citra statis."*
2. **Langkah 2 — Unggah Citra Contoh Naskah (`titik1_img07.jpg`) (`1,5 menit`):**
   - Klik **Browse files** di Panel Kiri $\rightarrow$ pilih `data/test_images/Framing_Titik_1/titik1_img07.jpg`.
   - Tunjukkan bahwa `Kelompok Framing (ROI)` otomatis mengenali **`Titik 1`**, mendeteksi **3 sepeda motor**, menandai `Zona 03` (2 motor) & `Zona 04` (1 motor) berwarna **Hijau (Terisi)** serta `Zona 01, 02, 05` berwarna **Merah (Kosong)** dengan keterisian **40%**.
   - Buka *expander* **`Koordinat Centroid (3 titik)`** di Panel Kanan bawah untuk membuktikan bahwa angka koordinat `(1577, 1229)`, `(1330, 1252)`, dan `(1093, 1279)` di aplikasi **sama persis** dengan perhitungan manual di Tabel 4.5 naskah Anda!
3. **Langkah 3 — Demo Interaktif *Layer Visual* & *Slider* (`1 menit`):**
   - Klik *toggle* `Bounding Box`, `Centroid`, `Label Zona`, dan `Skor Conf` untuk memperlihatkan tahapan kerja sistem secara transparan.
   - Uji unggah 1 citra **Kosong** (`titik1_img03.jpg` $\rightarrow$ `0%`, semua zona merah) dan 1 citra **Padat** (`titik1_img02.jpg` $\rightarrow$ `100%`, 12 motor terdeteksi di 5 zona hijau).
4. **Langkah 4 — Buka Tab 2 `Evaluasi Pengujian` (`1 menit`):**
   - Pindah ke tab **Evaluasi Pengujian**.
   - Tunjukkan kesesuaian 100% antara angka di aplikasi dengan Tabel 4.9 (`mAP@50 = 99,47%`), Tabel 4.10 (`TP=164, TN=105, FP=6, FN=0`, Akurasi `97,82%`), Tabel 4.11 (Rekap Framing & Kepadatan), dan Tabel 4.12 (6 kasus FP).
5. **Langkah 5 — (Cadangan) Siapkan Terminal Terbuka (`1 menit` jika diminta):**
   - Biarkan satu jendela PowerShell siap di latar belakang untuk menjalankan `.\.venv\Scripts\python.exe -m src.evaluate_zones` seandainya penguji meminta eksekusi langsung tanpa Streamlit.
