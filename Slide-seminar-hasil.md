# Panduan Struktur & Isi Slide Presentasi Seminar Hasil Skripsi (Siap Copy-Paste ke PPT / Canva)

**Judul Skripsi:** Implementasi YOLO11n dan Poligon ROI untuk Estimasi Keterisian Zona Parkir Virtual Sepeda Motor Berbasis Citra Statis di Pelabuhan Semut Kota Ternate  
**Penulis:** Fatorahman A. Saadu (`07352211031`)

> **Strategi Penting Seminar Hasil:**  
> Berbeda dengan Seminar Proposal, pada **Seminar Hasil** dosen penguji sudah tahu latar belakang Anda. Jangan habiskan waktu di Bab I–III!  
> - **Pembagian Waktu Ideal (Total ~12–15 Menit):**
>   - **Bab I – III (Slide 1–4):** Cukup **3 menit** (ringkas & padat).
>   - **Bab IV Hasil & Pembahasan (Slide 5–11):** Fokus utama **6–7 menit** (tunjukkan data, grafik, bukti angka, & analisis kesalahan).
>   - **Demo Aplikasi Langsung (`app.py`):** Sekitar **3 menit**.
>   - **Bab V Kesimpulan & Saran (Slide 12–13):** Sekitar **1,5 menit**.

---

## Ringkasan Urutan 13 Slide Ideal

| No | Judul Slide | Bagian Naskah | Estimasi Waktu |
| :---: | :--- | :---: | :---: |
| **1** | Judul, Identitas Penulis, Komisi Pembimbing & Penguji | Sampul | 30 detik |
| **2** | Latar Belakang Masalah & Solusi yang Diusulkan | Bab I (1.1) | 45 detik |
| **3** | Rumusan Masalah, Batasan Utama, & Tujuan Penelitian | Bab I (1.2 – 1.4) | 45 detik |
| **4** | Alur Tahapan Penelitian & Konsep Metode (YOLO11n + ROI) | Bab II & III | 1 menit |
| **5** | Hasil Pengumpulan, Anotasi, & Pembagian Dataset | Bab IV (4.1) | 45 detik |
| **6** | Konfigurasi & Hasil Pelatihan Model YOLO11n (100 Epoch) | Bab IV (4.2.1 – 4.2.2) | 1 menit |
| **7** | Hasil Evaluasi Performa Deteksi YOLO11n pada Data Test | Bab IV (4.2.3 & 4.6.1) | 1 menit |
| **8** | Pemetaan 5 Titik Framing, Centroid, & Poligon ROI | Bab IV (4.3.1 – 4.3.3) | 1 menit |
| **9** | Antarmuka Aplikasi Streamlit & Uji Variasi Kepadatan | Bab IV (4.4 – 4.5) | 1 menit |
| **10** | Evaluasi Confusion Matrix Tingkat Zona (275 Sampel Zona) | Bab IV (4.6.2) | 1 menit |
| **11** | Analisis Kesalahan (6 Kasus FP) & Pembahasan Penelitian | Bab IV (4.6.3 & 4.7) | 1 menit |
| **—** | **[TRANSISI: DEMO LANGSUNG APLIKASI STREAMLIT]** | Demo Program | 3 menit |
| **12** | Kesimpulan & Saran Pengembangan | Bab V (5.1 – 5.2) | 1 menit |
| **13** | Penutup / Terima Kasih | Penutup | 15 detik |

---

## Detail Isi Setiap Slide (Teks Slide + Gambar yang Dipasang + Kalimat Bicara)

---

### SLIDE 1: Halaman Judul (Cover)
- **Teks di Slide:**
  - **SEMINAR HASIL SKRIPSI**
  - **Implementasi YOLO11n dan Poligon ROI untuk Estimasi Keterisian Zona Parkir Virtual Sepeda Motor Berbasis Citra Statis di Pelabuhan Semut Kota Ternate**
  - Disusun oleh: **Fatorahman A. Saadu (`07352211031`)**
  - Pembimbing Utama: Ir. Abdul Mubarak, S.Kom., M.T., IPM.
  - Pembimbing Pendamping: Saiful Do Abdullah, S.T., M.T.
  - Penguji: Dr. Firman Tempola, S.Pd., M.Cs. · Alfanugrah A. Hi. Usman, S.T., M.Kom. · Ir. Amal Khairan, S.T., M.Eng., IPM.
  - Program Studi Informatika — Fakultas Teknik — Universitas Khairun (2026)
- **Visual:** Logo Universitas Khairun di bagian atas.
- **Kalimat Bicara:**  
  *"Assalamu’alaikum warahmatullahi wabarakatuh, selamat pagi/siang Bapak Komisi Pembimbing dan Bapak Komisi Penguji. Terima kasih atas kesempatan yang diberikan. Pada hari ini saya akan memaparkan hasil penelitian skripsi saya yang berjudul Implementasi YOLO11n dan Poligon ROI untuk Estimasi Keterisian Zona Parkir Virtual Sepeda Motor Berbasis Citra Statis di Pelabuhan Semut Kota Ternate."*

---

### SLIDE 2: Latar Belakang Masalah
- **Teks Poin di Slide (Jangan Paragraf Panjang!):**
  - **Kondisi Lapangan (Pelabuhan Semut Ternate):** Aktivitas parkir roda dua sangat padat (saat kapal bersandar & jam pulang kerja), namun **tidak memiliki garis markah parkir** dan motor diparkir **saling berhimpitan**.
  - **Keterbatasan Deteksi Biasa:** Algoritma deteksi objek hanya menghasilkan kotak (*bounding box*) kendaraan, tetapi **belum mengetahui status keterisian ruang parkir**.
  - **Solusi Penelitian:** Mengintegrasikan **YOLO11n** (varian paling ringan ~2,6 juta parameter dengan atensi spasial `C2PSA` untuk objek berhimpitan) dan **Poligon ROI** (pemetaan 5 sub-zona virtual berbasis uji titik *centroid* & *point-in-polygon*).
- **Visual:** Pasang **Gambar 4.1** (foto kondisi nyata parkiran Pelabuhan Semut yang padat tanpa garis markah).
- **Kalimat Bicara:**  
  *"Penelitian ini dilatarbelakangi oleh kondisi parkir sepeda motor di Pelabuhan Semut Kota Ternate yang tidak memiliki garis markah fisik dan kendaraan diparkir berhimpitan. Karena deteksi objek saja belum menunjukkan keterisian ruang, penelitian ini menggabungkan model ringan YOLO11n untuk mendeteksi posisi sepeda motor dan Poligon ROI untuk mengestimasi status keterisian zona parkir secara virtual."*

---

### SLIDE 3: Rumusan Masalah, Tujuan, & Batasan Utama
- **Teks Poin di Slide (Buat 2 Kolom Rapi):**
  - **Tujuan Penelitian (Menjawab 3 Rumusan Masalah):**
    1. Mengimplementasikan **YOLO11n** untuk mendeteksi sepeda motor pada citra statis Pelabuhan Semut.
    2. Menerapkan **Poligon ROI** untuk mengestimasi status keterisian zona parkir virtual (`Terisi` / `Kosong`).
    3. Mengevaluasi performa deteksi **YOLO11n** (`Precision, Recall, mAP@50, mAP@50–95`) serta akurasi estimasi zona (*Confusion Matrix* tingkat zona).
  - **Batasan Ruang Lingkup:**
    - Objek tunggal kelas **`motor`** pada **citra statis** lokasi Pelabuhan Semut (belum mencakup video *real-time*).
    - Fokus pada implementasi metode **YOLO11n + Poligon ROI** dengan alat bantu visualisasi **Streamlit** (bukan sistem informasi manajemen/tiket parkir).
- **Kalimat Bicara:**  
  *"Terdapat tiga tujuan utama yang selaras dengan rumusan masalah, yaitu mengimplementasikan deteksi YOLO11n, memetakan keterisian zona parkir virtual menggunakan Poligon ROI, serta mengevaluasi performa deteksi dan akurasi tingkat zona pada citra statis Pelabuhan Semut."*

---

### SLIDE 4: Alur Tahapan Penelitian & Konsep Metode
- **Teks Poin di Slide:**
  - **Tahapan Utama:** Pengumpulan Citra $\rightarrow$ Persiapan Dataset $\rightarrow$ Pelatihan & Evaluasi YOLO11n (syarat `mAP@50 ≥ 0,70`) $\rightarrow$ Pemetaan Poligon ROI & Uji *Point-in-Polygon* $\rightarrow$ Visualisasi Streamlit & Analisis Data.
  - **Mekanisme Penentuan Zona:**
    - Ekstraksi titik tengah kotak: $C_x = \lfloor (x_{\min}+x_{\max})/2 \rfloor, \; C_y = \lfloor (y_{\min}+y_{\max})/2 \rfloor$
    - Uji titik $(C_x, C_y)$ terhadap poligon (`Shapely`): **$\ge 1$ *centroid* = Terisi (Hijau)** | **$0$ *centroid* = Kosong (Merah)**.
- **Visual:** Pasang **Gambar 3.1** (Diagram Tahapan Penelitian) berdampingan dengan **Gambar 2.3** (Diagram Alur Centroid + Point-in-Polygon).
- **Kalimat Bicara:**  
  *"Secara metodologi, setelah model YOLO11n dilatih dan memenuhi ambang mAP@50 minimal 70%, setiap kotak deteksi motor diambil satu titik pusat atau centroid agar tidak terhitung ganda pada dua zona bersebelahan, lalu diuji menggunakan operasi point-in-polygon pada pustaka Shapely."*

---

### SLIDE 5: Hasil Pengumpulan, Anotasi, & Pembagian Dataset (Bab IV — 4.1)
- **Teks Poin di Slide:**
  - **Akuisisi Lapangan:** Bentang area parkir **$\pm 50\text{ meter}$** (Kamera 64 MP), waktu **Siang (`11.00–14.00 WIT`)** & **Sore (`15.00–17.00 WIT`)** $\rightarrow$ dari 567 foto mentah terpilih **550 citra layak**.
  - **Anotasi Ultralytics Platform (Kelas Tunggal `motor`):**
    - **546 citra terlabel** $\rightarrow$ total **4.158 instans *bounding box*** sepeda motor.
    - **4 citra parkir kosong sengaja tanpa label** $\rightarrow$ untuk menguji kondisi parkir kosong pada data uji.
  - **Pembagian Dataset (`80% : 10% : 10%`):**
    - *Training*: **440 citra** (sudut bervariasi) · *Validation*: **55 citra** · *Data Test*: **55 citra** (5 titik *framing* tetap @ 11 citra).
- **Visual:** Pasang **Gambar 4.2** (Tangkapan layar anotasi di Ultralytics Platform) + **Tabel 4.1** kecil.
- **Kalimat Bicara:**  
  *"Masuk ke Bab IV. Dari pengumpulan data siang dan sore hari diperoleh 550 citra terpilih. Sebanyak 546 citra berisi sepeda motor dianotasi menghasilkan 4.158 bounding box, sedangkan 4 citra area kosong dibiarkan tanpa label untuk pengujian kondisi kosong. Dataset dibagi menjadi 440 citra training, 55 validation, dan 55 data test."*

---

### SLIDE 6: Konfigurasi & Hasil Pelatihan Model YOLO11n (Bab IV — 4.2.1 & 4.2.2)
- **Teks Poin di Slide:**
  - **Konfigurasi Pelatihan (*Transfer Learning*):**
    - Model Dasar: **`yolo11n.pt`** (`~2,6 juta parameter`, `6,5 GFLOPs`)
    - Parameter: **`imgsz = 640×640`**, **`batch size = 16`**, **`100 Epochs`** (Ultralytics Platform Cloud GPU)
  - **Perkembangan Validasi Selama 100 Epoch:**
    - `val/box_loss` turun stabil dari **`1,13` $\rightarrow$ `0,89`**
    - `val/cls_loss` turun stabil dari **`1,33` $\rightarrow$ `0,35`**
    - Tren menurun konsisten tanpa lonjakan balik $\rightarrow$ **Model konvergen dengan baik & tidak *overfitting***.
- **Visual:** Pasang **Gambar 4.3** (Grafik kurva pelatihan & validasi 100 *epoch*).
- **Kalimat Bicara:**  
  *"Pelatihan dilakukan selama 100 epoch dengan transfer learning dari bobot yolo11n.pt pada ukuran citra 640 kali 640 dan batch size 16. Grafik validasi menunjukkan penurunan box loss dan class loss secara konsisten tanpa indikasi overfitting."*

---

### SLIDE 7: Evaluasi Performa Deteksi YOLO11n pada Data Test (Bab IV — 4.2.3 & 4.6.1)
- **Teks Poin di Slide (Tampilkan Tabel 4.9 yang Jelas!):**

  | Tahap Evaluasi | Jumlah Citra | Precision | Recall | mAP@50 | mAP@50–95 |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | **Data Validation** | 55 Citra | 98,60% | 96,00% | 98,90% | 76,90% |
  | **Data Test (247 Objek Motor)** | **55 Citra** | **98,72%** | **100,00%** | **99,47%** | **75,52%** |

  - **Temuan Utama:**
    - **`mAP@50 = 99,47%`** jauh melampaui kriteria kelayakan minimal (`70%`).
    - **`Recall = 100,00%`** pada 247 motor uji & mampu mengenali motor berhimpitan (`conf 69,2% – 90,0%`).
- **Visual:** Pasang **Gambar 4.4** (`BoxPR_curve.png` dari folder `data/hasil_evaluasi_yolo_test/`) dan **Gambar 4.5** (contoh deteksi parkir padat).
- **Kalimat Bicara:**  
  *"Saat diuji pada 55 citra data test yang memuat 247 objek sepeda motor, model memperoleh Precision 98,72%, Recall 100%, mAP@50 sebesar 99,47%, dan mAP@50-95 sebesar 75,52%. Capaian ini konsisten dengan tahap validasi dan membuktikan model mampu membedakan sepeda motor meskipun diparkir saling berhimpitan."*

---

### SLIDE 8: Pemetaan Poligon ROI, Perhitungan Centroid, & Status Zona (Bab IV — 4.3)
- **Teks Poin di Slide:**
  - **Pemetaan Virtual:** 55 citra uji dikelompokkan ke **5 Titik *Framing*** (@ 11 citra); tiap *framing* dibagi menjadi **5 poligon `Zona_01` s.d. `Zona_05`** (diskalakan otomatis dari acuan `1920×1080` ke resolusi foto asli `2400×1792`).
  - **Studi Kasus `titik1_img07.jpg` (`conf ≥ 0,35`):**
    - Terdeteksi **3 unit motor** dengan titik *centroid*: `(1577, 1229)` $\rightarrow$ `Zona_04`, serta `(1330, 1252)` & `(1093, 1279)` $\rightarrow$ `Zona_03`.
    - Hasil Estimasi: **2 Zona Terisi / Hijau** (`Zona_03`, `Zona_04`) dan **3 Zona Kosong / Merah** (`Zona_01`, `Zona_02`, `Zona_05`) $\rightarrow$ **Keterisian 40%**.
- **Visual:** Pasang berdampingan (*Before $\rightarrow$ After*): **Gambar 4.6** (`Gambar_4_6_Centroid_dan_Poligon.jpg`) di kiri dan **Gambar 4.7** (`Gambar_4_7_Estimasi_Status_Zona.jpg`) di kanan!
- **Kalimat Bicara:**  
  *"Selanjutnya pada tahap Poligon ROI, setiap titik framing dibagi ke dalam lima sub-zona virtual. Gambar di kiri memperlihatkan ekstraksi titik centroid masing-masing motor, dan gambar di kanan memperlihatkan hasil pemeriksaan point-in-polygon di mana zona berisi minimal satu centroid berubah menjadi hijau atau Terisi, sedangkan zona tanpa centroid berwarna merah atau Kosong."*

---

### SLIDE 9: Antarmuka Aplikasi Streamlit & Pengujian Variasi Kepadatan (Bab IV — 4.4 & 4.5)
- **Teks Poin di Slide:**
  - **Antarmuka Web Streamlit (3 Panel + Tab Evaluasi):**
    - *Panel Kiri:* Unggah citra statis, pilihan *Framing* Titik 1–5, ambang *confidence* (`default 0,35`), & *toggle* layer visual.
    - *Panel Tengah & Kanan:* Visualisasi poligon ROI, persentase keterisian, status tiap sub-zona, & tabel koordinat *centroid*.
  - **Hasil Uji 5 Aspek Fungsional & 3 Variasi Kepadatan (55 Citra Uji):**
    - **Sepi ($\le 1$ zona terisi — 12 citra):** Contoh `titik1_img12.jpg` $\rightarrow$ 1 motor, keterisian **20%**.
    - **Sedang ($2\text{–}3$ zona terisi — 25 citra):** Contoh `titik1_img07.jpg` $\rightarrow$ 3 motor, keterisian **40%**.
    - **Padat ($4\text{–}5$ zona terisi — 18 citra):** Contoh `titik1_img02.jpg` $\rightarrow$ 12 motor, keterisian **100%**.
- **Visual:** Pasang **Gambar 4.8** (tampilan penuh aplikasi Streamlit) dan **Gambar 4.9** (perbandingan Sepi, Sedang, Padat).
- **Kalimat Bicara:**  
  *"Seluruh metode diintegrasikan ke antarmuka Streamlit tiga panel untuk memudahkan visualisasi. Pengujian fungsional dan pengujian variasi kepadatan menunjukkan sistem berjalan baik mulai dari kondisi parkir sepi, sedang, hingga kondisi padat dengan 12 motor berhimpitan."*

---

### SLIDE 10: Hasil Evaluasi Confusion Matrix Tingkat Zona (Bab IV — 4.6.2)
*(Ini slide angka puncak skripsi Anda—buat angkanya besar dan tegas!)*
- **Teks & Tabel di Slide (`55 Citra Uji × 5 Zona = 275 Sampel Zona`):**

  | Kondisi Aktual \ Estimasi Sistem | Estimasi: Terisi | Estimasi: Kosong | Total Aktual |
  | :--- | :---: | :---: | :---: |
  | **Aktual: Terisi (*Occupied*)** | **TP = 164** | **FN = 0** | 164 Zona |
  | **Aktual: Kosong (*Vacant*)** | **FP = 6** | **TN = 105** | 111 Zona |

  - **Capaian Metrik Tingkat Zona:**
    - **Akurasi Kesesuaian Zona:** **`97,82%`** (`269` dari `275` zona sesuai)
    - **Precision Zona:** **`96,47%`**
    - **Recall Zona:** **`100,00%`** (`FN = 0`, tidak ada zona terisi yang terlewat)
  - **Kesesuaian per Kelompok:** *Framing* Titik 1–5 berkisar **`96,36% – 100,00%`** | Sepi **`95,00%`**, Sedang **`97,60%`**, Padat **`100,00%`**.
- **Visual:** Tabel 4.10 & ringkasan singkat Tabel 4.11.
- **Kalimat Bicara:**  
  *"Pada evaluasi tingkat zona terhadap total 275 sampel zona, diperoleh True Positive 164 zona, True Negative 105 zona, False Positive 6 zona, dan False Negative 0 zona. Secara keseluruhan sistem mencapai akurasi kesesuaian zona sebesar 97,82%, Precision zona 96,47%, dan Recall zona 100%."*

---

### SLIDE 11: Analisis Kesalahan & Pembahasan Penelitian (Bab IV — 4.6.3 & 4.7)
- **Teks Poin di Slide:**
  - **Analisis 6 Kasus Kesalahan (`FP = 6` atau `2,18%`, `FN = 0`):**
    - Seluruh 6 kasus *False Positive* hanya terjadi pada **zona paling tepi** (**`Zona_01`** di ujung kiri & **`Zona_05`** di ujung kanan) pada kondisi Sepi dan Sedang.
    - **Penyebab:** Posisi kendaraan yang parkir tepat di perbatasan luar zona disertai sedikit pergeseran sudut pandang pengambilan citra secara *handheld* (tanpa tiang kamera permanen), sehingga titik *centroid* masuk beberapa piksel ke garis tepi poligon.
  - **Perbandingan dengan Penelitian Terkait:**
    - Capaian deteksi sepeda motor `YOLO11n` (**`mAP@50 = 99,47%`**) lebih unggul dibanding `YOLOv5` pada Wibisono et al., 2026 (`56,6%`), `YOLOv7` pada Makmur et al., 2025 (`95,3%`), dan `YOLOv8` pada Somantri et al., 2025 (`96,3%`).
- **Visual:** Cuplikan ringkas **Tabel 4.12** (6 baris kasus FP).
- **Kalimat Bicara:**  
  *"Dari 275 zona, hanya terdapat 6 kesalahan False Positive atau 2,18%, yang semuanya berada di zona paling tepi Zona_01 dan Zona_05 akibat posisi objek di perbatasan luar serta pengambilan foto secara handheld tanpa kamera statis permanen. Sebelum masuk ke kesimpulan, izin saya mendemonstrasikan aplikasi secara singkat."*

---

### [JEDA SLIDE $\rightarrow$ DEMO APLIKASI STREAMLIT ~3 MENIT]
*(Tekan `Alt + Tab` ke browser Streamlit yang sudah Anda buka lewat `jalankan_aplikasi.bat`)*:
1. Tunjukkan tampilan awal kosong $\rightarrow$ unggah `titik1_img07.jpg` (otomatis `Titik 1`, `40%`, buka tabel `Koordinat Centroid`).
2. Unggah 1 foto kosong (`titik1_img03.jpg` $\rightarrow$ `0%`) atau foto padat (`titik1_img02.jpg` $\rightarrow$ `100%`), mainkan sebentar *toggle* `Centroid` / `Bounding Box`.
3. Klik tab **`Evaluasi Pengujian`** untuk memperlihatkan angka `99,47%` dan `97,82%` langsung dari program, lalu kembali ke slide terakhir!

---

### SLIDE 12: Kesimpulan & Saran (Bab V)
- **Teks Poin di Slide (Bagi 2 Bagian: Kiri Kesimpulan, Kanan Saran):**
  - **Kesimpulan:**
    1. **YOLO11n** berhasil diimplementasikan pada 550 citra (4.158 *bounding box* kelas `motor`, `640×640`, `batch 16`, `100 epoch`) dan mampu mendeteksi sepeda motor berhimpitan tanpa markah.
    2. **Poligon ROI (`Shapely`)** berhasil memetakan 5 sub-zona virtual pada 5 titik *framing* menggunakan uji titik *centroid* dan *point-in-polygon* dengan visualisasi web **Streamlit**.
    3. Evaluasi data *test* menghasilkan **`Precision 98,72%`**, **`Recall 100,00%`**, **`mAP@50 99,47%`**, **`mAP@50–95 75,52%`**, serta **akurasi estimasi 275 zona sebesar `97,82%`** (`TP=164, TN=105, FP=6, FN=0`).
  - **Saran Pengembangan:**
    1. Menggunakan **kamera pengawas tetap (CCTV)** pada tiang permanen guna menghilangkan pergeseran *framing* pada zona tepi.
    2. Mengembangkan sistem dari citra statis ke pemantauan **aliran video (*real-time video*)**.
    3. Memperluas dataset untuk kondisi **malam hari** dan multi-kelas kendaraan di area pelabuhan.
- **Kalimat Bicara:**  
  *"Sebagai penutup, kesimpulan penelitian ini menunjukkan kombinasi YOLO11n dan Poligon ROI mampu mendeteksi sepeda motor dengan mAP@50 99,47% dan mengestimasi keterisian 275 zona parkir virtual dengan akurasi 97,82%. Untuk penelitian selanjutnya disarankan penggunaan kamera tetap CCTV secara real-time serta penambahan variasi kondisi malam hari."*

---

### SLIDE 13: Penutup
- **Teks di Slide:**
  - **Terima Kasih**
  - *Mohon Masukan, Saran, dan Arahan dari Bapak Komisi Pembimbing & Bapak Komisi Penguji*
  - Fatorahman A. Saadu (`07352211031`)
- **Kalimat Bicara:**  
  *"Demikian pemaparan hasil penelitian dan demonstrasi program dari saya. Selanjutnya saya mohon masukan, saran, dan arahan dari Bapak Pembimbing dan Bapak Penguji. Wassalamu’alaikum warahmatullahi wabarakatuh."*

---

## 4 Tips Desain Agar Slide Anda Terlihat Sangat Profesional
1. **Gunakan Tema Warna Bersih (Putih / Abu Muda + Aksen Hijau Tua Unkhair `#15803d`):** Selaras dengan tampilan aplikasi Streamlit Anda sehingga slide dan aplikasi terlihat satu kesatuan desain.
2. **Aturan Maksimal 6 Poin per Slide & Ukuran Huruf Minimal `18–20 pt`:** Jangan pernah menyalin paragraf penuh dari Word ke PPT. Cukup tampilkan poin pendek & angka tebal, sementara penjelasannya Anda ucapkan secara lisan.
3. **Beri Kotak Sorot (*Highlight*) pada 2 Angka Bintang Skripsi Anda:** Tebalkan dan beri warna hijau pada **`mAP@50 = 99,47%`** (Slide 7) dan **`Akurasi Zona = 97,82%`** (Slide 10).
4. **Siapkan Folder Khusus `"Foto Demo Seminar"` di Desktop:** Salin 3 foto andalan (`titik1_img03.jpg` [Kosong], `titik1_img07.jpg` [Sedang - contoh naskah], dan `titik1_img02.jpg` [Padat]) ke satu folder di Desktop supaya saat klik *Browse files* di depan penguji Anda tidak perlu mencari-cari folder terlalu lama!
