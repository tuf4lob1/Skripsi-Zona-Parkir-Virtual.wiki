# Ringkasan Cepat & Prediksi Pertanyaan Bab I, Bab II, Bab III, dan Bab IV

**Judul Skripsi:** Implementasi YOLO11n dan Poligon ROI untuk Estimasi Keterisian Zona Parkir Sepeda Motor di Pelabuhan Semut Kota Ternate  

Dokumen ini dirangkum **singkat dan padat** khusus untuk menguasai poin inti, angka kunci, serta pertanyaan jebakan dosen penguji pada **Bab I (Pendahuluan)**, **Bab II (Tinjauan Pustaka)**, **Bab III (Metode Penelitian)**, dan **Bab IV (Hasil dan Pembahasan)** sesuai naskah hasil skripsi.

---

## BAB I: PENDAHULUAN (Masalah, Ruang Lingkup, & Pertanyaan Kritis)

### Poin Kunci yang Wajib Dikuasai
- **Masalah Utama di Pelabuhan Semut (KSOP Kelas II Ternate):** Aktivitas sepeda motor tinggi (saat kapal penumpang bersandar & sore jam pulang kerja), tetapi **area parkir tidak memiliki garis markah fisik** dan motor diparkir **saling berhimpitan** tanpa jarak standar.
- **Solusi Metode:** Menggabungkan **`YOLO11n`** (mendeteksi posisi kotak *bounding box* sepeda motor) + **`Poligon ROI`** (membagi area tanpa markah menjadi 5 sub-zona virtual dan menguji titik tengah/*centroid* motor menggunakan *point-in-polygon*).
- **Benang Merah 3 Rumusan Masalah = 3 Tujuan = 3 Pembahasan & Kesimpulan:**
  1. Implementasi **YOLO11n** pada citra statis area parkir Pelabuhan Semut Kota Ternate.
  2. Penerapan **Poligon ROI** untuk mengestimasi status keterisian zona parkir virtual (`Terisi` / `Kosong`).
  3. Evaluasi performa deteksi **YOLO11n** (`Precision, Recall, mAP@50, mAP@50–95`) serta kesesuaian estimasi zona (*Confusion Matrix* tingkat zona).

### Pertanyaan Penguji yang Sering Muncul dari Bab I

1. **Kenapa memilih lokasi di Pelabuhan Semut Kota Ternate?**  
   > Karena Pelabuhan Semut memiliki mobilitas kendaraan roda dua yang sangat padat namun **belum memiliki garis markah parkir maupun kamera pemantau**, sehingga tepat menjadi studi kasus pemetaan **zona parkir virtual** tanpa bergantung pada garis cat di lapangan.

2. **Kenapa menggunakan istilah *"Estimasi Keterisian"* dan konsep *"Zona Parkir Virtual"*?**  
   > Disebut **Zona Parkir Virtual** karena batas ruang parkirnya tidak digambar secara fisik di lantai parkir, melainkan dipetakan secara digital menggunakan koordinat poligon pada citra. Disebut **Estimasi Keterisian** karena pada area tanpa markah tidak ada kapasitas slot satuan yang kaku, sehingga sistem memperkirakan status ruang per segmen sub-zona (`Terisi` atau `Kosong`).

3. **Kalau hanya citra statis (belum CCTV *real-time*) dan bukan sistem tiket parkir, apa manfaat penelitian ini?**  
   > Sesuai **Batasan Masalah poin 2, 5, dan 7**, penelitian ini berfokus membuktikan keandalan **metode *computer vision* (YOLO11n + Poligon ROI)** terlebih dahulu pada citra statis lapangan nyata (dengan alat bantu visualisasi **Streamlit**) sebagai fondasi ilmiah dan informasi awal bagi pengelola pelabuhan sebelum dikembangkan ke aliran video *real-time* atau sistem informasi manajemen parkir.

4. **Di Rumusan Masalah poin 3 hanya disebut evaluasi performa YOLO11n, kenapa di Bab IV ada evaluasi *Confusion Matrix* Zona?**  
   > Sudah ditegaskan pada **Batasan Masalah poin 6** dan **Subbab 3.2.8**, bahwa evaluasi dilakukan dalam dua tahap yang saling berkaitan: (1) mengevaluasi performa deteksi objek sepeda motor oleh YOLO11n, lalu (2) mengevaluasi tingkat kesesuaian hasil akhir estimasi status zona (`Terisi`/`Kosong`) terhadap kondisi sebenarnya (*ground truth* tingkat zona).

---

## BAB II: TINJAUAN PUSTAKA (Kebaruan & Landasan Teori)

### Poin Kunci yang Wajib Dikuasai
- **Posisi Penelitian Anda dibanding 6 Penelitian Terkait (Tabel 2.1):**
  - **Wibisono et al. (2026):** Pakai `YOLOv5` klasifikasi ketersediaan parkir motor (`F1-score = 0,57`, `mAP@0.5 = 0,566` / `56,6%`), dipengaruhi oklusi, bayangan, & kepadatan $\rightarrow$ Anda pakai **`YOLO11n` + `Poligon ROI`** (`mAP@50 = 99,47%`).
  - **Makmur et al. (2025):** Pakai `YOLOv7 + ROI` untuk **deteksi pelanggaran parkir** (`mAP@0.5 = 0,953` / `95,3%`) $\rightarrow$ Anda fokus pada **estimasi keterisian zona parkir virtual** berbasis titik *centroid*.
  - **Robbani et al. (2025):** Pakai `YOLOv11` metode interseksi pada **video pengawasan** (`mAP@50–95 = 0,926` terang & `0,859` minim cahaya) $\rightarrow$ Anda pakai **`YOLO11n` pada citra statis + *point-in-polygon* titik *centroid*** tanpa pelacakan video.
  - **Somantri et al. (2025) & Faturrohman et al. (2024):** Pakai `YOLOv8` untuk area rambu dilarang parkir (`mAP@50 = 96,3%`) & klasifikasi keluar-masuk kendaraan (`mAP@50 = 89,8%`) $\rightarrow$ Anda fokus pada **keterisian sub-zona parkir tanpa markah**.
  - **Liu et al. (2026):** Memodifikasi arsitektur `PSL-YOLO11` untuk ruang parkir (`mAP = 93,8%`) $\rightarrow$ Anda menerapkan **`YOLO11n` standar tanpa modifikasi arsitektur** dipadukan **Poligon ROI** khusus sepeda motor pada citra statis.

- **Konsep Inti Arsitektur YOLO11n (Subbab 2.2 – 2.3):**
  - **Single-Stage Detector:** Memprediksi koordinat lokasi kotak dan kelas objek sekaligus dalam satu tahapan komputasi (lebih cepat dari *Two-Stage* yang memisahkan pembentukan kandidat wilayah dan klasifikasi).
  - **Struktur YOLO11 (Gambar 2.1):** `Backbone` (ekstraksi fitur dengan blok **`C3k2`**, **`SPPF`**, dan atensi spasial **`C2PSA`** untuk memfokuskan area spasial objek yang mengalami *partial occlusion*), `Neck` (`FPN + PAN`), dan `Head` (*anchor-free* + *decoupled head* + penyaringan kotak tumpang tindih dengan **NMS**).
  - **3 Fungsi *Loss* Pelatihan:** `box_loss` (ketepatan koordinat kotak), `cls_loss` (ketepatan kelas objek), `dfl_loss` (*Distribution Focal Loss* penyempurnaan batas *bounding box*).
  - **Spesifikasi `YOLO11n` (Nano):** ~**2,6 juta parameter** dan **6,5 GFLOPs** (paling ringan & efisien untuk deteksi *single-class* sepeda motor).

- **Konsep Poligon ROI & 5 Alat Pendukung (Subbab 2.4 – 2.6):**
  - **Poligon ROI & Centroid (Persamaan 2.1):** Poligon disusun minimal 3 titik koordinat tertutup mengikuti perspektif kamera, dibagi menjadi 5 segmen (`Zona_01` s.d. `Zona_05`). Posisi motor diwakili 1 titik tengah $(C_x, C_y)$ agar motor berhimpitan **tidak terhitung ganda** pada dua zona bersebelahan, lalu diuji *point-in-polygon* (`centroid >= 1` $\rightarrow$ `Terisi`, `centroid = 0` $\rightarrow$ `Kosong`).
  - **5 Perangkat Lunak/Pustaka:** `Python` (integrasi sistem), `Ultralytics` (anotasi, pelatihan *cloud*, & inferensi YOLO11n), `OpenCV` (baca citra, skala resolusi, & gambar visualisasi), `Streamlit` (antarmuka web interaktif), `Shapely` (geometri planar `Point` & `Polygon`).

### Pertanyaan Penguji yang Sering Muncul dari Bab II

1. **Apa perbedaan *Single-Stage Detector* dengan *Two-Stage Detector*?**  
   > *Two-Stage* memisahkan pembentukan kandidat wilayah (*region proposal*) dengan klasifikasi objek menjadi dua tahap sehingga lebih berat. *Single-Stage* seperti YOLO memprediksi koordinat lokasi *bounding box* dan kelas objek secara langsung dalam satu jaringan tunggal sehingga jauh lebih cepat dan efisien.

2. **Apa fungsi NMS (*Non-Maximum Suppression*) dan modul `C2PSA` pada YOLO11?**  
   > **NMS** berfungsi menyaring beberapa kotak prediksi yang tumpang tindih pada satu motor yang sama dan hanya mempertahankan satu *bounding box* dengan skor *confidence* tertinggi. Sedangkan **`C2PSA`** (*Cross Stage Partial with Spatial Attention*) meningkatkan fokus jaringan pada fitur spasial sepeda motor yang tertutup sebagian (*partial occlusion*) oleh motor di sebelahnya.

3. **Apa arti `box_loss`, `cls_loss`, dan `dfl_loss` pada pelatihan YOLO11?**  
   > Ketiganya adalah fungsi kerugian (*loss function*) selama pelatihan: `box_loss` mengukur ketepatan regresi koordinat kotak, `cls_loss` mengukur ketepatan klasifikasi kelas objek, dan `dfl_loss` menyempurnakan batas *bounding box* pada mekanisme *anchor-free*. Semakin kecil nilainya, semakin akurat prediksi model.

---

## BAB III: METODE PENELITIAN (Alur, Dataset, & Kriteria Evaluasi)

### Poin Kunci 8 Tahapan Penelitian (Gambar 3.1)
1. **Identifikasi Masalah** (3 masalah utama & arah penyelesaian $\rightarrow$ Tabel 3.1).
2. **Pengumpulan Data Citra** (Kamera HP **Infinix GT 30 64 MP**, bentang area **$\pm 50\text{ m}$**, waktu **Siang** & **Sore**; target **550 citra statis**).
3. **Persiapan Dataset** (Tabel 3.2: Pemeriksaan kelayakan citra, anotasi manual kelas tunggal sepeda motor di Ultralytics Platform dengan sebagian kecil *background images* 0%–10%, pembagian **80% *training* [440]**, **10% *validation* [55]**, **10% *test* [55]**).
4. **Pelatihan & Evaluasi Model YOLO11n** (Tabel 3.3 & Gambar 3.2: *Transfer learning* `yolo11n.pt`, `image size = 640×640`, `batch size = 16`, `100 epoch`; kriteria kelayakan minimal **`mAP@50 >= 0,70 (70%)`**).
5. **Implementasi Poligon ROI & Estimasi Zona** (Gambar 3.3: Pengelompokan 55 citra uji berdasarkan kemiripan *framing*, penentuan koordinat `Zona_01`–`Zona_05`, hitung *centroid* + operasi *point-in-polygon* `Shapely` $\rightarrow$ `>= 1` = `Terisi`, `0` = `Kosong`).
6. **Pengembangan Antarmuka** (Gambar 3.4: Aplikasi web berbasis `Streamlit` untuk visualisasi dan demonstrasi hasil).
7. **Pengujian Sistem** (Tabel 3.4: 5 aspek pengujian meliputi *Input citra, Deteksi sepeda motor, Estimasi keterisian zona, Tampilan hasil,* dan *Kondisi kepadatan*).
8. **Analisis Data** (Tahap 1: metrik deteksi YOLO11n; Tahap 2: *Confusion Matrix* tingkat zona `TP, TN, FP, FN` dengan rumus akurasi `(TP + TN) / (TP + TN + FP + FN)`).

### Pertanyaan Penguji yang Sering Muncul dari Bab III

1. **Kenapa cara pengambilan foto untuk data *Training/Validation* dibedakan dengan data *Test* (Subbab 3.2.2)?**  
   > - Pada **data *training* (440) & *validation* (55)**, sudut pandang (*framing*), jarak, dan tinggi kamera sengaja dibuat **bervariasi** agar model YOLO11n mampu mempelajari fitur visual sepeda motor dari berbagai perspektif.  
   > - Pada **data *test* (55)**, pengambilan dikelompokkan ke dalam **5 titik pantau (*spot segmen*) tetap** mengacu pada patokan visual tetap di lapangan agar koordinat **Poligon ROI dapat dipetakan secara konsisten** pada setiap kelompok *framing* citra uji.

2. **Kenapa pembagian dataset menggunakan rasio `80% : 10% : 10%`?**  
   > Dari 550 citra, rasio `80:10:10` memberikan porsi data pelatihan yang optimal (**440 citra**) bagi model *deep learning*, sekaligus menyisakan masing-masing **55 citra** untuk pemantauan validasi per *epoch* dan pengujian akhir (yang pas terbagi rata menjadi **11 citra pada setiap dari 5 kelompok *framing***).

3. **Pada Gambar 3.1 & Subbab 3.2.4 ada syarat `mAP@50 >= 0,70 (70%)`. Dari mana angka 70% itu dan apakah sempat mengulang pelatihan?**  
   > Nilai `0,70` ditetapkan sebagai **ambang batas kelayakan minimal** sebelum model dilanjutkan ke tahap pemetaan Poligon ROI. Jika di bawah `0,70`, harus dilakukan penyesuaian *hyperparameter* atau pemeriksaan anotasi lalu dilatih ulang. Karena hasil pengujian langsung mencapai **`mAP@50 = 99,47%`**, kriteria langsung terpenuhi tanpa pengulangan pelatihan.

4. **Apa bedanya fungsi *Data Validation* (55 citra) dengan *Data Test* (55 citra)?**  
   > **Data *Validation*** digunakan *selama pelatihan berlangsung* pada setiap akhir *epoch* untuk memantau penurunan *loss*, mencegah *overfitting*, dan memilih bobot terbaik (`best.pt`). Sedangkan **Data *Test*** disisihkan secara terpisah untuk evaluasi akhir model dan pengujian Poligon ROI pada citra yang belum pernah dilihat selama pelatihan.

---

## BAB IV: HASIL DAN PEMBAHASAN (Temuan Data, Evaluasi Model, ROI, & Analisis Kesalahan)

### Poin Kunci Hasil Penelitian (Subbab 4.1 – 4.7)

1. **Hasil Pengumpulan, Seleksi, Anotasi, & Split Dataset (Subbab 4.1 | Tabel 4.1 | Gambar 4.1–4.2):**
   - Pengambilan citra sepanjang **$\pm 50\text{ m}$** menggunakan kamera HP **64 MP** pada 2 waktu: **Siang (`11.00–14.00 WIT`, matahari penuh)** dan **Sore (`15.00–17.00 WIT`, bayangan miring & jam pulang kerja)**.
   - Terkumpul **567 citra mentah (`.jpg`)** $\rightarrow$ disaring 17 citra yang duplikat sudutnya terlalu identik $\rightarrow$ terpilih **550 citra layak olah**.
   - **Anotasi di Ultralytics Platform (1 kelas `motor`):** **546 citra berlabel** menghasilkan **4.158 instans *bounding box***, sedangkan **4 citra area parkir kosong sengaja tanpa label** (*background images*) untuk menguji kondisi parkir kosong & menekan *False Positive*.
   - **Split Dataset (Tabel 4.1):** `Training` = **440 citra (80%)**, `Validation` = **55 citra (10%)**, `Test` = **55 citra (10%, memuat 247 objek motor aktual)**.

2. **Konfigurasi, Validasi, & Pengujian Model YOLO11n (Subbab 4.2 | Tabel 4.2–4.3 | Gambar 4.3–4.5):**
   - **Lingkungan & Parameter (Tabel 4.2):** Ultralytics Platform (*Cloud Training* **GPU RTX 5090**), *transfer learning* `yolo11n.pt`, `image size = 640×640`, `batch size = 16`, `100 epochs`, durasi pelatihan selesai dalam **`2 Menit`**.
   - **Tren Validasi Selama 100 Epoch (Gambar 4.3):** Turun stabil tanpa lonjakan *overfitting*: `val/box_loss` turun dari **`1,13` $\rightarrow$ `0,89`** dan `val/cls_loss` turun dari **`1,33` $\rightarrow$ `0,35`**.
   - **Hasil Pengujian pada 55 Citra Data Test (Tabel 4.3 & Gambar 4.4):**
     - **`Precision` = `98,72%`** (`0,9872`) $\rightarrow$ ketepatan tinggi, minim salah deteksi objek non-motor (pagar/gerobak/bayangan).
     - **`Recall` = `100,00%`** (`1,0000`) $\rightarrow$ seluruh **247 motor aktual** terdeteksi semua tanpa terlewat (`FN deteksi = 0`).
     - **`mAP@50` = `99,47%`** (`0,9947`) $\rightarrow$ melampaui kriteria **`> 0,70`** (*Memenuhi Kriteria*).
     - **`mAP@50–95` = `75,52%`** (`0,7552`) $\rightarrow$ posisi kotak presisi secara spasial pada IoU ketat `0,50–0,95`.
   - **Contoh Visual Deteksi (Gambar 4.5):** Berkat blok `C3k2`, atensi spasial `C2PSA`, dan penyaringan `NMS`, motor yang berhimpitan tetap terpisah baik dengan skor *confidence* **`69,2% – 90,0%`**.

3. **Pemetaan Poligon ROI, Hitungan Centroid, & Status Zona (Subbab 4.3 | Tabel 4.4–4.6 | Gambar 4.6–4.7):**
   - **5 Kelompok Framing Data Uji (Tabel 4.4 — @ 11 citra, masing-masing 5 zona `Zona_01`–`Zona_05`):**
     - *Framing titik 1:* Tembok biru-putih dekat tiang bendera & pohon beringin.
     - *Framing titik 2:* Tembok biru-putih bagian tengah (depan tulisan *Tara No Ate*).
     - *Framing titik 3:* Perbatasan tembok biru-putih & dinding keramik hitam.
     - *Framing titik 4:* Tembok biru-putih dengan latar arah Gunung Gamalama.
     - *Framing titik 5:* Tembok biru-putih di bawah area pepohonan rindang.
   - **Contoh Hitungan pada `titik1_img07.jpg` (Resolusi `2400×1792`, 3 Motor — Persamaan 4.1–4.2 & Tabel 4.5–4.6):**
     - **Objek 1** (`conf 0,86`, bbox `1412, 973, 1742, 1486`): $C_x = \lfloor \frac{1412+1742}{2} \rfloor = 1577$, $C_y = \lfloor \frac{973+1486}{2} \rfloor = 1229$ $\rightarrow$ masuk **`Zona_04`**.
     - **Objek 2** (`conf 0,86`, centroid `1330, 1252`) & **Objek 3** (`conf 0,84`, centroid `1093, 1279`) $\rightarrow$ keduanya masuk **`Zona_03`**.
     - **Hasil Status:** `Zona_03` (2 centroid) & `Zona_04` (1 centroid) = **`Terisi` (Poligon Hijau)**; `Zona_01`, `Zona_02`, `Zona_05` (0 centroid) = **`Kosong` (Poligon Merah)** $\rightarrow$ Keterisian **`40%` (2 dari 5 zona terisi)**.

4. **Antarmuka Streamlit & Pengujian Sistem (Subbab 4.4 – 4.5 | Tabel 4.7–4.8 | Gambar 4.8–4.9):**
   - **3 Panel Streamlit (Gambar 4.8):** *Panel Kiri* (pilih/unggah citra, pilih *Framing* Titik 1–5, *slider* ambang *confidence* `0,35`, *toggle* layer visual), *Panel Tengah* (visualisasi OpenCV kotak + *centroid* + poligon hijau/merah + kartu info proses), *Panel Kanan* (persentase keterisian, 4 kartu ringkasan, daftar status sub-zona, & tabel koordinat *centroid*).
   - **Pengujian 5 Aspek Fungsional (Tabel 4.7):** Seluruh aspek berstatus **`Sesuai`**.
   - **Pengujian 3 Variasi Kepadatan pada 55 Citra Uji (Tabel 4.8 & Gambar 4.9):**
     - **Sepi ($\le 1$ zona terisi — 12 citra):** sampel `titik1_img12.jpg` $\rightarrow$ 1 motor, 1 zona Terisi (`20%`).
     - **Sedang (2–3 zona terisi — 25 citra):** sampel `titik1_img07.jpg` $\rightarrow$ 3 motor, 2 zona Terisi (`40%`) / `titik1_img08.jpg` (`60%`).
     - **Padat (4–5 zona terisi — 18 citra):** sampel `titik1_img02.jpg` $\rightarrow$ 12 motor berhimpitan, 5 zona Terisi (`100%`).

5. **Analisis Data, Confusion Matrix 275 Zona, & Analisis Kesalahan (Subbab 4.6 – 4.7 | Tabel 4.9–4.12):**

   | Ringkasan Evaluasi | Capaian Nilai / Rincian Utama | Makna & Interpretasi |
   | :--- | :--- | :--- |
   | **Validation vs Test (Tabel 4.9)** | Val: `P=98,60%`, `R=96,00%`, `mAP50=98,90%`, `mAP50-95=76,90%`<br>Test: `P=98,72%`, `R=100,00%`, `mAP50=99,47%`, `mAP50-95=75,52%` | Performa konsisten antara validasi & pengujian akhir (**tidak *overfitting***). |
   | **Confusion Matrix 275 Zona (Tabel 4.10)** | `55 citra × 5 zona = 275 zona` (164 aktual Terisi, 111 aktual Kosong)<br>**`TP = 164`**, **`TN = 105`**, **`FP = 6`**, **`FN = 0`** | **269 dari 275 zona sesuai**; tidak ada satu pun zona terisi yang terlewat (`FN = 0`). |
   | **Metrik Tingkat Zona** | **Akurasi = `97,82%`** \| **Precision Zona = `96,47%`** \| **Recall Zona = `100,00%`** | Kombinasi YOLO11n + Poligon ROI sangat akurat mengestimasi status zona. |
   | **Kesesuaian per Framing (Tabel 4.11)** | Titik 1: `98,18%` (`FP=1`), Titik 2: `96,36%` (`FP=2`), **Titik 3: `100,00%` (`FP=0`)**, Titik 4: `98,18%` (`FP=1`), Titik 5: `96,36%` (`FP=2`) | Seluruh titik pantau mencapai kesesuaian di atas `96%`. |
   | **Kesesuaian per Kepadatan (Tabel 4.11)** | Sepi (60 zona): `95,00%` (`FP=3`), Sedang (125 zona): `97,60%` (`FP=3`), **Padat (90 zona): `100,00%` (`FP=0`)** | Parkir padat berhimpitan tetap terestimasi `100%` akurat. |
   | **Analisis 6 Kesalahan (Tabel 4.12)** | **6 kasus `FP` (`2,18%`)**, semuanya di **`Zona_01` (2 kasus)** & **`Zona_05` (4 kasus)** saat kondisi Sepi & Sedang | Motor diparkir tepat di garis batas luar + sedikit pergeseran sudut foto *handheld* menggeser *centroid* masuk poligon tepi. |
   | **Keunggulan vs Studi Terkait (Subbab 4.7)** | `mAP@50 = 99,47%` unggul atas Wibisono/`YOLOv5` (`56,6%`), Makmur/`YOLOv7` (`95,3%`), & Somantri/`YOLOv8` (`96,3%`) | Membuktikan efektivitas arsitektur YOLO11n pada deteksi motor *single-class*. |

### Pertanyaan Penguji yang Sering Muncul dari Bab IV

1. **Pada Subbab 4.1.2 & Gambar 4.2, total dataset 550 citra (dari 567 citra mentah), kenapa hanya 546 citra yang diberi label (4.158 kotak) dan 4 citra tidak diberi label?**  
   > Sebanyak 17 citra mentah dibuang saat seleksi awal karena sudut pengambilannya terlalu identik (duplikat). Dari 550 citra terpilih, **4 citra sengaja dibiarkan tanpa label (*background images*)** karena merupakan foto kondisi area parkir yang benar-benar kosong tanpa motor. Sesuai panduan Ultralytics, ini penting untuk menguji kondisi parkir kosong sekaligus melatih model agar tidak memunculkan *False Positive* pada latar tembok/lantai kosong.

2. **Pelatihan hanya butuh 2 menit dan nilai *Recall* pada Data Test mencapai `100,00%`. Apakah model Anda tidak mengalami *overfitting*?**  
   > Pelatihan cepat (**2 menit untuk 100 *epoch***) karena dijalankan di *cloud* Ultralytics menggunakan **GPU kelas tinggi RTX 5090** dengan model ringan `YOLO11n` (2,6 juta parameter). Model **terbukti tidak *overfitting*** dari dua indikator:  
   > 1. Pada **Gambar 4.3**, kurva `val/box_loss` (`1,13` $\rightarrow$ `0,89`) dan `val/cls_loss` (`1,33` $\rightarrow$ `0,35`) terus turun stabil tanpa pernah memantul naik di akhir *epoch*.  
   > 2. Pada **Tabel 4.9**, capaian di *Data Validation* (`mAP@50 = 98,90%`) dan *Data Test* yang belum pernah dilihat model (`mAP@50 = 99,47%`, 247 motor aktual) sangat konsisten dan tidak anjlok.

3. **Kenapa pada Tabel 4.3 nilai `mAP@50` mencapai `99,47%`, tetapi pada `mAP@50–95` nilainya `75,52%`? Kenapa turun sekitar 24%?**  
   > Itu karakteristik normal pada evaluasi deteksi objek. `mAP@50` menganggap deteksi benar selama tumpang tindih kotak prediksi dengan anotasi (*IoU*) minimal **50% (`0,50`)**. Sedangkan `mAP@50–95` merata-ratakan performa hingga ambang **IoU sangat ketat `0,95` (95% persis menempel garis anotasi)**. Pada motor yang berhimpitan atau miring, pergeseran tepi kotak beberapa piksel saja sudah menurunkan skor di IoU `0,90–0,95`. Nilai **`75,52%`** pada `mAP@50–95` justru tergolong tinggi dan sangat presisi untuk menghasilkan titik tengah (*centroid*) yang akurat.

4. **Pada Tabel 4.6 (`titik1_img07.jpg`), `Zona_03` berisi 2 motor sedangkan `Zona_04` berisi 1 motor, kenapa keduanya sama-sama berstatus `Terisi`?**  
   > Karena pada area parkir tanpa garis markah per slot individu, satu segmen sub-zona poligon memiliki lebar yang dapat memuat lebih dari 1 motor. Sesuai aturan penentuan status zona (Subbab 4.3.3), status keterisian bersifat biner per sub-zona: selama terdapat **minimal satu titik *centroid* (`>= 1`)** di dalam poligon, zona tersebut dinyatakan **`Terisi` (Hijau)**, meskipun jumlah unit motor di dalamnya (1 atau 2 motor) tetap tercatat dan ditampilkan secara rinci pada panel kanan antarmuka Streamlit.

5. **Dari mana asal angka `275 zona` pada *Confusion Matrix* Tabel 4.10 dan bagaimana mendapatkan akurasi `97,82%`?**  
   > Pengujian dilakukan pada **55 citra *data test*** (5 titik *framing* $\times$ 11 citra), di mana setiap citra dipetakan menjadi **5 sub-zona (`Zona_01` s.d. `Zona_05`)**, sehingga total evaluasi adalah **`55 × 5 = 275 sampel zona`** (terdiri atas 164 zona aktual Terisi dan 111 zona aktual Kosong). Dari 275 zona tersebut, sistem menebak benar **`TP = 164`** dan **`TN = 105`** (`164 + 105 = 269 zona benar`), dengan kesalahan hanya **`FP = 6`** dan **`FN = 0`**, sehingga akurasinya adalah `269 / 275 × 100% = 97,82%`.

6. **(Pertanyaan Jebakan Tabel 4.11 & 4.12!) Mengapa justru pada Kondisi Padat akurasinya `100,00%` (`FP = 0`), sedangkan 6 kesalahan (`FP = 6`) malah muncul di Kondisi Sepi (`95,00%`) dan Sedang (`97,60%`) hanya pada `Zona_01` dan `Zona_05`?**  
   > - **Kenapa hanya terjadi di `Zona_01` (tepi kiri) dan `Zona_05` (tepi kanan)?** Berdasarkan **Tabel 4.12**, keenam kasus *False Positive* disebabkan oleh sepeda motor yang parkir persis menempel di luar garis batas tepi area pantau, ditambah adanya sedikit pergeseran sudut pandang (*framing*) karena foto diambil menggunakan tangan (*handheld*, bukan CCTV tiang permanen). Akibatnya, titik *centroid* motor di perbatasan luar ikut bergeser masuk ke poligon paling pinggir (`Zona_01` atau `Zona_05`) yang seharusnya masih `Kosong`.  
   > - **Kenapa di Kondisi Padat justru `100,00%` (`FP = 0`)?** Karena *False Positive* hanya bisa terjadi pada zona yang **kondisi aslinya `Kosong`**. Saat kondisi parkir padat, hampir seluruh zona termasuk zona pinggir memang sudah benar-benar terisi motor secara aktual (`79 dari 90 zona` aktual Terisi), dan karena `FN = 0`, status zona terestimasi `100%` tepat.

7. **Mengapa kesalahan *False Negative* tingkat zona bisa `FN = 0` (*Recall* zona `100,00%`)?**  
   > Karena didukung oleh dua faktor sekaligus: (1) model YOLO11n memiliki *Recall* deteksi objek **`100,00%`** pada data uji sehingga tidak ada motor yang gagal terdeteksi, dan (2) aturan zona hanya mensyaratkan **minimal 1 *centroid*** di dalam poligon, sehingga pada zona padat yang memuat 2–3 motor berhimpitan, status zona tetap pasti terkunci akurat sebagai `Terisi`.

8. **Bagaimana posisi hasil penelitian Anda jika dibandingkan dengan penelitian terdahulu (Subbab 4.7)?**  
   > Capaian `mAP@50` sebesar **`99,47%`** pada penelitian ini lebih unggul dibandingkan penelitian sejenis pada area parkir sepeda motor/kendaraan yang menggunakan generasi YOLO sebelumnya, seperti **Wibisono et al. (2026)** dengan `YOLOv5` (`56,6%`), **Makmur et al. (2025)** dengan `YOLOv7` (`95,3%`), maupun **Somantri et al. (2025)** dengan `YOLOv8` (`96,3%`), sekaligus menghasilkan tingkat akurasi estimasi zona parkir virtual sebesar **`97,82%`**.
