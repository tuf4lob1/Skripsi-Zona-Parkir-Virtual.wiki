# Ringkasan Cepat & Prediksi Pertanyaan Bab I, Bab II, dan Bab III

**Judul Skripsi:** Implementasi YOLO11n dan Poligon ROI untuk Estimasi Keterisian Zona Parkir Virtual Sepeda Motor Berbasis Citra Statis di Pelabuhan Semut Kota Ternate  

Dokumen ini dirangkum **singkat dan padat** khusus untuk menguasai poin inti serta pertanyaan jebakan dosen penguji pada **Bab I (Pendahuluan)**, **Bab II (Tinjauan Pustaka)**, dan **Bab III (Metode Penelitian)**.

---

## BAB I: PENDAHULUAN (Masalah, Ruang Lingkup, & Pertanyaan Kritis)

### Poin Kunci yang Wajib Dikuasai
- **Masalah Utama di Pelabuhan Semut (KSOP Kelas II Ternate):** Aktivitas sepeda motor tinggi (saat kapal bersandar & sore jam pulang kerja), tetapi **area parkir tidak memiliki garis markah fisik** dan motor diparkir **saling berhimpitan**.
- **Solusi Metode:** Menggabungkan **`YOLO11n`** (mendeteksi posisi kotak *bounding box* sepeda motor) + **`Poligon ROI`** (membagi area tanpa markah menjadi 5 sub-zona virtual dan menguji titik tengah/*centroid* motor menggunakan *point-in-polygon*).
- **Benang Merah 3 Rumusan Masalah = 3 Tujuan = 3 Kesimpulan:**
  1. Implementasi **YOLO11n** pada citra statis area parkir Pelabuhan Semut.
  2. Penerapan **Poligon ROI** untuk mengestimasi status keterisian zona (`Terisi` / `Kosong`).
  3. Evaluasi performa deteksi **YOLO11n** (`Precision, Recall, mAP@50, mAP@50–95`) serta kesesuaian estimasi zona (*Confusion Matrix* tingkat zona).

### Pertanyaan Penguji yang Sering Muncul dari Bab I

1. **Kenapa memilih lokasi di Pelabuhan Semut Kota Ternate?**  
   > Karena Pelabuhan Semut memiliki mobilitas kendaraan roda dua yang sangat padat namun **belum memiliki garis markah parkir maupun kamera pemantau**, sehingga tepat menjadi studi kasus pemetaan **zona parkir virtual** tanpa bergantung pada garis cat di aspal.

2. **Kenapa judulnya memakai kata *"Estimasi"* dan *"Zona Parkir Virtual"*?**  
   > Disebut **Zona Parkir Virtual** karena batas ruang parkirnya tidak digambar di aspal, melainkan dipetakan secara digital menggunakan koordinat poligon pada citra. Disebut **Estimasi Keterisian** karena pada area tanpa markah tidak ada kapasitas slot satuan yang kaku, sehingga sistem memperkirakan status ruang per segmen sub-zona (`Terisi` atau `Kosong`).

3. **Kalau hanya citra statis (belum CCTV *real-time*) dan bukan sistem tiket parkir, apa manfaat penelitian ini?**  
   > Sesuai **Batasan Masalah poin 2, 5, dan 7**, di lokasi belum tersedia infrastruktur CCTV tetap. Penelitian ini berfokus membuktikan keandalan **metode komputasi visi (YOLO11n + Poligon ROI)** terlebih dahulu pada citra lapangan nyata (dengan alat bantu visualisasi **Streamlit**) sebagai fondasi ilmiah sebelum diterapkan ke aliran video *real-time* atau sistem manajemen parkir.

4. **Di Rumusan Masalah poin 3 hanya disebut evaluasi performa YOLO11n, kenapa di Bab IV ada evaluasi *Confusion Matrix* Zona?**  
   > Sudah ditegaskan pada **Batasan Masalah poin 6** dan **Subbab 3.2.8**, bahwa evaluasi dilakukan dalam dua tahap yang saling melengkapi: (1) mengevaluasi akurasi deteksi motor oleh YOLO11n, lalu (2) mengevaluasi ketepatan hasil akhir status zona (`Terisi`/`Kosong`) terhadap kondisi sebenarnya (*ground truth*).

---

## BAB II: TINJAUAN PUSTAKA (Kebaruan & Landasan Teori)

### Poin Kunci yang Wajib Dikuasai
- **Posisi Penelitian Anda dibanding 6 Penelitian Terkait (Tabel 2.1):**
  - **Wibisono et al. (2026):** Pakai `YOLOv5` klasifikasi slot (`mAP@0.5 = 56,6%`), lemah saat motor berhimpitan/bayangan $\rightarrow$ Anda pakai **`YOLO11n` + `Poligon ROI`** (`mAP@50 = 99,47%`).
  - **Makmur et al. (2025):** Pakai `YOLOv7 + ROI` untuk **pelanggaran parkir** $\rightarrow$ Anda fokus pada **estimasi keterisian zona parkir virtual** dengan titik *centroid*.
  - **Robbani et al. (2025):** Pakai `YOLOv11` metode interseksi pada **video** $\rightarrow$ Anda pakai **`YOLO11n` pada citra statis + *point-in-polygon* titik *centroid*** agar tidak terhitung ganda.
  - **Somantri et al. (2025) & Faturrohman et al. (2024):** Pakai `YOLOv8` untuk rambu dilarang parkir & keluar-masuk kendaraan $\rightarrow$ Anda fokus pada **keterisian sub-zona parkir tanpa markah**.
  - **Liu et al. (2026):** Memodifikasi arsitektur `PSL-YOLO11` untuk ruang parkir mobil $\rightarrow$ Anda menerapkan **`YOLO11n` standar yang ringan** dipadukan **Poligon ROI** khusus sepeda motor.

- **Konsep Inti Arsitektur YOLO11n (Subbab 2.2 – 2.3):**
  - **Single-Stage Detector:** Memprediksi posisi kotak dan kelas objek sekaligus dalam satu kali proses (lebih cepat dari *Two-Stage* seperti Faster R-CNN).
  - **Struktur YOLO11:** `Backbone` (ekstraksi fitur dengan blok **`C3k2`**, **`SPPF`**, dan atensi spasial **`C2PSA`** untuk mengenali motor yang terhalang sebagian/*partial occlusion*), `Neck` (`FPN + PAN` penggabung fitur multi-skala), dan `Head` (*anchor-free* + *decoupled head* + penyaringan kotak bertumpuk dengan **NMS**).
  - **3 Fungsi *Loss* Pelatihan:** `box_loss` (ketepatan posisi kotak), `cls_loss` (ketepatan kelas), `dfl_loss` (*Distribution Focal Loss* penghalus tepi kotak).
  - **Spesifikasi `YOLO11n` (Nano):** ~**2,6 juta parameter** dan **6,5 GFLOPs** (paling ringan & hemat komputasi).

- **5 Alat Pendukung Utama (Subbab 2.6):**
  `Python` (bahasa utama), `Ultralytics` (pelatihan & inferensi YOLO11n), `OpenCV` (olah citra & visualisasi warna), `Shapely` (geometri `Point` & `Polygon`), `Streamlit` (antarmuka web demonstrasi).

### Pertanyaan Penguji yang Sering Muncul dari Bab II

1. **Apa perbedaan *Single-Stage Detector* dengan *Two-Stage Detector*?**  
   > *Two-Stage* memisahkan pencarian kandidat wilayah (*region proposal*) dan klasifikasi kelas menjadi dua langkah sehingga lebih lambat. *Single-Stage* seperti YOLO menebak koordinat kotak dan kelas objek secara langsung dalam satu jaringan tunggal sehingga jauh lebih cepat dan ringan.

2. **Apa fungsi NMS (*Non-Maximum Suppression*) dan modul `C2PSA` pada YOLO11?**  
   > **NMS** berfungsi membuang kotak-kotak deteksi ganda yang bertumpuk pada satu motor yang sama dan hanya menyisakan satu kotak dengan skor *confidence* tertinggi. Sedangkan **`C2PSA`** (*Cross Stage Partial with Spatial Attention*) membantu model memusatkan perhatian pada bagian bodi motor yang masih terlihat meskipun tertutup sebagian oleh motor di sebelahnya.

3. **Apa arti `box_loss`, `cls_loss`, dan `dfl_loss` pada grafik pelatihan Anda?**  
   > Ketiganya adalah ukuran tingkat kesalahan model saat belajar: `box_loss` mengukur melesetnya posisi/ukuran kotak, `cls_loss` mengukur kesalahan pengenalan kelas `motor`, dan `dfl_loss` menghaluskan presisi tepi kotak pada detektor *anchor-free*. Semakin kecil nilainya, semakin pintar modelnya.

---

## BAB III: METODE PENELITIAN (Alur, Dataset, & Kriteria Evaluasi)

### Poin Kunci 8 Tahapan Penelitian (Gambar 3.1)
1. **Identifikasi Masalah** (3 masalah utama $\rightarrow$ Tabel 3.1).
2. **Pengumpulan Data Citra** (Kamera HP **Infinix GT 30 64 MP**, bentang area **$\pm 50\text{ m}$**, diambil **Siang 11.00–14.00 WIT** & **Sore 15.00–17.00 WIT**; terkumpul 567 citra mentah $\rightarrow$ diseleksi menjadi **550 citra**).
3. **Persiapan Dataset** (Anotasi manual kelas tunggal `motor` di Ultralytics Platform $\rightarrow$ **546 citra terlabel [4.158 kotak]** + **4 citra kosong tanpa label**; dibagi **80% *train* [440]**, **10% *val* [55]**, **10% *test* [55]**).
4. **Pelatihan & Evaluasi Model YOLO11n** (*Transfer learning* `yolo11n.pt`, `imgsz = 640×640`, `batch = 16`, `100 epoch`; syarat lulus minimal **`mAP@50 >= 0,70 (70%)`**).
5. **Implementasi Poligon ROI & Estimasi Zona** (55 citra uji dikelompokkan ke **5 titik *framing*** [@ 11 citra]; tiap *framing* dipetakan **5 poligon `Zona_01`–`Zona_05`**; uji *centroid* dengan `Shapely` $\rightarrow$ `>= 1` = `Terisi`, `0` = `Kosong`).
6. **Pengembangan Antarmuka** (Web 3 panel berbasis `Streamlit` untuk demonstrasi visual).
7. **Pengujian Sistem** (5 aspek fungsional Tabel 3.4 + 3 skenario kepadatan: *Sepi, Sedang, Padat*).
8. **Analisis Data** (Tahap 1: metrik deteksi YOLO11n; Tahap 2: *Confusion Matrix* tingkat zona `TP, TN, FP, FN` pada 275 sampel zona).

### Pertanyaan Penguji yang Sering Muncul dari Bab III

1. **Kenapa cara pengambilan foto untuk data *Training/Validation* dibedakan dengan data *Test* (Subbab 3.2.2)?**  
   > - Pada **data *training* (440) & *validation* (55)**, sudut, jarak, dan tinggi kamera sengaja dibuat **bervariasi** agar model YOLO11n belajar mengenali bentuk sepeda motor dari berbagai perspektif (tidak mudah gagal saat posisi motor beragam).  
   > - Pada **data *test* (55)**, pengambilan dikelompokkan pada **5 titik pantau (*framing*) tetap** mengacu pada patokan fisik lapangan (tiang bendera, pohon, segmen tembok) agar koordinat **Poligon ROI statis dapat dipetakan secara konsisten** pada setiap kelompok citra uji.

2. **Kenapa pembagian dataset menggunakan rasio `80% : 10% : 10%`?**  
   > Dengan total 550 citra, rasio `80:10:10` memberikan porsi data belajar yang maksimal (**440 citra**) bagi jaringan *deep learning*, sekaligus menyisakan masing-masing **55 citra** yang proporsional untuk pemantauan validasi per *epoch* dan pengujian akhir (tepat terbagi rata menjadi **11 citra untuk masing-masing dari 5 titik *framing***).

3. **Pada diagram alir Gambar 3.1 & Subbab 3.2.4 ada syarat `mAP@50 >= 0,70 (70%)`. Dari mana angka 70% itu dan apakah sempat mengulang pelatihan?**  
   > Angka `0,70` ditetapkan pada perancangan metode sebagai **batas kelayakan minimum (*baseline*)** agar model detektor yang diteruskan ke tahap Poligon ROI tidak memiliki banyak kesalahan deteksi dasar. Pada pelaksanaan pelatihan 100 *epoch*, model langsung mencapai **`mAP@50 = 99,47%`** (jauh melampaui `70%`), sehingga kriteria langsung terpenuhi dalam satu siklus pelatihan tanpa perlu mengulang penyesuaian *hyperparameter*.

4. **Apa bedanya fungsi *Data Validation* (55 citra) dengan *Data Test* (55 citra)? Kenapa tidak digabung saja?**  
   > **Data *Validation*** dipakai oleh Ultralytics *selama proses latihan berlangsung* di setiap akhir *epoch* untuk memantau *overfitting* dan memilih bobot terbaik (`best.pt`). Sedangkan **Data *Test*** benar-benar disimpan terpisah dan baru dibuka *setelah pelatihan selesai* untuk menguji kejujuran performa model pada gambar yang belum pernah dilihat sama sekali.
