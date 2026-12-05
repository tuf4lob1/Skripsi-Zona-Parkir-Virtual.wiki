# Panduan Rumus Manual Papan Tulis (Dari Nol) & Jadwal Belajar 7 Hari Menuju Seminar Hasil

**Judul Skripsi:** Implementasi YOLO11n dan Poligon ROI untuk Estimasi Keterisian Zona Parkir Virtual Sepeda Motor Berbasis Citra Statis di Pelabuhan Semut Kota Ternate  

Dokumen ini dibuat khusus untuk Anda yang merasa **belum percaya diri jika tiba-tiba disuruh dosen penguji maju ke papan tulis untuk menghitung rumus secara manual**, sekaligus menjadi **Peta Jadwal Belajar 7 Hari** yang mengurutkan cara membaca ke-4 file panduan di proyek ini agar semuanya dikuasai tuntas dalam 1 minggu.

> **Prinsip Utama supaya Tenang:**  
> Semua rumus di skripsi Anda sebenarnya **hanya memakai tambah (`+`), kurang (`-`), kali (`×`), dan bagi (`/`) anak SMP**! Yang membuatnya terlihat seram hanyalah simbol-simbol matematikanya. Begitu Anda tahu arti simbolnya, hitungannya sangat mudah.

---

## BAGIAN 1: Kamus 6 Simbol Matematika di Skripsi Anda (Wajib Tahu Dulu!)

Sebelum masuk ke rumus, kenali dulu 6 simbol ini supaya tidak bingung saat melihat naskah:

1. **Sistem Koordinat Gambar Komputer `(X, Y)`:**
   - Titik `(0, 0)` selalu berada di **pojok KIRI-ATAS** foto (bukan kiri-bawah!).
   - **`X`** = geser ke **Kanan** (makin ke kanan angkanya makin besar).
   - **`Y`** = geser ke **Bawah** (makin ke bawah angkanya makin besar).
2. **$(x_{\min}, y_{\min})$ dan $(x_{\max}, y_{\max})$:**
   - $(x_{\min}, y_{\min})$ atau `(x1, y1)` = titik pojok **kiri-atas** kotak motor.
   - $(x_{\max}, y_{\max})$ atau `(x2, y2)` = titik pojok **kanan-bawah** kotak motor.
3. **Simbol Kurung Bawah $\lfloor \dots \rfloor$ (*Floor*):**
   - Artinya cuma: **"buang angka koma di belakangnya (bulatkan ke bawah)"**.
   - Contoh: $\lfloor 15,8 \rfloor = 15$ dan $\lfloor 1229,5 \rfloor = 1229$. (Di Python sama dengan `int(...)`).
4. **Simbol Melengkung ke Bawah $\cap$ (*Irisan / Intersection*):**
   - Artinya: **bagian tengah yang saling bertumpukan** antara dua kotak.
5. **Simbol Melengkung ke Atas $\cup$ (*Gabungan / Union*):**
   - Artinya: **total luas gabungan** dua kotak (`Luas Kotak 1 + Luas Kotak 2 - Luas Tumpang Tindih`).
6. **Simbol Sigma $\sum_{i=1}^{N}$:**
   - Artinya cuma: **"jumlahkan semuanya"**! Kalau di depannya ada $\frac{1}{N} \sum$, itu artinya **hitung nilai rata-rata biasa**.

---

## BAGIAN 2: 8 Rumus Papan Tulis (YOLO, Centroid, ROI, & Evaluasi) — Langkah demi Langkah

Jika dosen berkata: *"Coba maju ke papan tulis, beri contoh hitungan manual rumus X!"*, **pakai angka bulat kecil** supaya Anda bisa menghitung di luar kepala tanpa kalkulator!

---

### RUMUS 1 (YOLO Dasar): Mengubah Isi File Label `.txt` YOLO ke Piksel Gambar
**Kapan ditanyakan?** Saat penguji bertanya: *"Format anotasi YOLO itu isinya apa, dan bagaimana mengubahnya jadi koordinat piksel?"*

Di file `.txt` YOLO, angkanya berupa desimal `0` sampai `1`:
```text
kelas   x_tengah   y_tengah   lebar_kotak   tinggi_kotak
  0       0.50       0.50        0.20          0.40
```

**Contoh Hitung di Papan Tulis (Misal ukuran foto kecil `100 × 100` piksel):**
1. **Kalikan ke ukuran foto:**
   - $x_{\text{tengah}} = 0,50 \times 100 = 50$
   - $y_{\text{tengah}} = 0,50 \times 100 = 50$
   - $\text{Lebar } (w) = 0,20 \times 100 = 20$ (setengah lebarnya $= 10$)
   - $\text{Tinggi } (h) = 0,40 \times 100 = 40$ (setengah tingginya $= 20$)
2. **Cari pojok kiri-atas `(x1, y1)` dan kanan-bawah `(x2, y2)`:**
   - $x_1 = 50 - 10 = \mathbf{40}$, $\quad y_1 = 50 - 20 = \mathbf{30}$
   - $x_2 = 50 + 10 = \mathbf{60}$, $\quad y_2 = 50 + 20 = \mathbf{70}$
   - Jadi kotak pikselnya adalah **`(40, 30)` sampai `(60, 70)`**!

---

### RUMUS 2 (YOLO Inti — Persamaan 2.4): Menghitung Manual IoU (*Intersection over Union*)
**Kapan ditanyakan?** Ini soal papan tulis **paling favorit penguji Computer Vision**!  
**Rumus di Naskah:**
$$\text{IoU} = \frac{\text{Area}(B_{\text{pred}} \cap B_{\text{gt}})}{\text{Area}(B_{\text{pred}} \cup B_{\text{gt}})} = \frac{\text{Luas Irisan}}{\text{Luas Gabungan}}$$

**Cara Mengerjakan di Papan Tulis (Gunakan Angka Kecil Ini!):**

Misalkan:
- **Kotak Asli / Ground Truth ($B_{\text{gt}}$)** = dari `(1, 1)` sampai `(5, 5)`
- **Kotak Prediksi YOLO ($B_{\text{pred}}$)** = dari `(2, 2)` sampai `(6, 6)`

Gambar sketsa 2 kotak bertumpuk ini di papan tulis:
```text
(1,1)───────────┐
  │  Kotak Asli │
  │    (2,2)────┼──────┐
  │      │IRISAN│      │
  └──────┼──────┘(5,5) │
         │Kotak Prediksi│
         └─────────────┘(6,6)
```

**Ikuti 4 Langkah Mudah Ini:**

- **Langkah 1 — Hitung Luas Masing-Masing Kotak (`Lebar × Tinggi`):**
  - $\text{Luas Asli} = (5 - 1) \times (5 - 1) = 4 \times 4 = \mathbf{16}$
  - $\text{Luas Prediksi} = (6 - 2) \times (6 - 2) = 4 \times 4 = \mathbf{16}$

- **Langkah 2 — Cari Kotak Irisan di Tengah ($\cap$):**
  - Batas kiri irisan = ambil angka kiri **terbesar**: $\max(1, 2) = \mathbf{2}$
  - Batas atas irisan = ambil angka atas **terbesar**: $\max(1, 2) = \mathbf{2}$
  - Batas kanan irisan = ambil angka kanan **terkecil**: $\min(5, 6) = \mathbf{5}$
  - Batas bawah irisan = ambil angka bawah **terkecil**: $\min(5, 6) = \mathbf{5}$
  - Maka kotak irisannya dari `(2, 2)` sampai `(5, 5)`:
    $$\text{Luas Irisan} = (5 - 2) \times (5 - 2) = 3 \times 3 = \mathbf{9}$$

- **Langkah 3 — Hitung Luas Gabungan ($\cup$):**
  - Jangan lupa **dikurangi Luas Irisan** supaya bagian tengah tidak terhitung dua kali!
    $$\text{Luas Gabungan} = \text{Luas Asli} + \text{Luas Prediksi} - \text{Luas Irisan} = 16 + 16 - 9 = \mathbf{23}$$

- **Langkah 4 — Bagi Irisan dengan Gabungan:**
  $$\text{IoU} = \frac{9}{23} \approx \mathbf{0,39} \text{ (atau } 39\%)$$
  - **Kesimpulan di papan tulis:** *"Karena syarat `mAP@50` adalah $\text{IoU} \ge 0,50$ (50%), sedangkan ini baru `0,39`, maka kotak prediksi ini dianggap belum tepat. Kalau tadi irisannya misal `12` dan gabungannya `20`, maka $\text{IoU} = 12/20 = \mathbf{0,60}$ ($\ge 0,50$), barulah dianggap **True Positive**!"*

---

### RUMUS 3 (YOLO Pascapemrosesan): Cara Kerja Manual NMS (*Non-Maximum Suppression*)
**Kapan ditanyakan?** Saat penguji bertanya: *"Kalau pada 1 motor muncul 3 kotak deteksi bertumpuk, bagaimana YOLO memilih 1 kotak saja?"*

Tulis 3 langkah singkat ini di papan tulis:
1. Misal pada 1 motor yang sama muncul 2 kotak: **Kotak A (`conf = 0,86`)** dan **Kotak B (`conf = 0,65`)**.
2. Sistem memilih kotak dengan skor tertinggi dulu $\rightarrow$ **Kotak A (`0,86`) disimpan**.
3. Sistem menghitung **IoU** antara Kotak A dan Kotak B. Karena keduanya membungkus motor yang sama, nilai IoU-nya sangat tinggi (misal `IoU = 0,80`, melewati batas NMS `0,45`/`0,70`). Maka **Kotak B langsung dihapus**, sehingga 1 motor hanya punya 1 kotak!

---

### RUMUS 4 (Inti Centroid — Persamaan 2.1 & 4.1): Menghitung Titik Tengah (*Centroid*)
**Rumus di Naskah:**
$$C_x = \left\lfloor \frac{x_{\min} + x_{\max}}{2} \right\rfloor, \qquad C_y = \left\lfloor \frac{y_{\min} + y_{\max}}{2} \right\rfloor$$

**Cara Ingat:** *"Kiri tambah Kanan bagi 2, Atas tambah Bawah bagi 2, kalau ada `,5` buang komanya!"*

```text
(x1, y1) ───────────────┐
   │                    │
   │      ● (Cx, Cy)    │  <-- Titik tepat di tengah kotak
   │                    │
   └─────────────── (x2, y2)
```

1. **Contoh Angka Kecil (Kalau disuruh mengarang soal sendiri di papan tulis):**
   - Kotak motor = `(10, 20)` sampai `(30, 61)`
   - $C_x = \lfloor (10 + 30) / 2 \rfloor = \lfloor 40 / 2 \rfloor = \mathbf{20}$
   - $C_y = \lfloor (20 + 61) / 2 \rfloor = \lfloor 81 / 2 \rfloor = \lfloor 40,5 \rfloor = \mathbf{40}$
   - Titik *centroid* = **`(20, 40)`**.

2. **Contoh Angka Asli Naskah Anda (Tabel 4.5 — `titik1_img07.jpg` Objek 1):**
   - Kotak motor = `(1412, 973)` sampai `(1742, 1486)`
   - $C_x = \lfloor (1412 + 1742) / 2 \rfloor = \lfloor 3154 / 2 \rfloor = \mathbf{1577}$
   - $C_y = \lfloor (973 + 1486) / 2 \rfloor = \lfloor 2459 / 2 \rfloor = \lfloor 1229,5 \rfloor = \mathbf{1229}$
   - Titik *centroid* = **`(1577, 1229)`**.

---

### RUMUS 5 (Poligon ROI): Penskalaan Koordinat Poligon ke Ukuran Foto
**Kapan ditanyakan?** Saat penguji bertanya: *"Koordinat di JSON kamu untuk ukuran `1920 × 1080`, kalau fotonya ukuran lain bagaimana rumusnya?"*

**Rumus:**
$$x_{\text{baru}} = x_{\text{lama}} \times \frac{\text{Lebar Foto}}{\text{Lebar Acuan}}, \qquad y_{\text{baru}} = y_{\text{lama}} \times \frac{\text{Tinggi Foto}}{\text{Tinggi Acuan}}$$

1. **Contoh Angka Kecil Papan Tulis:**
   - Acuan JSON = `100 × 100`, Foto Masuk = `200 × 300` (berarti Lebar naik **2 kali**, Tinggi naik **3 kali**).
   - Titik sudut poligon lama `(10, 50)` menjadi:
     - $x_{\text{baru}} = 10 \times \frac{200}{100} = 10 \times 2 = \mathbf{20}$
     - $y_{\text{baru}} = 50 \times \frac{300}{100} = 50 \times 3 = \mathbf{150}$
   - Titik baru = **`(20, 150)`**.

2. **Contoh Angka Asli Naskah Anda (`2400 × 1792` vs `1920 × 1080`):**
   - Faktor skala $X = \frac{2400}{1920} = \mathbf{1,25}$
   - Faktor skala $Y = \frac{1792}{1080} \approx \mathbf{1,66}$
   - Sudut kiri-atas `Zona_04` `(1185, 555)` $\rightarrow (1185 \times 1,25,\; 555 \times 1,659) = \mathbf{(1481, 921)}$.

---

### RUMUS 6 (Inti Poligon ROI): Uji *Point-in-Polygon* (Cara Membuktikan di Papan Tulis!)
**Kapan ditanyakan?** Saat penguji bertanya: *"Setelah dapat titik centroid `(Cx, Cy)` dan 4 titik sudut poligon zona, bagaimana cara menentukan titik itu di dalam atau di luar poligon?"*

Gambarlah trapesium di papan tulis beserta 2 contoh titik (**Titik A** di dalam, **Titik B** di luar), lalu jelaskan **Metode Sinar Horizontal (*Ray Casting*)**:

```text
      (10, 50) ────────────────── (40, 50)
         /                           \
  ● B(5,70) - - - - (potong 1) - - - -\- - - - (potong 2) - - > [GENAP = LUAR!]
       /                               \
      /        ● A(25, 80) - - - - - - -\- - - - (potong 1x) -> [GANJIL = DALAM!]
     /                                   \
  (8, 100) ────────────────────────── (42, 100)
```

**Penjelasan Lisan Sambil Menunjuk Gambar di Papan Tulis:**
1. *"Dari titik centroid motor, komputer menarik garis lurus imajiner ke arah kanan sampai keluar gambar, lalu menghitung berapa kali garis tersebut menabrak sisi poligon."*
2. **Titik A `(25, 80)`:** Garis ke kanan hanya menabrak sisi kanan poligon **1 kali (Ganjil)** $\rightarrow$ artinya titik berada **DI DALAM poligon (`True`)**!
3. **Titik B `(5, 70)`:** Garis ke kanan menabrak sisi kiri lalu menabrak lagi sisi kanan = **2 kali (Genap)** (atau kalau di sebelah kanan luar = **0 kali / Genap**) $\rightarrow$ artinya titik berada **DI LUAR poligon (`False`)**!
4. *"Jika titik jatuh pas menempel di garis tepi poligon, fungsi `polygon.covers(point)` pada Shapely tetap mengembalikan nilai **`True`**."*

**Lanjutan Penentuan Status Zona & Persentase Keterisian:**
- Hitung jumlah titik yang bernilai `True` di tiap zona ($n$):
  $$\text{Status Zona} = \begin{cases} \text{Terisi (Occupied)}, & \text{jika } n \ge 1 \\ \text{Kosong (Vacant)}, & \text{jika } n = 0 \end{cases}$$
- Hitung persentase keterisian dari 5 zona:
  $$\text{Persentase Keterisian} = \frac{\text{Jumlah Zona Terisi}}{5} \times 100\%$$
  *(Contoh: 2 zona terisi dari 5 zona $\rightarrow \frac{2}{5} \times 100\% = \mathbf{40\%}$.)*

---

### RUMUS 7 (Evaluasi YOLO — Persamaan 2.2, 2.3, & 2.5): Precision, Recall, & mAP
**Jembatan Hafalan Supaya Precision & Recall TIDAK PERNAH TERTUKAR:**
- **P**recision = fokus pada semua yang **di-Prediksi Positif** oleh model $\rightarrow$ pembaginya **`TP + FP`**.
- **R**ecall = fokus pada semua motor **Real (Asli)** yang ada di lapangan $\rightarrow$ pembaginya **`TP + FN`**.

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

**Contoh Hitung Cepat di Papan Tulis:**
- Misal di sebuah foto ada **10 motor asli**.
- Model YOLO menebak **9 motor asli dengan benar (`TP = 9`)**, **1 motor asli kelewatan tidak terdeteksi (`FN = 1`)**, dan model **salah menebak 1 gerobak sebagai motor (`FP = 1`)**.
  - $\text{Precision} = \frac{9}{9 + 1} = \frac{9}{10} = \mathbf{0,90} \text{ (90\%)}$
  - $\text{Recall} = \frac{9}{9 + 1} = \frac{9}{10} = \mathbf{0,90} \text{ (90\%)}$

**Bagaimana Menghitung `mAP@50` dan `mAP@50–95` (Persamaan 2.5)?**
$$mAP = \frac{1}{N} \sum_{i=1}^{N} AP_i$$
1. **$N$ adalah jumlah kelas objek.** Karena skripsi Anda hanya punya **1 kelas (`motor`)**, maka $N = 1$, sehingga nilai **`mAP` sama persis dengan nilai `AP` kelas motor** ($mAP = \frac{1}{1} \times AP_{\text{motor}}$)! *(Di grafik Gambar 4.4 luas area di bawah kurva PR adalah `0,9947` atau `99,47%`).*
2. **Apa bedanya `mAP@50` dengan `mAP@50–95` jika disuruh tulis di papan?**
   - **`mAP@50`** hanya dihitung **1 kali** pada syarat $\text{IoU} = 0,50$ (hasil skripsi: **`99,47%`**).
   - **`mAP@50–95`** dihitung sebanyak **10 kali** dengan menaikkan syarat IoU tiap `0,05` (`0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95`), lalu **dijumlahkan dan dibagi 10**:
     $$mAP@50\text{--}95 = \frac{AP_{0.50} + AP_{0.55} + AP_{0.60} + \dots + AP_{0.95}}{10}$$
     *(Pada IoU `0.90` dan `0.95` nilainya kecil karena kotak harus super presisi, sehingga rata-rata ke-10 nilainya pada skripsi Anda menjadi **`75,52%`**).*

---

### RUMUS 8 (Evaluasi Zona — Persamaan 4.3 & Tabel 4.10): Confusion Matrix 275 Zona
Hafalkan gambar tabel $2 \times 2$ ini beserta angka asli skripsi Anda (`55 citra × 5 zona = 275 zona`):

```text
                        TEBAKAN SISTEM (ESTIMASI)
                       Terisi (+)       Kosong (-)
                    ┌───────────────┬───────────────┐
  AKTUAL    Terisi  │   TP = 164    │    FN = 0     │ -> Total Aktual Terisi = 164
 (ASLI DI           ├───────────────┼───────────────┤
 LAPANGAN)  Kosong  │    FP = 6     │   TN = 105    │ -> Total Aktual Kosong = 111
                    └───────────────┴───────────────┘
```

**3 Hitungan Wajib di Papan Tulis:**
1. **Akurasi Zona (Berapa persen total tebakan yang benar, baik Terisi maupun Kosong?):**
   $$\text{Akurasi Zona} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}} \times 100\% = \frac{164 + 105}{164 + 105 + 6 + 0} \times 100\% = \frac{269}{275} \times 100\% = \mathbf{97,82\%}$$
2. **Precision Zona (Dari 170 zona yang ditebak Terisi oleh sistem, berapa persen yang benar-benar Terisi?):**
   $$\text{Precision Zona} = \frac{\text{TP}}{\text{TP} + \text{FP}} \times 100\% = \frac{164}{164 + 6} \times 100\% = \frac{164}{170} \times 100\% = \mathbf{96,47\%}$$
3. **Recall Zona (Dari 164 zona yang aslinya Terisi di lapangan, berapa persen yang berhasil terdeteksi Terisi?):**
   $$\text{Recall Zona} = \frac{\text{TP}}{\text{TP} + \text{FN}} \times 100\% = \frac{164}{164 + 0} \times 100\% = \frac{164}{164} \times 100\% = \mathbf{100,00\%}$$

---

## BAGIAN 3: 4 Soal Latihan Mandiri di Kertas (Coba Kerjakan Sebelum Lihat Kunci!)

Ambil selembar kertas kosong dan pulpen sekarang, coba kerjakan 4 soal pendek ini tanpa melihat ke atas:

1. **Soal 1 (Centroid):** Sebuah motor terdeteksi pada *bounding box* `(100, 200, 180, 351)`. Berapa titik *centroid* $(C_x, C_y)$-nya?
2. **Soal 2 (IoU):** Kotak asli motor adalah `(0, 0)` s.d. `(4, 4)` dan kotak prediksi YOLO adalah `(2, 0)` s.d. `(6, 4)`. Berapa Luas Irisan, Luas Gabungan, dan nilai `IoU`-nya?
3. **Soal 3 (Skala & Status Zona):** Dari 5 zona parkir, `Zona_01` punya 0 centroid, `Zona_02` punya 3 centroid, `Zona_03` punya 1 centroid, `Zona_04` punya 0 centroid, `Zona_05` punya 2 centroid. Berapa jumlah zona **Terisi**, zona **Kosong**, dan berapa **Persentase Keterisian**-nya?
4. **Soal 4 (Confusion Matrix):** Pada pengujian 10 zona (2 foto), diperoleh `TP = 5`, `TN = 4`, `FP = 1`, `FN = 0`. Hitung **Akurasi**, **Precision**, dan **Recall** tingkat zonanya!

<details>
<summary><b>Klik / Buka Kunci Jawaban di Sini Setelah Selesai Menghitung:</b></summary>

1. **Jawaban Soal 1:**  
   $C_x = \lfloor (100 + 180) / 2 \rfloor = \lfloor 280 / 2 \rfloor = \mathbf{140}$.  
   $C_y = \lfloor (200 + 351) / 2 \rfloor = \lfloor 551 / 2 \rfloor = \lfloor 275,5 \rfloor = \mathbf{275}$.  
   Jadi *centroid* = **`(140, 275)`**.
2. **Jawaban Soal 2:**  
   - Luas Asli $= 4 \times 4 = 16$; Luas Prediksi $= (6-2) \times 4 = 16$.  
   - Kotak Irisan dari `(max(0,2), max(0,0))` ke `(min(4,6), min(4,4))` = `(2, 0)` s.d. `(4, 4)` $\rightarrow$ Luas Irisan $= (4-2) \times (4-0) = 2 \times 4 = \mathbf{8}$.  
   - Luas Gabungan $= 16 + 16 - 8 = \mathbf{24}$.  
   - $\text{IoU} = \frac{8}{24} = \frac{1}{3} \approx \mathbf{0,33}$ (`33,3%`).
3. **Jawaban Soal 3:**  
   - Zona Terisi ($\ge 1$ centroid) = **3 zona** (`Zona_02`, `Zona_03`, `Zona_05`).  
   - Zona Kosong ($0$ centroid) = **2 zona** (`Zona_01`, `Zona_04`).  
   - Persentase Keterisian $= \frac{3}{5} \times 100\% = \mathbf{60\%}$ (masuk kategori kepadatan **Sedang** karena 2–3 zona terisi).
4. **Jawaban Soal 4:**  
   - Akurasi $= \frac{5 + 4}{10} \times 100\% = \mathbf{90\%}$.  
   - Precision $= \frac{5}{5 + 1} \times 100\% = \frac{5}{6} \times 100\% = \mathbf{83,33\%}$.  
   - Recall $= \frac{5}{5 + 0} \times 100\% = \mathbf{100\%}$.

</details>

---

## BAGIAN 4: Peta Panduan Belajar 7 Hari (Cara Mempelajari Ke-4 File Tanpa Pusing!)

Saat ini di folder proyek Anda terdapat **4 file panduan belajar** yang masing-masing punya tugas jelas:
1. `PANDUAN_RINGKAS_BAB_1_2_3.md` $\rightarrow$ Fokus konsep & pertanyaan **Bab I, II, III** *(bacaan paling ringan, ~15 menit)*.
2. `PANDUAN_RUMUS_PAPAN_TULIS_DAN_JADWAL_7_HARI.md` *(file ini)* $\rightarrow$ Fokus **hitungan manual papan tulis**.
3. `PANDUAN_BELAJAR_SEMINAR.md` $\rightarrow$ Fokus **arsitektur sistem, penjelasan setiap folder/file, perintah terminal terpisah, Bab IV–V, 20 Q&A lengkap, & urutan demo**.
4. `PANDUAN_LIVE_CODING_PYTHON.md` $\rightarrow$ Fokus **sintaks dasar Python, 6 latihan live coding dari nol, & modifikasi kode dadakan**.

Supaya tidak menumpuk di malam terakhir, ikuti **Jadwal 7 Hari (cukup 1,5 – 2 jam per hari)** berikut ini:

---

### Hari ke-1: Kuasai Cerita Besar Skripsi (Bab I, II, dan III)
- **File yang dibuka:** `PANDUAN_RINGKAS_BAB_1_2_3.md` + `PANDUAN_BELAJAR_SEMINAR.md` (khusus **Modul 1 & Modul 5**).
- **Apa yang dipelajari:**
  - Pahami alur 5 langkah sistem dari foto masuk sampai keluar warna Hijau/Merah.
  - Hafalkan alasan memilih Pelabuhan Semut, perbedaan dengan 6 jurnal Tabel 2.1, kenapa rasio dataset `80:10:10` (550 citra: 546 berlabel + 4 kosong), dan kenapa foto *train* bervariasi sedangkan foto *test* memakai 5 *framing* tetap.
- **Target Lulus Hari 1:** Bisa menceritakan isi skripsi Anda dari Bab I sampai Bab V dalam waktu **3 menit** dengan lancar tanpa melihat teks.

---

### Hari ke-2: Taklukkan Semua Rumus Papan Tulis (Tanpa Komputer!)
- **File yang dibuka:** `PANDUAN_RUMUS_PAPAN_TULIS_DAN_JADWAL_7_HARI.md` *(file ini, Bagian 1–3)*.
- **Apa yang dilakukan:**
  - Siapkan buku tulis/kertas kosong.
  - Salin dan kerjakan ulang dengan tangan: **Rumus IoU** (pakai gambar 2 kotak), **Rumus Centroid**, **Rumus Skala Poligon**, **Gambar Ray Casting Ganjil-Genap**, dan **Hitungan Confusion Matrix `269 / 275 = 97,82%`**.
  - Kerjakan 4 soal latihan di Bagian 3 sampai benar semua tanpa mengintip rumus.
- **Target Lulus Hari 2:** Begitu disebut kata *"IoU"*, *"Centroid"*, atau *"Confusion Matrix"*, tangan Anda langsung tahu gambar apa yang harus dibuat di papan tulis.

---

### Hari ke-3: Kenali Isi Folder Proyek & Perintah Terminal Terpisah
- **File yang dibuka:** `PANDUAN_BELAJAR_SEMINAR.md` (khusus **Modul 2, Modul 3, & Modul 4**).
- **Apa yang dilakukan di laptop:**
  - Buka satu per satu file `src/detector.py`, `src/roi_evaluator.py`, `src/visualizer.py`, `src/evaluate_zones.py`, `src/evaluate_yolo_test.py`, dan `app.py` sambil mencocokkan penjelasan di **Modul 3**.
  - Buka PowerShell dan coba jalankan sendiri **ke-6 perintah terminal terpisah di Modul 4** (evaluasi zona mandiri, evaluasi YOLO mandiri, tes ROI mandiri tanpa YOLO).
- **Target Lulus Hari 3:** Tidak gagap lagi saat diminta penguji membuka file mana pun atau menjalankan evaluasi lewat terminal.

---

### Hari ke-4: Penyegaran Sintaks Dasar Python & Live Coding Bagian Awal
- **File yang dibuka:** `PANDUAN_LIVE_CODING_PYTHON.md` (khusus **BAB 1, BAB 2, serta Soal Live Coding 1 & 2**).
- **Apa yang dilakukan di laptop:**
  - Buat file sementara `latihan.py`.
  - Ketik sendiri contoh `list`, `dict`, `if-elif-else`, `for`, `def`, lalu ketik **Soal Live Coding 1** (fungsi centroid) dan **Soal Live Coding 2** (hitung manual TP, TN, FP, FN) **tanpa copy-paste**.
- **Target Lulus Hari 4:** Jari sudah kembali luwes mengetik titik dua `:`, indentasi `Tab`, `for`, `if`, dan `f"{variabel}"` tanpa *error* sintaks.

---

### Hari ke-5: Latihan Live Coding Inti (YOLO + Shapely + Modifikasi Dadakan)
- **File yang dibuka:** `PANDUAN_LIVE_CODING_PYTHON.md` (khusus **Soal Live Coding 3, 4, 5, dan BAB 4 Modifikasi Dadakan**).
- **Apa yang dilakukan di laptop:**
  - Latih mengetik **Soal 3** (panggil `YOLO("models/best.pt")`), **Soal 4** (`Polygon` & `Point`), hingga **Soal 5** (program utuh 35 baris).
  - Coba praktikkan 2 modifikasi dari **BAB 4** (misal mengganti warna poligon kosong jadi biru di `src/visualizer.py`), lihat perubahannya di Streamlit, **lalu kembalikan lagi ke kode semula (`Ctrl + Z`)**.
  - **PENTING:** Hapus file `latihan.py` atau gambar tes sementara setelah selesai berlatih!
- **Target Lulus Hari 5:** Siap sedia jika penguji meminta *live coding* dari nol maupun meminta ubah warna/aturan di kode asli.

---

### Hari ke-6: Latihan Lisan 20 Pertanyaan Kritis Penguji (Simulasi Tanya-Jawab)
- **File yang dibuka:** `PANDUAN_BELAJAR_SEMINAR.md` (khusus **Modul 7 — 20 Pertanyaan Penguji**).
- **Apa yang dilakukan:**
  - Baca pertanyaannya saja, tutup bagian jawabannya, lalu **jawab dengan suara keras** (jangan cuma di dalam hati!).
  - Fokus ekstra pada pertanyaan favorit penguji:
    - Kenapa *confidence* `0,35`?
    - Kenapa 546 terlabel dari 550 citra?
    - Kenapa 5 zona dan kenapa 1 titik *centroid* sudah dihitung *Terisi*?
    - Kenapa `mAP@50` (`99,47%`) beda jauh dengan `mAP@50–95` (`75,52%`)?
    - Kenapa kondisi **Padat** akurasinya `100%` sedangkan 6 *False Positive* muncul di kondisi **Sepi & Sedang** pada `Zona_01` dan `Zona_05`?

---

### Hari ke-7 (H-1 Menjelang Seminar Hasil): Gladi Bersih Presentasi + Demo 5 Menit & Istirahat
- **File yang dibuka:** `PANDUAN_BELAJAR_SEMINAR.md` (**Modul 5 Tabel Contekan Angka Kunci** & **Modul 8 Urutan Demo 5 Menit**).
- **Checklist Persiapan Akhir H-1:**
  - [ ] Pastikan folder proyek bersih (tidak ada file `tes.py` / `latihan.py` sisa belajar).
  - [ ] Klik `jalankan_aplikasi.bat`, pastikan aplikasi terbuka mulus dalam keadaan kosong menunggu unggahan foto.
  - [ ] Latih alur **Presentasi Slide + Demo Aplikasi 5 Menit** menggunakan *stopwatch* HP (uji unggah `titik1_img07.jpg`, `titik1_img03.jpg` [kosong], `titik1_img02.jpg` [padat], dan buka Tab `Evaluasi Pengujian`).
  - [ ] Baca sekali lagi **Tabel Contekan Angka Kunci** (550 citra, 4.158 kotak, 247 motor uji, `mAP@50 = 99,47%`, 275 zona, `TP=164, TN=105, FP=6, FN=0`, Akurasi `97,82%`).
  - [ ] Tidur cukup lebih awal agar saat maju Seminar Hasil pikiran segar, tenang, dan fokus!
