# Kursus Kilat Python Dasar & Simulasi Live Coding Skripsi (Khusus Persiapan Seminar Hasil)

**Judul Skripsi:** Implementasi YOLO11n dan Poligon ROI untuk Estimasi Keterisian Zona Parkir Virtual Sepeda Motor Berbasis Citra Statis di Pelabuhan Semut Kota Ternate  
**Penulis:** Fatorahman A. Saadu (`07352211031`)

Dokumen ini dirancang khusus untuk **mengembalikan ingatan sintaks Python Anda dari nol** sampai Anda sanggup melakukan **Live Coding dengan tenang di depan dosen penguji**—baik ketika diminta membuat **logika dasar Python**, **menulis ulang program inti skripsi secara sederhana**, maupun **memodifikasi kode aplikasi di tempat**.

---

## Daftar Isi
1. [Rahasia Menghadapi Live Coding Penguji (Kenapa Kode Asli Terlihat Panjang?)](#rahasia-menghadapi-live-coding-penguji-kenapa-kode-asli-terlihat-panjang)
2. [BAB 1: Penyegaran Cepat Sintaks Dasar Python (Semua Pakai Contoh Parkir Motor!)](#bab-1-penyegaran-cepat-sintaks-dasar-python-semua-pakai-contoh-parkir-motor)
3. [BAB 2: 5 Blok Bangunan Program Inti Skripsi (Jembatan Hafalan Logika)](#bab-2-5-blok-bangunan-program-inti-skripsi-jembatan-hafalan-logika)
4. [BAB 3: 6 Soal Simulasi Live Coding dari Nol (Beserta Penjelasan per Baris)](#bab-3-6-soal-simulasi-live-coding-dari-nol-beserta-penjelasan-per-baris)
5. [BAB 4: 6 Skenario "Modifikasi Kode Dadakan" di File Proyek Asli](#bab-4-6-skenario-modifikasi-kode-dadakan-di-file-proyek-asli)
6. [BAB 5: Cara Latihan 4 Hari Sebelum Sidang & Tips Anti-Blank](#bab-5-cara-latihan-4-hari-sebelum-sidang--tips-anti-blank)

---

## Rahasia Menghadapi Live Coding Penguji (Kenapa Kode Asli Terlihat Panjang?)

Saat membuka folder `src/`, Anda mungkin merasa kodenya terlihat rumit karena ada tulisan seperti `Union[str, Path]`, `List[Dict[str, Any]]`, `Optional[Tuple[int, int]]`.

**Kabar gembiranya:** Tulisan itu disebut *Type Hints* (label keterangan tipe data). Di bahasa Python, **semua itu TIDAK WAJIB ditulis!** Saat Live Coding di depan dosen, **buang semuanya** dan tulis versi Python murni yang super pendek.

Lihat perbandingan fungsi `calculate_centroid` di bawah ini—**keduanya 100% menghasilkan angka yang sama**:

```python
# VERSI FILE PROYEK (Terlihat panjang karena dekorasi & type hints):
@staticmethod
def calculate_centroid(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    return (cx, cy)

# VERSI LIVE CODING (Cukup 4 baris ini yang perlu Anda ketik di depan penguji!):
def hitung_centroid(bbox):
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)
```

### 3 Aturan Emas Sintaks Python (Jangan Sampai Lupa!)
1. **Tidak ada titik koma `;` di ujung baris** dan **tidak ada kurung kurawal `{}`** untuk blok `if`, `for`, atau `def`.
2. **Wajib tanda titik dua `:`** di akhir baris `if ...:`, `else:`, `for ...:`, `def ...:`, dan `with ...:`.
3. **Wajib menjorok ke dalam (`Tab` / 4 spasi)** pada baris di bawah titik dua `:`. Semua baris yang sejajar menjorok ke dalam dianggap satu kelompok perintah.

---

## BAB 1: Penyegaran Cepat Sintaks Dasar Python (Semua Pakai Contoh Parkir Motor!)

Kita hanya mempelajari sintaks Python yang **benar-benar dipakai di skripsi Anda** supaya otak tidak penuh hal yang tidak perlu.

---

### 1.1 Variabel, Hitungan Matematika, & Cetak `f-string`
Di Python, membuat variabel langsung tulis nama dan `=` (tanpa tulis `int` atau `string` di depannya).

```python
jumlah_motor = 3          # Bilangan bulat (int)
ambang_conf = 0.35        # Bilangan desimal (float) — pakai TITIK, bukan koma!
status = "Terisi"         # Teks (string) — apit tanda kutip "..."
terisi_kah = True         # Logika benar/salah (bool) — huruf depan WAJIB kapital: True / False

# Operasi matematika yang dipakai di skripsi:
persen = (2 / 5) * 100    # Pembagian biasa '/' selalu menghasilkan desimal -> 40.0
tengah_x = (1412 + 1742) // 2  # Pembagian bulat '//' langsung membuang koma -> 1577
tengah_y = int((973 + 1486) / 2) # Sama saja! Membungkus dengan int() juga membuang koma -> 1229

# Cara mencetak paling gampang: pakai huruf 'f' di depan tanda kutip (f-string)
# Masukkan variabel apa pun di dalam kurung kurawal { }
print(f"Status: {status}, Motor: {jumlah_motor}, Keterisian: {persen:.0f}%")
# Hasil: Status: Terisi, Motor: 3, Keterisian: 40%
# Catatan: :.0f artinya 0 angka di belakang koma; :.2f artinya 2 angka di belakang koma (40.00%)
```

---

### 1.2 `List` `[...]` (Daftar Berurutan) & Teknik *Unpacking*
`List` memakai **kurung siku `[ ]`**. Urutan nomor (*indeks*) di Python **selalu mulai dari `0`**, bukan `1`!

```python
# Contoh kotak bounding box [x1, y1, x2, y2]
bbox = [1412, 973, 1742, 1486]

# Cara 1 ambil isinya satu-satu pakai indeks:
x1 = bbox[0]   # 1412 (elemen pertama)
y1 = bbox[1]   # 973  (elemen kedua)

# Cara 2 (JAUH LEBIH GAMPANG — disebut Unpacking, dipakai di detector.py!):
x1, y1, x2, y2 = bbox   # Langsung memecah 4 angka ke 4 variabel sekaligus!

# Membuat list kosong lalu menambah isinya dengan .append()
daftar_centroid = []
daftar_centroid.append((1577, 1229))
daftar_centroid.append((1330, 1252))

# Menghitung banyaknya isi list pakai len()
banyak_motor = len(daftar_centroid)   # Hasilnya: 2
print(banyak_motor)
```

---

### 1.3 `Tuple` `(...)` (Pasangan Koordinat Tetap)
`Tuple` memakai **kurung biasa `( )`**. Mirip `list`, tapi isinya tetap (cocok untuk sepasang titik koordinat `(x, y)` atau ukuran `(lebar, tinggi)`).

```python
centroid = (1577, 1229)
cx, cy = centroid   # cx = 1577, cy = 1229
```

---

### 1.4 `Dictionary` `{...}` (Data Berpasangan `Kunci: Nilai`)
`Dictionary` memakai **kurung kurawal `{ }`**. Sangat penting karena **hasil deteksi motor**, **hasil evaluasi zona**, dan **file `roi_presets.json`** semuanya berbentuk `Dictionary`!

```python
# Membuat dictionary 1 motor
motor1 = {
    "id": 1,
    "confidence": 0.86,
    "centroid": (1577, 1229),
    "zona": "Zona_04"
}

# Cara mengambil nilainya: sebutkan nama kuncinya di dalam [ ]
skor = motor1["confidence"]     # 0.86
titik = motor1["centroid"]      # (1577, 1229)

# Mengubah atau menambah kunci baru:
motor1["status"] = "Valid"
```

---

### 1.5 Percabangan `if`, `elif`, `else` (Pengambil Keputusan)
Ingat: untuk membandingkan *"apakah sama dengan"*, pakai **dua sama dengan `==`** (kalau satu `=` itu mengisi variabel).

```python
# CONTOH 1: Aturan Biner Status Zona Skripsi Anda (Subbab 3.2.5)
motor_count = 2

if motor_count >= 1:
    status = "Terisi"
else:
    status = "Kosong"

# Versi 1 baris (kalau mau terlihat keren & cepat saat live coding):
status = "Terisi" if motor_count >= 1 else "Kosong"


# CONTOH 2: Aturan 3 Kategori Kepadatan Skripsi Anda (Subbab 4.5.2)
zona_terisi = 3

if zona_terisi <= 1:
    kepadatan = "Sepi"
elif zona_terisi <= 3:      # 'elif' adalah singkatan dari 'else if'
    kepadatan = "Sedang"
else:
    kepadatan = "Padat"
```

---

### 1.6 Perulangan `for` (Mengecek Banyak Motor & Banyak Zona)
Di Python, `for` langsung membaca isi daftarnya satu per satu (tidak perlu `for(int i=0; i<n; i++)` seperti C++).

```python
# 1. Loop biasa pada List:
skor_motor = [0.86, 0.84, 0.21, 0.75]
lolos = 0

for s in skor_motor:
    if s >= 0.35:
        lolos += 1          # artinya: lolos = lolos + 1

print(f"Motor lolos confidence: {lolos}")   # Hasil: 3


# 2. Loop pada Dictionary pakai .items() (ambil Kunci sekaligus Nilainya!):
status_zona = {
    "Zona_01": "Kosong",
    "Zona_02": "Kosong",
    "Zona_03": "Terisi",
}

for nama, st in status_zona.items():
    print(f"{nama} -> {st}")


# 3. Loop dengan nomor urut otomatis pakai enumerate(..., start=1):
for nomor, s in enumerate(skor_motor, start=1):
    print(f"Motor ke-{nomor}: skor {s}")
```

---

### 1.7 Membuat Fungsi Sendiri (`def` dan `return`)
Hafalkan pola 3 langkah ini:
1. `def nama_fungsi(input_data):`
2. Tulis rumus/logikanya di dalam (menjorok 1 `Tab`)
3. `return hasil_akhir`

```python
def evaluasi_satu_zona(jumlah_motor):
    if jumlah_motor >= 1:
        return "Terisi"
    else:
        return "Kosong"

# Cara memanggil fungsinya:
hasil = evaluasi_satu_zona(2)
print(hasil)   # Output: Terisi
```

---

### 1.8 Membaca File JSON (`roi_presets.json`) dalam 3 Baris
Jika disuruh membaca koordinat poligon dari `config/roi_presets.json`:

```python
import json

with open("config/roi_presets.json", "r") as f:
    presets = json.load(f)

# Sekarang 'presets' sudah jadi Dictionary Python!
zona_titik1 = presets["Framing_Titik_1"]["zones"]
print(zona_titik1["Zona_01"])   # Menampilkan 4 titik sudut Zona_01
```

---

## BAB 2: 5 Blok Bangunan Program Inti Skripsi (Jembatan Hafalan Logika)

Seluruh program skripsi Anda sebenarnya **hanya gabungan dari 5 blok pendek ini**. Hafalkan "Jembatan Logika"-nya, bukan menghafal mati huruf demi huruf!

---

### Blok 1: Hitung Titik Pusat (*Centroid*)
- **Jembatan Logika:** *"Rata-rata X (`x1 + x2` bagi 2), Rata-rata Y (`y1 + y2` bagi 2), bulatkan pakai `int()`."*
```python
cx = int((x1 + x2) / 2)
cy = int((y1 + y2) / 2)
```

---

### Blok 2: Jalankan Deteksi YOLO11n pada Gambar
- **Jembatan Logika:** *"Muat `YOLO('models/best.pt')` $\rightarrow$ `model.predict(img, conf=0.35)` $\rightarrow$ buka kotak di `hasil[0].boxes`."*
```python
from ultralytics import YOLO

model = YOLO("models/best.pt")
hasil = model.predict(img, conf=0.35, imgsz=640, verbose=False)

for box in hasil[0].boxes:
    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]  # Ambil 4 koordinat kotak
    conf = float(box.conf[0])                       # Ambil skor keyakinan
```
*(Catatan penting kenapa ada `[0]`: karena `model.predict` bisa menerima banyak gambar sekaligus dalam bentuk list. Karena kita cuma memasukkan 1 gambar, hasil gambar pertama kita ambil di `hasil[0]`!)*

---

### Blok 3: Menyesuaikan Skala Koordinat Poligon (`1920x1080` ke Ukuran Foto Asli)
- **Jembatan Logika:** *"Koordinat baru = koordinat lama dikali `(ukuran_foto / ukuran_acuan)`, lalu bulatkan pakai `round()`."*
```python
h, w = img.shape[:2]          # HATI-HATI! Di OpenCV urutannya (Tinggi, Lebar) alias (h, w)!
ref_w, ref_h = 1920, 1080     # Di JSON urutannya [Lebar, Tinggi] alias [1920, 1080]

zona_skala = []
for x, y in titik_zona_json:
    x_baru = round(x * w / ref_w)
    y_baru = round(y * h / ref_h)
    zona_skala.append((x_baru, y_baru))
```
> **Jebakan Nomor #1 di OpenCV yang Sering Ditanyakan Penguji:**  
> Saat memanggil `img.shape` di OpenCV/NumPy, urutan yang keluar adalah **`(tinggi, lebar, warna)`** alias **`(h, w, c)`**, BUKAN `(w, h)`! Makanya kita menulis **`h, w = img.shape[:2]`** (`h` duluan baru `w`). Ingat singkatan: **"Ha-We"** (`h, w`).

---

### Blok 4: Cek *Point-in-Polygon* Menggunakan `Shapely`
- **Jembatan Logika:** *"Ubah daftar sudut jadi `Polygon`, ubah centroid jadi `Point`, lalu tanya `poligon.covers(titik)`."*
```python
from shapely.geometry import Point, Polygon

poligon = Polygon(zona_skala)
titik = Point(cx, cy)

if poligon.covers(titik):
    print("Motor ini ada DI DALAM zona!")
```

---

### Blok 5: Menggambar Kotak, Titik, & Poligon dengan `OpenCV`
- **Jembatan Logika:** *"Ingat warna di OpenCV itu **BGR** (Biru, Hijau, Merah): Hijau = `(0, 200, 0)`, Merah = `(0, 0, 255)`, Kuning = `(0, 255, 255)`."*
```python
import cv2
import numpy as np

# 1. Gambar kotak motor: cv2.rectangle(gambar, kiri_atas, kanan_bawah, warna, tebal)
cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

# 2. Gambar titik centroid: cv2.circle(gambar, pusat, jari_jari, warna, -1 artinya isi penuh)
cv2.circle(img, (cx, cy), 8, (0, 255, 255), -1)

# 3. Gambar garis poligon: ubah list titik ke numpy int32 dulu, lalu cv2.polylines
pts = np.array(zona_skala, dtype=np.int32)
cv2.polylines(img, [pts], isClosed=True, color=(0, 200, 0), thickness=4)
```

---

## BAB 3: 6 Soal Simulasi Live Coding dari Nol (Beserta Penjelasan per Baris)

Saat penguji berkata: *"Coba buat file baru `tes.py` lalu ketikkan kodenya!"*, gunakan salah satu pola di bawah ini sesuai permintaan beliau.  
Cara menjalankannya di terminal selalu sama:
```powershell
.\.venv\Scripts\python.exe tes.py
```
*(Jangan lupa hapus kembali file `tes.py` setelah selesai latihan agar folder proyek tetap bersih!)*

---

### Soal Live Coding 1 (Level Dasar): Hitung Centroid & Saring Ambang Confidence
> **Perintah Penguji:** *"Coba tanpa pakai library AI dulu, misal ada 3 hasil deteksi kotak motor beserta skor confidence-nya. Tolong saring yang confidence-nya `>= 0.35`, lalu hitung dan cetak titik centroid masing-masing!"*

```python
# Data simulasi: [x1, y1, x2, y2, confidence]
data_deteksi = [
    [1412, 973, 1742, 1486, 0.86],
    [1191, 974, 1470, 1530, 0.84],
    [500,  600, 620,  810,  0.22],  # Skor rendah (< 0.35), harus terbuang!
]

def hitung_centroid(x1, y1, x2, y2):
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    return cx, cy

nomor = 1
for item in data_deteksi:
    x1, y1, x2, y2, conf = item
    if conf >= 0.35:
        cx, cy = hitung_centroid(x1, y1, x2, y2)
        print(f"Motor {nomor} | Conf: {conf} | Centroid: ({cx}, {cy})")
        nomor += 1
```
**Output:**
```text
Motor 1 | Conf: 0.86 | Centroid: (1577, 1229)
Motor 2 | Conf: 0.84 | Centroid: (1330, 1252)
```

---

### Soal Live Coding 2 (Level Dasar): Hitung Confusion Matrix (`TP, TN, FP, FN`) & Akurasi Zona
> **Perintah Penguji:** *"Di naskah Anda ada rumus Confusion Matrix tingkat zona. Coba tulis kode Python dari nol untuk menghitung TP, TN, FP, FN, Akurasi, Precision, dan Recall dari daftar status aktual dan status estimasi!"*

**Jembatan Logika:**
- Huruf ke-2 (`P` / `N`) lihat **tebakan sistem (`estimasi`)**: tebak `Terisi` = **Positive (`P`)**, tebak `Kosong` = **Negative (`N`)**.
- Huruf ke-1 (`T` / `F`) lihat **apakah tebakannya benar (`aktual == estimasi`)**: benar = **True (`T`)**, salah = **False (`F`)**.

```python
aktual   = ["Kosong", "Kosong", "Terisi", "Terisi", "Kosong"]
estimasi = ["Kosong", "Terisi", "Terisi", "Terisi", "Kosong"]

tp = 0
tn = 0
fp = 0
fn = 0

# zip() memasangkan isi list 'aktual' dan 'estimasi' secara sejajar
for a, e in zip(aktual, estimasi):
    if a == "Terisi" and e == "Terisi":
        tp += 1
    elif a == "Kosong" and e == "Kosong":
        tn += 1
    elif a == "Kosong" and e == "Terisi":
        fp += 1
    elif a == "Terisi" and e == "Kosong":
        fn += 1

total = tp + tn + fp + fn
akurasi   = (tp + tn) / total * 100
precision = tp / (tp + fp) * 100
recall    = tp / (tp + fn) * 100

print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")
print(f"Akurasi   : {akurasi:.2f}%")
print(f"Precision : {precision:.2f}%")
print(f"Recall    : {recall:.2f}%")
```
**Output:**
```text
TP=2, TN=2, FP=1, FN=0
Akurasi   : 80.00%
Precision : 66.67%
Recall    : 100.00%
```

---

### Soal Live Coding 3 (Inti YOLO11n): Deteksi 1 Gambar & Cetak Centroid
> **Perintah Penguji:** *"Coba buat skrip pendek 15 baris untuk memanggil `models/best.pt`, deteksi gambar `titik1_img07.jpg`, lalu tampilkan jumlah motor, kotak bounding box, confidence, dan titik centroid-nya!"*

```python
import cv2
from ultralytics import YOLO

# 1. Muat model & baca citra
model = YOLO("models/best.pt")
img = cv2.imread("data/test_images/Framing_Titik_1/titik1_img07.jpg")

# 2. Jalankan deteksi dengan ambang confidence 0.35
hasil = model.predict(img, conf=0.35, imgsz=640, verbose=False)
boxes = hasil[0].boxes

print(f"Jumlah motor terdeteksi: {len(boxes)}")

# 3. Ambil koordinat tiap kotak & hitung centroid
for i, box in enumerate(boxes, start=1):
    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
    conf = float(box.conf[0])
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    print(f"Objek {i}: BBox={[x1, y1, x2, y2]}, Conf={conf:.2f}, Centroid=({cx}, {cy})")
```

---

### Soal Live Coding 4 (Inti Shapely ROI): Cek Point-in-Polygon Secara Mandiri
> **Perintah Penguji:** *"Coba tunjukkan cara kerja library Shapely secara sederhana! Buat 2 poligon zona dan beberapa titik centroid motor, lalu tentukan zona mana yang Terisi dan Kosong!"*

```python
from shapely.geometry import Point, Polygon

# Misal 2 zona poligon sederhana (4 titik sudut: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah)
zona_parkir = {
    "Zona_01": [(10, 500), (400, 500), (400, 900), (10, 900)],
    "Zona_02": [(420, 500), (800, 500), (800, 900), (420, 900)],
}

# Misal ada 2 titik centroid sepeda motor
daftar_centroid = [(550, 700), (680, 720)]

zona_terisi = 0

for nama_zona, koordinat in zona_parkir.items():
    poligon = Polygon(koordinat)
    jumlah_motor = 0

    for cx, cy in daftar_centroid:
        if poligon.covers(Point(cx, cy)):
            jumlah_motor += 1

    status = "Terisi" if jumlah_motor >= 1 else "Kosong"
    if status == "Terisi":
        zona_terisi += 1

    print(f"{nama_zona}: {status} ({jumlah_motor} motor)")

persen = (zona_terisi / len(zona_parkir)) * 100
print(f"Persentase Keterisian: {persen:.0f}%")
```
**Output:**
```text
Zona_01: Kosong (0 motor)
Zona_02: Terisi (2 motor)
Persentase Keterisian: 50%
```

---

### Soal Live Coding 5 (PALING PENTING!): Seluruh Program Inti Skripsi dalam ~35 Baris
> **Perintah Penguji:** *"Coba rangkai seluruh alur inti skripsi kamu—mulai dari baca gambar, deteksi YOLO11n, hitung centroid, baca `roi_presets.json`, skalakan poligon, cek Shapely, sampai gambar hasilnya ke file `.jpg`—dalam satu skrip sederhana!"*

Jika Anda menguasai 35 baris ini, **Anda sudah menguasai 100% jantung teknis skripsi Anda!**

```python
import json
import cv2
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Point, Polygon

# 1. Baca gambar & ambil ukuran (tinggi, lebar)
img = cv2.imread("data/test_images/Framing_Titik_1/titik1_img07.jpg")
h, w = img.shape[:2]

# 2. Deteksi motor dengan YOLO11n & kumpulkan titik centroid
model = YOLO("models/best.pt")
hasil = model.predict(img, conf=0.35, imgsz=640, verbose=False)

centroids = []
for box in hasil[0].boxes:
    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    centroids.append((cx, cy))

    # Gambar kotak motor (hijau) & titik centroid (kuning)
    cv2.rectangle(img, (x1, y1), (x2, y2), (50, 235, 50), 3)
    cv2.circle(img, (cx, cy), 9, (0, 255, 255), -1)

# 3. Baca preset poligon ROI & ambil Framing_Titik_1
with open("config/roi_presets.json", "r") as f:
    presets = json.load(f)

konfig = presets["Framing_Titik_1"]
ref_w, ref_h = konfig["image_resolution"]  # [1920, 1080]

# 4. Skalakan tiap zona, uji Point-in-Polygon, & gambar poligonnya
terisi_count = 0
for nama_zona, titik_asli in konfig["zones"].items():
    titik_skala = [(round(x * w / ref_w), round(y * h / ref_h)) for x, y in titik_asli]
    poligon = Polygon(titik_skala)

    jml_motor = sum(1 for cx, cy in centroids if poligon.covers(Point(cx, cy)))
    terisi = jml_motor >= 1
    status = "Terisi" if terisi else "Kosong"
    if terisi:
        terisi_count += 1

    # Warna BGR: Hijau jika Terisi, Merah jika Kosong
    warna = (0, 200, 0) if terisi else (0, 80, 255)
    pts = np.array(titik_skala, dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=warna, thickness=4)
    cv2.putText(img, f"{nama_zona}: {status} ({jml_motor})", titik_skala[0],
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, warna, 2)
    print(f"{nama_zona} -> {status} ({jml_motor} motor)")

# 5. Hitung persentase & simpan gambar hasil
persen = (terisi_count / 5) * 100
print(f"Total Keterisian: {persen:.0f}% ({terisi_count}/5 zona)")
cv2.imwrite("hasil_live_coding.jpg", img)
```

---

### Soal Live Coding 6: Membuat Web Streamlit Mini dalam 18 Baris
> **Perintah Penguji:** *"Di `app.py` kodenya 700 baris karena banyak CSS. Kalau tanpa CSS hiasan, bagaimana cara membuat upload foto di Streamlit lalu menampilkan hasil program kamu?"*

```python
import cv2
import numpy as np
import streamlit as st
from src.detector import MotorcycleDetector
from src.roi_evaluator import load_roi_presets, evaluate_parking_zones
from src.visualizer import draw_parking_visualization

st.title("Demo Sederhana Zona Parkir")
presets = load_roi_presets()
pilih_titik = st.selectbox("Pilih Framing", list(presets.keys()))
conf = st.slider("Confidence", 0.10, 0.90, 0.35, 0.05)
file_foto = st.file_uploader("Upload Foto Parkir", type=["jpg", "jpeg", "png"])

if file_foto is not None:
    bytes_data = np.asarray(bytearray(file_foto.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(bytes_data, cv2.IMREAD_COLOR)
    h, w = img_bgr.shape[:2]

    dets = MotorcycleDetector().detect(img_bgr, conf_threshold=conf)
    hasil = evaluate_parking_zones(dets, presets[pilih_titik], (w, h))
    vis_bgr = draw_parking_visualization(img_bgr, dets, hasil)

    st.metric("Keterisian Zona", f"{hasil['occupancy_rate_pct']:.0f}%")
    st.image(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
```

---

## BAB 4: 6 Skenario "Modifikasi Kode Dadakan" di File Proyek Asli

Selain menyuruh buat file baru, dosen penguji **sering meminta Anda mengubah sedikit perilaku aplikasi langsung di kode asli**, lalu me-*refresh* browser Streamlit untuk membuktikan Anda paham letak kodenya!

Berikut daftar contekan lokasi barisnya:

---

### Modifikasi 1: Mengubah Warna Poligon Zona (Misal Kosong Jadi Biru atau Kuning)
- **Buka file:** `src/visualizer.py` pada **baris 12–13**:
  ```python
  COLOR_OCCUPIED_BGR: Tuple[int, int, int] = (0, 200, 0)   # Hijau
  COLOR_VACANT_BGR: Tuple[int, int, int] = (0, 80, 255)    # Merah/Oranye
  ```
- **Cara ubah (Ingat urutan `(Blue, Green, Red)`!):**
  - Kalau diminta jadi **Biru**: ubah menjadi `(255, 0, 0)`
  - Kalau diminta jadi **Kuning**: ubah menjadi `(0, 255, 255)`
  - Kalau diminta jadi **Ungu**: ubah menjadi `(255, 0, 180)`
- Simpan file (`Ctrl + S`), lalu *refresh* halaman Streamlit!

---

### Modifikasi 2: Mengubah Titik Uji dari Tengah Kotak (*Centroid*) ke Bagian Bawah Roda (*Bottom-Center*)
Kadang penguji bertanya: *"Bagaimana kalau titik yang diuji bukan tengah bodi motor, tapi bagian bawah ban motor (`y2`)? Coba ubah di kodenya!"*
- **Buka file:** `src/detector.py` pada fungsi `calculate_centroid` (**baris 32–35**):
  ```python
  # Kode asli (tengah kotak):
  cx = int((x1 + x2) / 2)
  cy = int((y1 + y2) / 2)

  # Ubah baris cy menjadi y2 (titik tengah-bawah kotak):
  cx = int((x1 + x2) / 2)
  cy = int(y2)
  ```
- *(Jangan lupa kembalikan ke `int((y1 + y2) / 2)` setelah selesai mendemokan ke penguji!)*

---

### Modifikasi 3: Mengubah Aturan Status Zona (Misal Baru Dianggap "Penuh" Jika `>= 2` Motor)
Kadang penguji menguji logika `if-else` Anda: *"Coba ubah supaya kalau 0 motor = `Kosong`, 1 motor = `Terisi Sebagian`, dan `>= 2` motor = `Penuh`!"*
- **Buka file:** `src/roi_evaluator.py` pada **baris 91–94**:
  ```python
  # Kode asli:
  motor_count = len(centroids_inside)
  is_occupied = motor_count >= 1
  status_short = "Terisi" if is_occupied else "Kosong"

  # Ubah menjadi if-elif-else sederhana:
  motor_count = len(centroids_inside)
  is_occupied = motor_count >= 1
  if motor_count == 0:
      status_short = "Kosong"
  elif motor_count == 1:
      status_short = "Terisi Sebagian"
  else:
      status_short = "Penuh"
  ```

---

### Modifikasi 4: Menampilkan Jumlah Motor yang Berada di LUAR Zona Parkir ROI
Jika penguji bertanya: *"Bisa tidak sistem menghitung berapa motor yang terdeteksi di jalan raya / di luar kelima poligon zona?"*
- Di `src/roi_evaluator.py` (**baris 113–114**), datanya **sudah tersedia**!
  - `total_motors_detected` = seluruh motor di foto.
  - `total_motors_in_zones` = motor yang masuk di dalam `Zona_01` s.d. `Zona_05`.
  - Maka motor di luar zona tinggal dikurangi:
    ```python
    motor_luar_zona = eval_result["total_motors_detected"] - eval_result["total_motors_in_zones"]
    ```

---

### Modifikasi 5: Mengubah Nilai Default Ambang Confidence Saat Aplikasi Pertama Dibuka
- **Buka file:** `app.py` pada **baris 25**:
  ```python
  CONF_THRESHOLD_DEFAULT = 0.35   # Ubah misal ke 0.50 jika diminta penguji
  ```

---

### Modifikasi 6: Menambahkan Rumus *F1-Score* Jika Tiba-Tiba Diminta Penguji
Di naskah Anda metrik resmi adalah *Accuracy, Precision, Recall*. Namun jika ada penguji yang bertanya: *"Coba hitung juga F1-Score tingkat zonanya sekarang!"*, Anda tinggal ketik 1 baris rumus rata-rata harmonik ini di `src/evaluate_zones.py` (**setelah baris 94**):
```python
f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
```
*(Untuk angka skripsi Anda `Precision = 96,47%` dan `Recall = 100,00%`, nilai F1-Score-nya adalah `98,20%`.)*

---

## BAB 5: Cara Latihan 4 Hari Sebelum Sidang & Tips Anti-Blank

Supaya jari tangan Anda terbiasa mengetik sintaks Python tanpa melihat contekan (*muscle memory*), lakukan jadwal ringan **30 menit sehari** ini:

1. **Hari ke-1 (Pemanasan Dasar):**  
   Buat file sementara `latihan.py`. Ketik ulang **Soal Live Coding 1** (fungsi *centroid*) dan **Soal Live Coding 2** (*Confusion Matrix* `TP, TN, FP, FN`) tanpa *copy-paste*. Jalankan di terminal sampai keluar hasilnya.
2. **Hari ke-2 (Latihan YOLO & Shapely Terpisah):**  
   Tutup panduan ini, lalu coba ketik **Soal Live Coding 3** (panggil `YOLO("models/best.pt")`) dan **Soal Live Coding 4** (`Polygon` & `Point` dari `shapely.geometry`). Kalau lupa nama fungsinya, intip sebentar, lalu hapus dan ketik ulang dari awal.
3. **Hari ke-3 (Tantangan Utama 35 Baris):**  
   Latih mengetik **Soal Live Coding 5** (gabungan utuh YOLO + JSON + Skala + Shapely + OpenCV). Targetkan Anda paham urutan 5 langkahnya di kepala: *(1) Baca gambar $\rightarrow$ (2) Prediksi YOLO & Centroid $\rightarrow$ (3) Baca JSON $\rightarrow$ (4) Skala & Cek `poligon.covers(Point)` $\rightarrow$ (5) Gambar & Simpan*.
4. **Hari ke-4 (Simulasi Tanya-Jawab & Demo):**  
   Hapus file `latihan.py` agar proyek bersih. Jalankan `jalankan_aplikasi.bat`, latih alur demo 5 menit dari `PANDUAN_BELAJAR_SEMINAR.md`, dan latih menjawab suara keras minimal 10 pertanyaan dari Modul 7.

### 3 Tips Penyelamat Jika Tiba-Tiba Lupa Sintaks di Depan Penguji
1. **Jangan diam membeku—bicarakan logika Anda sambil mengetik!**  
   Dosen penguji sebenarnya mengecek **apakah Anda paham alur algoritmanya**, bukan menghukum salah ketik huruf besar/kecil. Ucapkan: *"Pertama saya muat dulu bobot `best.pt`, lalu saya ambil koordinat `x1, y1, x2, y2` untuk dihitung titik tengahnya..."*—ketika dosen melihat alur berpikir Anda runtut, beliau biasanya langsung puas bahkan sebelum kodenya selesai diketik!
2. **Manfaatkan fitur Auto-Complete VS Code (`Ctrl + Space`):**  
   Jika lupa apakah tulisannya `polygon.cover` atau `polygon.covers`, ketik `poligon.` lalu tekan `Ctrl + Space`—VS Code akan memunculkan daftar nama fungsinya!
3. **Cetak isi variabel dengan `print()` setiap selesai 3–4 baris:**  
   Jangan mengetik 30 baris sekaligus baru dijalankan. Ketik 5 baris (misal baca gambar & prediksi YOLO), jalankan `print(len(hasil[0].boxes))`, pastikan jalan dulu, baru lanjut ke baris berikutnya. Cara ini mencegah munculnya banyak pesan *error* sekaligus.
