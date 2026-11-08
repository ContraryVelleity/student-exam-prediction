# Dokumentasi Dataset Klasifikasi Machine Learning: Binary, Multiclass, dan Multilabel

Dokumen ini menyajikan analisis komprehensif terhadap 9 dataset publik murni dari Kaggle (non-kompetisi) yang terbagi rata ke dalam tiga paradigma utama klasifikasi: **Binary Classification**, **Multiclass Classification**, dan **Multilabel Classification**.

Seluruh dataset di dalam dokumen ini termasuk ke dalam ranah **Klasifikasi (*Classification*)** dan **bukan Regresi**, karena variabel target yang hendak diprediksi berbentuk kelas, label, atau kategori diskrit kualitatif, bukan nilai numerik kontinu tak terbatas.

---

## A. Binary Classification (2 Kelas Diskrit)

Pada klasifikasi biner, ruang target hanya memiliki tepat dua status kelas yang saling meniadakan (*mutually exclusive*), dinotasikan sebagai $y \in \{0, 1\}$ atau $y \in \{c_1, c_2\}$.

### 1. Telco Customer Churn
* **Judul Dataset:** Telco Customer Churn
* **URL:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Binary Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Tujuannya adalah mengelompokkan profil pelanggan ke dalam status loyalitas kualitatif, bukan mengestimasi besaran uang atau rentang waktu numerik kontinu.
  * **Bukti Binary Classification:** Kolom target bernama `Churn` hanya memiliki dua nilai unik diskrit: `"Yes"` (pelanggan berhenti berlangganan) dan `"No"` (pelanggan tetap aktif menggunakan layanan). Setiap baris data hanya dapat memilih salah satu status tersebut.

### 2. Credit Card Fraud Detection
* **Judul Dataset:** Credit Card Fraud Detection
* **URL:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Binary Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Model bertugas mendeteksi keabsahan sebuah transaksi perbankan, bukan memprediksi nominal saldo atau skor risiko kontinu.
  * **Bukti Binary Classification:** Kolom target bernama `Class` hanya bernilai biner:
    * `0`: Transaksi wajar/normal (*genuine*).
    * `1`: Transaksi terindikasi penipuan (*fraud*).
    Total kelas berjumlah dua ($K = 2$), memenuhi kriteria baku klasifikasi biner.

### 3. Breast Cancer Wisconsin (Diagnostic) Data Set
* **Judul Dataset:** Breast Cancer Wisconsin (Diagnostic) Data Set
* **URL:** https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Binary Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Luaran yang dicari adalah status diagnosis medis patologi sel tumor, bukan estimasi ukuran fisik sel secara kontinu.
  * **Bukti Binary Classification:** Kolom target bernama `diagnosis` hanya terdiri dari dua kategori medis:
    * `'M'`: *Malignant* (kanker ganas).
    * `'B'`: *Benign* (tumor jinak).
    Ruang keputusan target bersifat biner mutlak tanpa kategori ketiga.

---

## B. Multiclass Classification (> 2 Kelas, Tepat 1 Label per Sampel)

Pada klasifikasi multikelas (*multiclass*), jumlah kemungkinan kelas lebih dari dua ($K > 2$), namun setiap sampel data **hanya dapat memiliki tepat satu label kelas aktif** secara bersamaan (*single-label categorical assignment*).

### 1. Sign Language MNIST
* **Judul Dataset:** Sign Language MNIST
* **URL:** https://www.kaggle.com/datasets/datamunge/sign-language-mnist
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Multiclass Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Citra gestur tangan dipetakan ke dalam simbol huruf alfabet diskrit, bukan regresi koordinat sendi spasial 3D.
  * **Bukti Multiclass Classification:** Kolom target `label` memiliki **24 kategori kelas** (angka $0$ hingga $24$ yang memetakan alfabet A–Y, kecuali huruf J dan Z karena membutuhkan gestur gerak dinamis). Setiap citra tangan hanya mewakili tepat satu huruf secara eksklusif.

### 2. Fashion MNIST
* **Judul Dataset:** Fashion MNIST
* **URL:** https://www.kaggle.com/datasets/zalando-research/fashionmnist
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Multiclass Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Citra pakaian $28 \times 28$ piksel diprediksi ke dalam jenis produk garmen diskrit, bukan atribut ukuran metrik kain.
  * **Bukti Multiclass Classification:** Variabel target `label` terdiri dari **10 kelas produk pakaian** eksklusif ($0$ hingga $9$): *T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag,* dan *Ankle boot*. Tiap gambar hanya memiliki satu label mutlak.

### 3. Iris Flower Dataset
* **Judul Dataset:** Iris Flower Dataset
* **URL:** https://www.kaggle.com/datasets/arshid/iris-flower-dataset
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Multiclass Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Fitur fisik morfologi (panjang dan lebar sepal serta petal) digunakan untuk menentukan taksonomi spesies bunga, bukan menghitung pertumbuhan biologis numerik.
  * **Bukti Multiclass Classification:** Kolom target `species` terdiri dari **3 varietas spesies diskrit**:
    * *Iris-setosa*
    * *Iris-versicolor*
    * *Iris-virginica*
    Jumlah kelas $K = 3 > 2$, dan satu spesimen bunga tidak mungkin merangkap dua spesies sekaligus.

---

## C. Multilabel Classification (Bisa Banyak Label Aktif per Sampel)

Pada klasifikasi multilabel (*multilabel*), target tidak bersifat saling meniadakan. Satu sampel observasi dapat memiliki label nol, satu, atau lebih dari satu label aktif secara simultan ($y \in \{0, 1\}^K$).

### 1. GoEmotions (Google's Sentiment and Emotion Dataset)
* **Judul Dataset:** GoEmotions: Google's Sentiment and Emotion Dataset
* **URL:** https://www.kaggle.com/datasets/shivamb/go-emotions-google-emotions-dataset
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Multilabel Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Teks komentar Reddit diidentifikasi keberadaan spektrum emosi diskritnya, bukan menghasilkan skor polaritas numerik kontinu tunggal.
  * **Bukti Multilabel Classification:** Dataset memiliki **28 kolom kelas target terpisah** (27 kategori emosi spesifik seperti *admiration, amusement, gratitude, love, optimism*, dll., ditambah 1 kategori *neutral*). Satu baris teks komentar dapat bernilai `1` pada beberapa kolom emosi sekaligus (misalnya sebuah komentar yang memuat rasa kagum sekaligus syukur akan bernilai `1` pada kolom `admiration` dan `1` pada kolom `gratitude`).

### 2. CelebFaces Attributes (CelebA) Dataset
* **Judul Dataset:** CelebFaces Attributes (CelebA) Dataset
* **URL:** https://www.kaggle.com/datasets/jessicali9530/celeba-dataset
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Multilabel Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Model bertugas mendeteksi kehadiran fitur-fitur wajah diskrit, bukan memprediksi koordinat fitur wajah (*landmark regression*).
  * **Bukti Multilabel Classification:** Terdapat **40 kolom atribut biner visual** (*Smiling, Eyeglasses, Young, Male, Black_Hair, Pale_Skin*, dsb.). Satu foto wajah manusia dapat memiliki banyak atribut aktif sekaligus (misalnya seorang subjek foto bisa bernilai `1` pada atribut `Smiling`, `1` pada `Eyeglasses`, dan `1` pada `Young`).

### 3. The Movies Dataset
* **Judul Dataset:** The Movies Dataset
* **URL:** https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset
* **Jenis Tugas:** Classification (Bukan Regresi)
* **Kategori Spesifik:** Multilabel Classification
* **Alasan & Bukti Teknis:**
  * **Mengapa Klasifikasi, Bukan Regresi?** Analisis berfokus pada pelabelan genre tematik film berdasarkan sinopsis/metadata, bukan memprediksi angka box office kontinu atau estimasi biaya produksi.
  * **Bukti Multilabel Classification:** Kolom target `genres` berisi daftar kategori genre perfilman (*Action, Adventure, Comedy, Drama, Romance, Sci-Fi*, dll.). Dalam industri perfilman, satu film umumnya merangkap beberapa genre sekaligus (misalnya film dapat bergenre *Action*, *Adventure*, dan *Sci-Fi* secara bersamaan).

---

## Ringkasan Perbandingan 9 Dataset

| No | Nama Dataset | URL | Jumlah Kelas / Atribut | Sifat Label per Baris Data | Jenis Klasifikasi |
|---|---|---|---|---|---|
| 1 | **Telco Customer Churn** | https://www.kaggle.com/datasets/blastchar/telco-customer-churn | 2 kelas (`Yes`, `No`) | Tunggal (Eksklusif) | **Binary Classification** |
| 2 | **Credit Card Fraud Detection** | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | 2 kelas (`0`, `1`) | Tunggal (Eksklusif) | **Binary Classification** |
| 3 | **Breast Cancer Wisconsin** | https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data | 2 kelas (`M`, `B`) | Tunggal (Eksklusif) | **Binary Classification** |
| 4 | **Sign Language MNIST** | https://www.kaggle.com/datasets/datamunge/sign-language-mnist | 24 kelas huruf | Tunggal (Eksklusif) | **Multiclass Classification** |
| 5 | **Fashion MNIST** | https://www.kaggle.com/datasets/zalando-research/fashionmnist | 10 kelas pakaian | Tunggal (Eksklusif) | **Multiclass Classification** |
| 6 | **Iris Flower Dataset** | https://www.kaggle.com/datasets/arshid/iris-flower-dataset | 3 kelas spesies | Tunggal (Eksklusif) | **Multiclass Classification** |
| 7 | **GoEmotions Dataset** | https://www.kaggle.com/datasets/shivamb/go-emotions-google-emotions-dataset | 28 kategori emosi | Jamak (Bisa $>1$ label) | **Multilabel Classification** |
| 8 | **CelebFaces Attributes (CelebA)** | https://www.kaggle.com/datasets/jessicali9530/celeba-dataset | 40 atribut wajah | Jamak (Bisa $>1$ label) | **Multilabel Classification** |
| 9 | **The Movies Dataset** | https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset | Ragam genre film | Jamak (Bisa $>1$ label) | **Multilabel Classification** |