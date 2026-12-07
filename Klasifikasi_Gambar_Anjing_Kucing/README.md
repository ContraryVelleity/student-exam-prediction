# Klasifikasi gambar anjing dan kucing

Notebook ini melatih model CNN untuk membedakan gambar anjing dan kucing. Datasetnya diambil dari `archive.zip` yang diunggah ke Google Drive, bukan diunduh dari internet.

Isi notebook seluruhnya kode, tanpa sel penjelasan. Setiap sel diawali satu komentar singkat, sisanya kode.

## Dataset

`archive.zip` berukuran 9,75 MB dan berisi dua folder kelas serta dua berkas CSV.

```
archive.zip
├── train/
│   ├── cat/            95 gambar
│   ├── dog/            180 gambar
│   └── classname.txt
├── val/
│   ├── cat/            24 gambar
│   ├── dog/            46 gambar
│   └── classname.txt
├── train.csv
└── val.csv
```

| Data | Jumlah | cat (label 0) | dog (label 1) |
|---|---|---|---|
| train | 275 | 95 | 180 |
| val | 70 | 24 | 46 |

`classname.txt` hanya berisi daftar nama kelas dan tidak dipakai untuk melatih model. Sel ekstrak memindahkannya ke folder `_metadata` supaya folder kelas tetap bersih.

CSV memakai kolom `image:FILE` dan `category`. Isinya sama persis dengan susunan folder, jadi CSV dipakai untuk mencocokkan jumlah data saja. Pelatihan mengambil label dari nama subfolder.

Data latih timpang: 65,5 persen anjing. Model yang selalu menjawab dog sudah mendapat akurasi 0,6545, angka itu dipakai sebagai pembanding di sel baseline.

## Menjalankan di Colab

1. Unggah `archive.zip` ke Google Drive.
2. Buka Colab, lalu `File > Upload notebook`.
3. Pilih `Runtime > Change runtime type > T4 GPU`. Tanpa GPU pelatihan tetap jalan, hanya lebih lama.
4. Jalankan sel dari atas ke bawah.

Sel kedua mencari `archive.zip` di dalam `MyDrive` sampai tiga tingkat folder kalau path bawaannya tidak cocok. Kalau file Anda ada lebih dalam dari itu, ubah `GDRIVE_ZIP` secara manual.

Berkas zip disalin dulu ke `/content` sebelum diekstrak. Membaca gambar langsung dari Drive saat pelatihan jauh lebih lambat.

## Alur notebook

Urutan selnya: cek versi TensorFlow dan ketersediaan GPU, mount Drive, ekstrak dataset, cocokkan jumlah gambar dengan CSV, periksa gambar rusak, tampilkan contoh tiap kelas, hitung baseline.

Setelah itu ada dua model. Yang pertama CNN kecil dengan BatchNormalization, GlobalAveragePooling2D, dan Dropout, berjumlah 250.561 parameter. Yang kedua MobileNetV2 dengan bobot ImageNet dalam keadaan beku, hanya lapisan head yang dilatih, berjumlah 2.259.265 parameter dengan 1.281 di antaranya bisa dilatih.

Keduanya dinilai dengan fungsi yang sama. Fungsi itu mencetak AUC, nilai minimum dan maksimum probabilitas, serta simpangan baku, lalu memberi peringatan kalau outputnya nyaris konstan atau arah tandanya terbalik. Ambang keputusan dicari dari data validasi dengan memaksimalkan balanced accuracy, bukan dipatok 0,5.

Sel terakhir memprediksi gambar yang Anda unggah sendiri, memakai model dengan AUC lebih tinggi. Model keduanya disimpan ke Drive bersama urutan kelas dan ambangnya.

## Hasil

Angka di bawah ini berasal dari satu kali run di Colab dengan TensorFlow 2.21.0 dan GPU T4.

| Model | Parameter | val AUC | Ambang | Balanced accuracy | Akurasi |
|---|---|---|---|---|---|
| CNN kecil | 250.561 | 0,562 | 0,35 | 0,552 | 0,529 |
| MobileNetV2 | 2.259.265 | 1,000 | 0,83 | 1,000 | 1,000 |
| Baseline selalu dog | - | 0,500 | - | 0,500 | 0,6545 |

Dua kolom terakhir dihitung setelah ambangnya ditentukan, jadi angkanya berbeda dari `val_accuracy` selama pelatihan. MobileNetV2 sendiri mencapai `val_accuracy` 0,9714 pada epoch terbaiknya.

Foto kucing uji menghasilkan `cat` dengan P(dog) 0,0058, jauh di bawah ambang 0,83.

## CNN kecil tidak belajar

Pelatihan CNN berhenti di epoch 15, lalu memulihkan bobot epoch 5 karena val AUC tertinggi hanya 0,568. Akurasi latih sempat naik ke 0,83 sementara akurasi validasi tertahan di 0,34. Probabilitas data validasi menyempit antara 0,331 dan 0,376 dengan simpangan baku 0,009, dan fungsi pemeriksa mencetak peringatan bahwa outputnya hampir konstan.

Jadi CNN ini belum menemukan pembeda antara kucing dan anjing. Bobotnya tetap disimpan sebagai pembanding, tetapi jangan dipakai untuk memprediksi.

Penyebab yang paling masuk akal adalah jumlah data. 275 gambar latih terlalu sedikit untuk melatih konvolusi dari nol, sementara MobileNetV2 sudah membawa ciri visual dari ImageNet dan hanya perlu menyesuaikan satu lapisan output.

## Soal ambang 0,83

Ambang itu dipilih dengan mencari nilai yang paling baik pada data validasi, dan data yang sama juga dipakai untuk menilai hasilnya. Karena itu angka 1,000 di tabel terlalu optimis dibandingkan performa di gambar baru.

Dengan 70 gambar validasi, satu gambar yang salah menggeser akurasi sekitar 1,4 poin persentase.

Untuk pemakaian sehari-hari, 0,5 lebih aman. Kalau ingin angka yang benar-benar jujur, pisahkan sebagian data menjadi set uji yang tidak pernah dipakai memilih ambang.

## Berkas yang dihasilkan

Sel penyimpanan menaruh tiga berkas di `MyDrive/Pertemuan20`.

- `model_mobilenet_cat_dog.keras`, model yang dipakai.
- `model_cnn_cat_dog.keras`, model pembanding.
- `kelas_dan_ambang.json`, berisi urutan kelas dan kedua nilai ambang.

Folder itu juga bisa berisi `class_indices.json` dari run sebelumnya. Berkas itu tidak dipakai lagi.

## Yang dibutuhkan

TensorFlow 2.x, scikit-learn, pandas, Pillow, dan matplotlib. Semuanya sudah tersedia di Colab. Notebook diuji pada TensorFlow 2.21.0.

## Kalau ada masalah

Zip tidak ditemukan berarti path di sel kedua salah, atau file belum terunggah ke Drive.

Kalau hasil prediksi selalu kelas yang sama, lihat cetakan fungsi pemeriksa. Simpangan baku di bawah 0,05 menandakan model tidak belajar, dan itu terjadi pada CNN di notebook ini.

Kalau hasilnya terbalik, artinya kucing keluar sebagai dog padahal modelnya terlihat bagus, periksa peringatan arah tanda. Kemungkinan urutan kelas tertukar.
