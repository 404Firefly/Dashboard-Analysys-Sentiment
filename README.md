# Indonesian Sentiment Analysis using Deep Learning

Proyek ini merupakan implementasi **Analisis Sentimen Bahasa Indonesia** menggunakan pendekatan Deep Learning dengan arsitektur Transformer. Proyek bertujuan untuk mengklasifikasikan teks ke dalam kategori sentimen positif dan negatif melalui proses preprocessing, eksplorasi data, pelatihan model, hingga pengujian hasil prediksi.

Model yang digunakan mengacu pada pendekatan Transformer, dengan IndoBERT sebagai salah satu model bahasa yang dapat diterapkan untuk klasifikasi teks Bahasa Indonesia.

## 🎯 Tujuan Proyek

1. Melakukan eksplorasi dan visualisasi dataset sentimen.
2. Membersihkan teks melalui tahapan preprocessing.
3. Melakukan normalisasi kata tidak baku menggunakan kamus slang.
4. Menghapus kata yang tidak memiliki pengaruh signifikan menggunakan stopword.
5. Menganalisis kata yang paling sering muncul dalam dataset.
6. Membangun model klasifikasi sentimen menggunakan Deep Learning.
7. Mengevaluasi performa model menggunakan data testing.
8. Mengimplementasikan model ke dalam website agar dapat digunakan untuk memprediksi sentimen teks secara langsung.

## 🛠️ Teknologi yang Digunakan

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- WordCloud
- Scikit-learn (pembagian data dan evaluasi)
- PyTorch / TensorFlow
- Hugging Face Transformers
- IndoBERT

## 📁 Struktur Repository

```text
indonesian-sentiment-analysis/
│
├── dataset/
│   └── dataset.csv
│
├── kamus/
│   ├── stopword.txt
│   └── Kamus_alay.csv
│
├── notebooks/
│   └── sentiment_analysis.ipynb
│
├── models/
│   └── (model hasil training)
│
├── website/
│   └── (implementasi model pada website)
│
├── requirements.txt
└── README.md
```

## 📚 Dataset dan Sumber Kamus

Proyek ini menggunakan dataset teks yang memiliki label sentimen positif dan negatif.

Selain dataset, terdapat dua sumber daya tambahan untuk membantu proses preprocessing:

**1. stopword.txt**

Berisi kumpulan kata yang dianggap kurang memiliki kontribusi terhadap analisis sentimen. File ini digunakan untuk menghapus kata-kata yang tidak diperlukan dalam proses pengolahan teks.

**2. Kamus_alay.csv**

Berisi pasangan kata tidak baku atau kata slang dengan padanan kata bakunya. Kamus ini digunakan untuk melakukan normalisasi teks agar variasi penulisan kata menjadi lebih seragam.

## ⚙️ Tahapan Pengerjaan

Seluruh proses pengolahan dan pelatihan model dilakukan menggunakan Google Colab dengan tahapan sebagai berikut.

### 1. Visualisasi Data

Melakukan visualisasi awal untuk mengetahui distribusi data berdasarkan label sentimen.

- Biru: Sentimen Positif.
- Merah: Sentimen Negatif.

### 2. Preprocessing Pertama

Melakukan pembersihan teks awal, meliputi:

- Menghapus kata atau karakter yang berulang.
- Mengubah double space menjadi single space.
- Menghapus emoji.
- Menghapus tanda baca yang tidak diperlukan.

### 3. Preprocessing Kedua

Melakukan normalisasi dan pembersihan teks lanjutan menggunakan:

- Kamus_alay.csv untuk mengubah kata slang menjadi kata baku.
- stopword.txt untuk menghapus kata-kata yang tidak diperlukan.

### 4. Eksplorasi Data

Menganalisis kata-kata yang sering muncul dalam dataset dan menampilkan visualisasi frekuensi kemunculan kata.

### 5. WordCloud

Membuat visualisasi WordCloud untuk menampilkan kata-kata yang paling sering muncul dalam data sentimen.

### 6. Pembagian Dataset

Membagi dataset menjadi dua bagian:

- Training Set: Digunakan untuk melatih model.
- Testing Set: Digunakan untuk menguji kemampuan model terhadap data yang belum pernah dilihat.

### 7. Pembangunan Model

Mengimplementasikan pendekatan Deep Learning menggunakan arsitektur Transformer.

Model yang menjadi contoh penerapan adalah IndoBERT, yang merupakan model bahasa berbasis Transformer untuk Bahasa Indonesia.

**Catatan:** Proyek ini tidak menggunakan algoritma Machine Learning tradisional sebagai model klasifikasi utama.

### 8. Evaluasi dan Pengujian Model

Melakukan evaluasi untuk mengetahui performa model melalui:

- Learning Curve.
- Hyperparameter Tuning.
- Prediksi pada Testing Set.
- Accuracy.
- Precision.
- Recall.
- F1-Score.
- Confusion Matrix.

### 9. Implementasi Website

Model yang telah dilatih dan dievaluasi akan diterapkan ke dalam website. Pengguna dapat memasukkan teks untuk mendapatkan hasil prediksi sentimen dari model.

Hasil prediksi akan menampilkan teks masukan beserta kategori sentimennya, yaitu positif atau negatif.

## 📊 Hasil yang Diharapkan

- Dataset berhasil dibersihkan dan dinormalisasi.
- Visualisasi distribusi sentimen dan frekuensi kata berhasil ditampilkan.
- Model Deep Learning berbasis Transformer berhasil dilatih.
- Performa model dapat dievaluasi menggunakan data testing.
- Model dapat melakukan prediksi sentimen terhadap teks baru.
- Model dapat diintegrasikan ke dalam website.

## ⚠️ Batasan Proyek

- Tidak menggunakan Machine Learning tradisional sebagai model klasifikasi utama.
- Minimal menggunakan pendekatan Deep Learning.
- Transformer menjadi pendekatan utama yang digunakan dalam proyek.
- IndoBERT menjadi salah satu contoh model yang diterapkan.
- Dataset harus memiliki label sentimen untuk kebutuhan supervised learning.

## 👨‍💻 Author

**[Nama Mahasiswa]**

Proyek ini dibuat untuk memenuhi penugasan mata kuliah terkait penerapan Deep Learning dalam pengolahan bahasa alami (Natural Language Processing).
