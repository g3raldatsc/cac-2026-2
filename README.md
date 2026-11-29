# SIAGA KARANG

Kerangka Evaluasi Terkunci untuk Machine Learning Prioritas Pemantauan Pemutihan Karang dan Uji Batas Generalisasinya ke Indonesia

Machine Learning Solution Challenge, Cyan Academic Competition 2026 (Enterprise Data Management Laboratory). Tujuan SDGs: 14 (Ekosistem Lautan) sebagai tujuan utama dan 13 (Penanganan Perubahan Iklim) sebagai pendukung.

## Ringkasan

Kami menguji secara ketat sejauh mana Machine Learning dapat membantu pengelola terumbu karang menentukan lokasi yang diperiksa lebih dahulu saat terjadi tekanan panas laut. Kriteria keberhasilan dikunci sebelum model dijalankan, validasi memakai blok spasial, dan setiap keputusan disertai selang kepercayaan bootstrap blok. Hasilnya jujur: model berbasis pohon belum terbukti lebih baik daripada tekanan panas saja di dalam satu sumber data, tidak terbukti berlaku pada sumber dan wilayah yang tidak dilatih termasuk Indonesia, dan perubahan tutupan karang hanya dapat diprediksi sedikit dari tutupan awal. Satu hasil positif yang sempit: pada protokol Reef Check dan periode 2015 sampai 2019, urutan lokasi menurut model cenderung lebih baik daripada tekanan panas saja, tetapi riwayat pemutihan lokasi dapat menyamainya.

## Pertanyaan dan jawaban berbasis bukti

| Pertanyaan | Jawaban |
| :--- | :--- |
| Apakah Machine Learning memprediksi pemutihan lebih baik daripada tekanan panas saja? | Belum terbukti di dalam satu sumber data. Pada uji temporal Reef Check, XGBoost mencapai AUC 0,668 berbanding 0,549, tetapi riwayat lokasi menyamainya (0,739 untuk keduanya pada lokasi dikenal) |
| Apakah berlaku pada sumber dan wilayah baru, termasuk Indonesia? | Tidak terbukti. Pada transfer ke Indonesia seluruh selang selisih terhadap tekanan panas saja mencakup nol, dan probabilitas absolut tidak andal |
| Apakah dapat memprediksi pemulihan? | Tidak. Perubahan tutupan karang hanya dapat diprediksi sedikit dari tutupan awal (R kuadrat 0,074), dan pengaruh tekanan panas tidak terdeteksi |
| Apa yang terbukti berguna? | Kerangka evaluasi yang dikunci, temuan kualitas data pada dua basis data terbuka, hasil negatif yang terukur, dan urutan lokasi pemeriksaan pada protokol Reef Check yang sempit |

## Status lima kriteria lapisan Bahaya

| Kriteria | Status |
| :--- | :--- |
| 1. Pembedaan di dalam sumber melampaui tekanan panas saja | Tidak terpenuhi |
| 2. Brier lebih baik daripada laju dasar per sumber | Tidak terpenuhi |
| 3. Kalibrasi | Terpenuhi menurut bunyi, dengan bukti lemah |
| 4. AUC Indonesia di atas kebetulan | Tidak terpenuhi |
| 5. Ketahanan terhadap penahanan sumber dan uji temporal | Tidak terpenuhi |

Seluruh empat kriteria lapisan Ketahanan juga tidak terpenuhi.

## Isi repositori

| Folder | Isi |
| :--- | :--- |
| Notebook | Lima notebook CRISP-DM: Problem Understanding, Data Understanding, Data Preparation, Modeling, Evaluation |
| Dataset | Raw (data mentah, tidak diubah) dan Clean (dataset bersih beserta berkas konfigurasi) |
| Model | Model akhir, prediksi luar-sampel, dan hasil penyetelan |
| Dashboard | Aplikasi Streamlit dan paket datanya |
| Aset | Gambar dan catatan pendukung |
| Laporan | Laporan dan materi presentasi |

## Cara menjalankan ulang

1. Pasang pustaka dari requirements.txt dengan pip install -r requirements.txt.
2. Unduh Global Coral Bleaching Database (berkas SQLite, doi.org/10.6084/m9.figshare.c.5314466) ke Dataset/Raw/GCBD, dan HeatCRD (bco-dmo.org/dataset/933334) ke Dataset/Raw/HeatCRD.
3. Jalankan notebook 1 sampai 5 secara berurutan. Benih acak ditetapkan 42.
4. Jalankan dashboard dari folder proyek dengan perintah streamlit run Dashboard/app.py.

## Data dan lisensi

- Global Coral Bleaching Database: van Woesik dan Kratochwill (2022), Scientific Data 9, 20. Arsip NOAA NCEI Accession 0228498. Lisensi penggunaan ulang berkas pada figshare sedang diperiksa.
- Heatwaves and Coral-Recovery Database: van Woesik dan Kratochwill (2024), Scientific Data 11. Lisensi Creative Commons Attribution 4.0.
- Metrik suhu laut berasal dari Coral Reef Temperature Anomaly Database versi 6 (NOAA NCEI).

## Keterbatasan

- Data bersifat observasional, sehingga hubungan yang ditemukan adalah asosiasi.
- Data Indonesia seluruhnya dari protokol Reef Check, dan laju pemutihannya berbeda antar wilayah dan periode.
- Tekanan panas hanya tercatat 12 minggu sebelum survei, sehingga gelombang panas di antara dua survei tidak teramati.
- Survei cenderung dilakukan setelah peristiwa panas, sehingga bias pelaporan mungkin ada dengan ukuran yang tidak diketahui.
- Sebagian analisis dipilih sesudah melihat hasil lain, dan hal itu dicatat pada notebook Evaluation.

## Sitasi

van Woesik, R. dan Kratochwill, C. (2022). A global coral-bleaching database, 1980-2020. Scientific Data, 9, 20.

van Woesik, R. dan Kratochwill, C. (2024). A global database on coral recovery following marine heatwaves. Scientific Data, 11.