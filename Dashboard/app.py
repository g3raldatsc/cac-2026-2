import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from xgboost import DMatrix

FOLDER = Path(__file__).parent
st.set_page_config(page_title="SIAGA KARANG", layout="wide")

IRISAN_1 = "Reef Check, lokasi beriwayat survei"
IRISAN_2 = "Reef Check, seluruh lokasi"
IRISAN_3 = "Indonesia (seluruhnya protokol Reef Check)"
KOMPONEN = {
    "Tekanan panas (TSA_DHW saat survei)": "TSA_DHW",
    "Skor model XGBoost (luar-sampel)": "skor_model",
    "Riwayat lokasi (laju pemutihan sampai 2014)": "riwayat_lokasi",
}


@st.cache_data
def muat_data():
    tabel = pd.read_csv(FOLDER / "data" / "kejadian_uji.csv")
    tabel["lokasi_dikenal"] = tabel["lokasi_dikenal"].astype(bool)
    return tabel


@st.cache_data
def muat_meta():
    with open(FOLDER / "data" / "metadata.json", encoding="utf-8") as berkas:
        return json.load(berkas)


@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / "model" / "model_XGBoost_A_semua_sumber.joblib")


def presisi_teratas(y, skor, persen):
    y = np.asarray(y, dtype=float)
    skor = np.asarray(skor, dtype=float)
    k = max(1, int(round(len(y) * persen)))
    ambang = np.sort(skor)[::-1][k - 1]
    atas = skor > ambang
    sama = skor == ambang
    sisa = k - int(atas.sum())
    positif = float(y[atas].sum())
    if sama.sum() > 0 and sisa > 0:
        positif += y[sama].mean() * sisa
    return positif / k


def angka(n):
    return f"{int(n):,}".replace(",", ".")


def pilih_irisan(df, nama):
    if nama == IRISAN_1:
        return df[(df["sumber"] == "Reef_Check") & df["lokasi_dikenal"]]
    if nama == IRISAN_2:
        return df[df["sumber"] == "Reef_Check"]
    return df[df["negara"] == "Indonesia"]


def halaman_ringkasan(df):
    st.title("SIAGA KARANG")
    st.subheader("Kerangka evaluasi terkunci untuk prioritas pemantauan pemutihan karang dan uji batas generalisasinya ke Indonesia")
    st.markdown(
        "Dashboard ini menampilkan hasil uji balik pada kejadian survei karang tahun 2015 sampai 2019 "
        "dari Global Coral Bleaching Database. Seluruh angka berasal dari model yang dilatih sampai 2014, "
        "sehingga tidak ada kejadian yang dinilai oleh model yang pernah melihatnya."
    )
    kolom1, kolom2, kolom3 = st.columns(3)
    kolom1.metric("Kriteria lapisan Bahaya yang terpenuhi", "1 dari 5", help="Satu-satunya yang terpenuhi adalah kalibrasi, dan buktinya lemah.")
    kolom2.metric("Kriteria lapisan Ketahanan yang terpenuhi", "0 dari 4")
    kolom3.metric("Kejadian uji balik 2015 sampai 2019", angka(len(df)))
    st.markdown("#### Apa yang ditunjukkan dashboard ini")
    st.markdown(
        "- Pada lokasi yang sudah punya riwayat survei di bawah protokol Reef Check, daftar lokasi teratas menurut skor model "
        "cenderung memuat lebih banyak kejadian pemutihan daripada daftar menurut tekanan panas saja. Perbedaannya belum terbukti secara statistik.\n"
        "- Riwayat pemutihan lokasi itu sendiri memberi urutan yang setara dengan model.\n"
        "- Tiga komponen ditampilkan terpisah dan tidak digabung, karena gabungan tidak terbukti menambah nilai."
    )
    st.markdown("#### Apa yang tidak boleh disimpulkan")
    st.markdown(
        "- Model ini bukan alat deteksi: seluruh pendekatan hanya menangkap kurang dari 9 persen kejadian pemutihan pada daftar teratas yang sempit.\n"
        "- Tidak ada bukti model lebih baik daripada tekanan panas saja pada sumber data atau wilayah yang tidak dilatih, termasuk Indonesia.\n"
        "- Probabilitas absolut tidak dilaporkan untuk Indonesia, karena laju pemutihan di sana berbeda antar wilayah dan periode, dan kalibrasi lokal tidak membantu.\n"
        "- Tidak ada skor pemulihan. Perubahan tutupan karang hanya dapat diprediksi sedikit dari tutupan awal (regresi ke rata-rata)."
    )


def halaman_prioritas(df):
    st.header("Daftar prioritas pemeriksaan (uji balik 2015 sampai 2019)")
    st.info(
        "Bayangkan pengelola hanya mampu memeriksa sebagian kecil lokasi. Halaman ini menunjukkan, pada uji balik, "
        "berapa persen lokasi yang diperiksa lebih dulu ternyata benar mengalami pemutihan."
    )
    kolom1, kolom2, kolom3 = st.columns(3)
    nama_irisan = kolom1.selectbox("Kelompok data", [IRISAN_1, IRISAN_2, IRISAN_3])
    pilihan = list(KOMPONEN)
    if nama_irisan == IRISAN_3:
        pilihan = [k for k in pilihan if KOMPONEN[k] != "riwayat_lokasi"]
        st.warning(
            "Data Indonesia seluruhnya dari protokol Reef Check dan hanya sebagian kecil lokasinya punya riwayat. "
            "Komponen riwayat tidak ditampilkan, dan tidak ada bukti model lebih baik daripada tekanan panas saja di Indonesia."
        )
    if nama_irisan == IRISAN_2:
        st.warning("Pada lokasi tanpa riwayat, komponen riwayat hanya berisi laju umum Reef Check dan tidak membedakan lokasi.")
    nama_komponen = kolom2.selectbox("Urutkan berdasarkan", pilihan)
    persen = kolom3.slider("Persentase teratas yang diperiksa", 5, 30, 10, step=5, format="%d%%") / 100

    kolom = KOMPONEN[nama_komponen]
    sub = pilih_irisan(df, nama_irisan).sort_values([kolom, "Sample_ID"], ascending=[False, True]).reset_index(drop=True)
    k = max(1, int(round(len(sub) * persen)))
    sub["kelompok"] = np.where(sub.index < k, "Diperiksa lebih dulu", "Lainnya")
    laju = float(sub["amatan_pemutihan"].mean())
    presisi = presisi_teratas(sub["amatan_pemutihan"], sub[kolom], persen)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kejadian pada kelompok data", angka(len(sub)))
    m2.metric("Diperiksa lebih dulu", angka(k))
    m3.metric("Benar memutih pada daftar teratas", f"{presisi:.0%}")
    m4.metric("Laju pemutihan seluruh kelompok", f"{laju:.0%}")

    baris = []
    for nama, kol in KOMPONEN.items():
        if nama_irisan == IRISAN_3 and kol == "riwayat_lokasi":
            continue
        baris.append({"Urutkan berdasarkan": nama, "Persen benar memutih": presisi_teratas(sub["amatan_pemutihan"], sub[kol], persen)})
    perbandingan = pd.DataFrame(baris)
    gambar = px.bar(perbandingan, x="Urutkan berdasarkan", y="Persen benar memutih", range_y=[0, 1], height=340, text_auto=".0%")
    gambar.update_layout(title=f"Garis putus-putus: laju dasar kelompok ({laju:.0%})", yaxis_tickformat=".0%")
    gambar.add_hline(y=laju, line_dash="dash")
    st.plotly_chart(gambar)
    st.caption(
        "Selisih antar komponen kecil dibandingkan ketidakpastiannya (selang 95 persen bootstrap blok lebar, lihat halaman Bukti dan batas). "
        "Banyak lokasi bernilai TSA_DHW nol, sehingga urutan di antara nilai yang sama tidak bermakna dan dihitung dengan nilai harapan."
    )

    zoom = 3.5 if nama_irisan == IRISAN_3 else 1.2
    try:
        peta = px.scatter_map(
            sub, lat="lintang", lon="bujur", color="kelompok",
            color_discrete_map={"Diperiksa lebih dulu": "#d62728", "Lainnya": "#9aa5b1"},
            hover_data=["Site_ID", "tahun", kolom], zoom=zoom, height=520, map_style="open-street-map",
        )
        st.plotly_chart(peta)
    except Exception:
        st.map(sub.rename(columns={"lintang": "lat", "bujur": "lon"}), latitude="lat", longitude="lon")

    tampil = sub.loc[sub.index < k, ["Site_ID", "negara", "tahun", "bulan", "TSA_DHW", "riwayat_lokasi", "jumlah_survei_riwayat", "skor_model", "amatan_pemutihan"]].copy()
    tampil["amatan_pemutihan"] = np.where(tampil["amatan_pemutihan"] == 1, "Ya", "Tidak")
    if nama_irisan == IRISAN_3:
        tampil = tampil.drop(columns=["riwayat_lokasi", "jumlah_survei_riwayat"])
    st.dataframe(tampil.rename(columns={"amatan_pemutihan": "Benar memutih (amatan)", "skor_model": "skor_model (peringkat, bukan probabilitas)"}))
    st.download_button("Unduh daftar teratas (CSV)", tampil.to_csv(index=False).encode("utf-8"), "daftar_prioritas_uji_balik.csv", "text/csv")


def halaman_penjelasan(df, meta):
    st.header("Penjelasan skor model")
    st.warning(
        "Penjelasan memakai model akhir yang dilatih pada seluruh data (2015 sampai 2019 termasuk). Skor pada halaman Daftar prioritas berasal dari model "
        "yang dilatih sampai 2014. Halaman ini menjelaskan cara model memakai fitur, bukan kinerjanya, dan bukan hubungan sebab akibat."
    )
    pilihan_negara = st.selectbox("Negara", ["Indonesia"] + sorted(n for n in df["negara"].unique() if n != "Indonesia"))
    sub = df[df["negara"] == pilihan_negara]
    label = dict(zip(sub["Sample_ID"], "Lokasi " + sub["Site_ID"].astype(str) + " | tahun " + sub["tahun"].astype(int).astype(str) + " | bulan " + sub["bulan"].astype(int).astype(str)))
    pilihan = st.selectbox("Kejadian survei", list(label), format_func=lambda s: label[s])
    kolom = meta["kolom_fitur"]
    baris = sub[sub["Sample_ID"] == pilihan].iloc[0]
    x = pd.DataFrame([[float(baris[k]) for k in kolom]], columns=kolom)
    kontribusi = muat_model().get_booster().predict(DMatrix(x), pred_contribs=True)[0]
    tabel = pd.DataFrame({"Fitur": kolom, "Kontribusi (log-odds)": kontribusi[:-1], "Nilai": x.iloc[0].values})
    tabel["Kelompok"] = np.where(tabel["Fitur"].isin(meta["kolom_kondisi_panas"]), "Kondisi panas saat survei", "Ciri lokasi dan musim")
    tabel = tabel.reindex(tabel["Kontribusi (log-odds)"].abs().sort_values().index)
    gambar = px.bar(tabel, x="Kontribusi (log-odds)", y="Fitur", color="Kelompok", orientation="h", height=480, hover_data=["Nilai"])
    st.plotly_chart(gambar)
    total = tabel["Kontribusi (log-odds)"].abs().sum()
    pangsa = tabel.groupby("Kelompok")["Kontribusi (log-odds)"].apply(lambda s: s.abs().sum() / total)
    st.write("Pangsa kontribusi mutlak pada kejadian ini:", {k: f"{v:.0%}" for k, v in pangsa.items()})
    st.caption(
        "Pada seluruh data, sekitar 68 sampai 73 persen kontribusi model berasal dari ciri lokasi dan musim, yang sebagian besar tetap per lokasi dan berfungsi seperti "
        "pengenal lokasi. Arah pengaruh tekanan panas sesuai harapan fisik: makin tinggi TSA_DHW, makin besar kontribusinya terhadap kemungkinan pemutihan."
    )


def halaman_bukti():
    st.header("Bukti dan batas")
    st.markdown("#### Lima kriteria lapisan Bahaya yang dikunci sebelum model dijalankan")
    kriteria = pd.DataFrame([
        ["1. Pembedaan di dalam sumber: AUC rata-rata sumber sedikitnya 0,636 dan selang selisih terhadap TSA_DHW saja di atas nol", "0,636 (selang selisih -0,023 sampai 0,067)", "0,628 (-0,027 sampai 0,065)", "Tidak terpenuhi"],
        ["2. Brier lebih rendah daripada laju dasar per sumber (0,209)", "0,216", "0,224", "Tidak terpenuhi"],
        ["3. Kalibrasi: kemiringan 0,8 sampai 1,2 dan intersep paling banyak 0,1", "1,044 dan 0,039", "1,060 dan 0,031", "Terpenuhi menurut bunyi; selang kemiringan 0,55 sampai 1,60, bukti lemah"],
        ["4. Batas bawah selang AUC Indonesia di atas 0,5", "0,454", "0,480", "Tidak terpenuhi"],
        ["5. Tidak lebih rendah daripada TSA_DHW saja pada penahanan sumber dan uji temporal Reef Check", "Penahanan sumber gagal (0,578 berbanding 0,603), temporal lolos (0,614 berbanding 0,549)", "Penahanan sumber gagal (0,583 berbanding 0,603), temporal lolos (0,668 berbanding 0,549)", "Tidak terpenuhi"],
    ], columns=["Kriteria", "Random Forest", "XGBoost", "Status"])
    st.table(kriteria)
    st.markdown("#### Hasil kunci lainnya")
    hasil = pd.DataFrame([
        ["Uji balik Reef Check, lokasi dikenal, 10 persen teratas", "Presisi 56 persen (tekanan panas), 62 persen (riwayat), 67 persen (model) dengan laju dasar 32 persen. Selisih antar komponen belum terbukti"],
        ["Riwayat lokasi melawan model, lokasi dikenal", "AUC 0,739 untuk keduanya. Gabungan tidak terbukti menambah nilai"],
        ["Transfer ke Indonesia tanpa data Indonesia", "AUC 0,51 sampai 0,62 (TSA_DHW saja 0,55). Seluruh selang selisih terhadap TSA_DHW saja mencakup nol"],
        ["Kalibrasi lokal Indonesia", "Tidak membantu. Tidak ada kombinasi yang lebih baik daripada menebak laju lokal"],
        ["Lapisan Ketahanan (perubahan tutupan karang)", "R kuadrat 0,074, hampir seluruhnya dari tutupan awal. Tidak ada dari 16 model yang mengalahkan regresi linier. Pengaruh tekanan panas tidak terdeteksi, tetapi ujinya lemah"],
    ], columns=["Pengujian", "Hasil"])
    st.table(hasil)
    st.markdown("#### Batas pemakaian")
    st.markdown(
        "- Seluruh hasil berlaku pada data Global Coral Bleaching Database dengan protokol dan periode yang diuji, dan sebagian analisis dipilih setelah hasil lain terlihat.\n"
        "- Data Indonesia seluruhnya dari protokol Reef Check, dan laju pemutihannya berbeda antar wilayah dan periode.\n"
        "- Tekanan panas hanya tercatat 12 minggu sebelum survei. Gelombang panas di antara dua survei tidak teramati.\n"
        "- Survei cenderung dilakukan setelah peristiwa panas, sehingga bias pelaporan mungkin ada dengan ukuran yang tidak diketahui."
    )


def halaman_data():
    st.header("Data dan sumber")
    st.markdown(
        "- Global Coral Bleaching Database: van Woesik, R. dan Kratochwill, C. (2022), Scientific Data 9, 20. Arsip NOAA NCEI Accession 0228498.\n"
        "- Heatwaves and Coral-Recovery Database (HeatCRD): van Woesik, R. dan Kratochwill, C. (2024), Scientific Data 11. Lisensi Creative Commons Attribution 4.0.\n"
        "- Metrik suhu laut berasal dari Coral Reef Temperature Anomaly Database versi 6 (NOAA NCEI) yang sudah melekat pada kedua basis data.\n"
        "- Lisensi penggunaan ulang berkas Global Coral Bleaching Database pada figshare belum diperiksa. Sebelum pengumpulan, lisensi akan dicek."
    )
    st.caption("Kode, notebook, dan dataset bersih tersedia pada repositori proyek.")


def main():
    df = muat_data()
    meta = muat_meta()
    halaman = st.sidebar.radio("Halaman", ["Ringkasan", "Daftar prioritas pemeriksaan", "Penjelasan skor model", "Bukti dan batas", "Data dan sumber"])
    st.sidebar.caption("SIAGA KARANG. Hasil uji balik, bukan prediksi ke depan.")
    if halaman == "Ringkasan":
        halaman_ringkasan(df)
    elif halaman == "Daftar prioritas pemeriksaan":
        halaman_prioritas(df)
    elif halaman == "Penjelasan skor model":
        halaman_penjelasan(df, meta)
    elif halaman == "Bukti dan batas":
        halaman_bukti()
    else:
        halaman_data()


main()