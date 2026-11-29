"""Prototype prediksi tingkat obesitas untuk skrining awal (K-Means + XGBoost, NHANES 2017–2018).

Jalankan di laptop:  streamlit run app.py
File yang harus satu folder: app.py, fitur_cluster.py, model_obesitas.pkl,
nhanes_obesitas_clean.csv, pembagian_data.csv
"""
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from fitur_cluster import TambahCluster  # wajib di-import sebelum model dibuka

WARNA = {"Normal": "#2e7d32", "Overweight": "#ef6c00", "Obesitas": "#c62828"}

# Isian angka: (label, min, max, langkah)
ANGKA = {
    "umur": ("Umur (tahun)", 20, 80, 1),
    "kalori": ("Energi (kkal/hari)", 0, 6000, 50),
    "protein": ("Protein (gram/hari)", 0, 300, 5),
    "karbo": ("Karbohidrat (gram/hari)", 0, 800, 10),
    "gula": ("Gula total (gram/hari)", 0, 400, 5),
    "lemak": ("Lemak total (gram/hari)", 0, 300, 5),
    "serat": ("Serat (gram/hari)", 0, 100, 1),
    "air_putih": ("Air putih (gram/hari, 1 gelas ≈ 240 g)", 0, 6000, 100),
    "makan_luar_rumah_mgg": ("Makan makanan yang tidak dimasak di rumah (kali/minggu)", 0, 22, 1),
    "fastfood_mgg": ("Makan fast food (kali/minggu)", 0, 22, 1),
    "makanan_siapsaji_bln": ("Makan makanan siap saji/instan (kali/bulan)", 0, 91, 1),
    "makanan_beku_bln": ("Makan makanan beku (kali/bulan)", 0, 91, 1),
    "jumlah_suplemen": ("Jumlah jenis suplemen yang diminum", 0, 20, 1),
    "menit_duduk_hari": ("Lama duduk per hari (menit)", 0, 1440, 30),
}
# Isian Ya/Tidak (1/0)
YA_TIDAK = {
    "jenis_kelamin": "Jenis kelamin (1 = laki-laki, 0 = perempuan)",
    "pakai_suplemen": "Minum vitamin/mineral/herbal/suplemen lain dalam 30 hari terakhir?",
    "aktivitas_berat_kerja": "Pekerjaan sehari-hari termasuk aktivitas fisik berat?",
    "aktivitas_sedang_kerja": "Pekerjaan sehari-hari termasuk aktivitas fisik sedang?",
    "jalan_sepeda": "Biasa berjalan kaki/bersepeda untuk bepergian?",
    "olahraga_berat": "Rutin olahraga berat (lari, sepak bola, dll.)?",
    "olahraga_sedang": "Rutin olahraga sedang (jalan cepat, bersepeda santai, dll.)?",
}
# Penjelasan (ikon ⓘ) tiap pertanyaan, mengikuti definisi kuesioner NHANES
BANTUAN = {
    "kalori": "Total energi dari makanan & minuman dalam sehari. Contoh: 1 piring nasi ≈ 200 kkal, 1 gelas teh manis ≈ 90 kkal.",
    "protein": "Contoh: 1 butir telur ≈ 6 g, 1 potong ayam ≈ 25 g, 1 potong tempe ≈ 5 g.",
    "karbo": "Contoh: 1 piring nasi ≈ 40 g, 1 lembar roti ≈ 15 g, 1 bungkus mi instan ≈ 55 g.",
    "gula": "Termasuk gula di minuman & makanan. Contoh: 1 sendok makan gula ≈ 12 g, 1 kaleng soda ≈ 35 g.",
    "lemak": "Contoh: 1 sendok makan minyak ≈ 14 g, 1 potong ayam goreng ≈ 15 g.",
    "serat": "Dari sayur, buah, kacang, biji-bijian utuh. Contoh: 1 mangkuk sayur ≈ 3 g, 1 buah apel ≈ 4 g.",
    "air_putih": "Air putih saja (bukan teh/kopi/jus). 1 gelas ≈ 240 g, 1 botol 600 ml ≈ 600 g.",
    "makan_luar_rumah_mgg": "Makanan yang tidak dimasak di rumah: dari restoran, warung, kantin, fast food, atau beli jadi.",
    "fastfood_mgg": "Makan di restoran cepat saji/pizza (mis. ayam goreng tepung, burger, pizza).",
    "makanan_siapsaji_bln": "Makanan instan atau siap santap dari toko/supermarket (mis. mi instan, nasi kotak siap makan).",
    "makanan_beku_bln": "Makanan beku yang tinggal dipanaskan (mis. nugget, sosis, pizza beku).",
    "pakai_suplemen": "Semua jenis digabung: multivitamin, vitamin C, kalsium, minyak ikan, herbal, protein, dll.",
    "jumlah_suplemen": "Banyaknya jenis suplemen berbeda yang diminum dalam 30 hari terakhir.",
    "aktivitas_berat_kerja": "Aktivitas berat = napas & detak jantung naik banyak, minimal 10 menit tanpa henti (mis. angkat beban berat, kerja bangunan).",
    "aktivitas_sedang_kerja": "Aktivitas sedang = napas & detak jantung naik sedikit, minimal 10 menit (mis. jalan cepat membawa barang ringan).",
    "jalan_sepeda": "Berjalan kaki atau bersepeda minimal 10 menit tanpa henti untuk pergi ke suatu tempat (bukan olahraga).",
    "olahraga_berat": "Olahraga yang membuat napas & detak jantung naik banyak, minimal 10 menit (mis. lari, sepak bola, basket).",
    "olahraga_sedang": "Olahraga yang membuat napas & detak jantung naik sedikit, minimal 10 menit (mis. jalan cepat, bersepeda santai, voli).",
    "menit_duduk_hari": "Total waktu duduk sehari (bekerja, belajar, di kendaraan, menonton, main HP), tidak termasuk tidur. 1 jam = 60 menit.",
}
KOLOM_INPUT = list(ANGKA) + list(YA_TIDAK)      # 21 kolom yang diisi pengguna (3 fitur % energi dihitung otomatis)
NAMA_ISIAN = {k: v[0] for k, v in ANGKA.items()} | {k: v.split("?")[0].split(" (")[0] for k, v in YA_TIDAK.items()}
CIRI = {  # kata untuk menamai segmen: (nilai lebih tinggi, nilai lebih rendah)
    "makan_luar_rumah_mgg": ("sering makan di luar", "jarang makan di luar"),
    "fastfood_mgg": ("sering makan fast food", "jarang makan fast food"),
    "persen_energi_gula": ("tinggi gula", "rendah gula"),
    "persen_energi_lemak": ("tinggi lemak", "rendah lemak"),
    "persen_energi_karbo": ("tinggi karbohidrat", "rendah karbohidrat"),
    "kalori": ("asupan energi tinggi", "asupan energi rendah"),
    "serat": ("tinggi serat", "rendah serat"),
    "air_putih": ("banyak minum air", "sedikit minum air"),
    "pakai_suplemen": ("minum suplemen", "tidak minum suplemen"),
    "jumlah_suplemen": ("banyak jenis suplemen", "sedikit jenis suplemen"),
    "makanan_siapsaji_bln": ("sering makan makanan siap saji", "jarang makan makanan siap saji"),
    "makanan_beku_bln": ("sering makan makanan beku", "jarang makan makanan beku"),
}


# ================================================================ logika (bisa diuji tanpa tampilan)
def muat_semua():
    """Membuka model dan data latih (untuk nilai awal form dan profil segmen)."""
    pk = joblib.load("model_obesitas.pkl")
    df = pd.read_csv("nhanes_obesitas_clean.csv").merge(pd.read_csv("pembagian_data.csv"), on="id")
    latih = df[df["set"] == "latih"].copy()
    latih["segmen"] = pk["segmen"].segmen(latih[pk["fitur"]])
    return pk, latih


def siapkan_data(data, fitur):
    """Data isian (1 baris atau banyak baris) -> DataFrame 24 fitur model.
    Persen energi dihitung dengan rumus yang sama seperti tahap Data Preparation."""
    X = data.reindex(columns=KOLOM_INPUT).apply(pd.to_numeric, errors="coerce").astype(float)
    kal = X["kalori"].where(X["kalori"] > 0)
    X["persen_energi_gula"] = (X["gula"] * 4 / kal * 100).clip(upper=100)
    X["persen_energi_lemak"] = (X["lemak"] * 9 / kal * 100).clip(upper=100)
    X["persen_energi_karbo"] = (X["karbo"] * 4 / kal * 100).clip(upper=100)
    return X.reindex(columns=fitur)


def siapkan_input(isian, fitur):
    """Isian form 1 orang (dictionary) -> DataFrame 1 baris."""
    return siapkan_data(pd.DataFrame([{k: (np.nan if v is None else v) for k, v in isian.items()}]), fitur)


def prediksi(X, pk):
    """1 orang: kelas tingkat obesitas, peluang tiap kelas, nomor segmen pola makan."""
    peluang = pk["model"].predict_proba(X)[0]
    return pk["kelas"][int(np.argmax(peluang))], dict(zip(pk["kelas"], peluang)), int(pk["segmen"].segmen(X)[0])


def prediksi_banyak(X, pk):
    """Banyak orang sekaligus: tabel hasil prediksi."""
    peluang = pk["model"].predict_proba(X)
    hasil = pd.DataFrame({"prediksi": [pk["kelas"][i] for i in peluang.argmax(axis=1)],
                          "segmen": pk["segmen"].segmen(X) + 1})
    for i, k in enumerate(pk["kelas"]):
        hasil[f"peluang_{k}"] = peluang[:, i].round(3)
    return hasil


def keyakinan(peluang):
    """Tingkat keyakinan dari peluang tiap kelas (dict).
    Rendah  : peluang tertinggi < 50% atau selisih dengan kelas kedua < 10 poin.
    Tinggi  : peluang tertinggi >= 60%. Selain itu Sedang."""
    urut = sorted(peluang.values(), reverse=True)
    if urut[0] < 0.5 or urut[0] - urut[1] < 0.10:
        return "Rendah"
    return "Tinggi" if urut[0] >= 0.6 else "Sedang"


def evaluasi_label(label_asli, prediksi_kelas, kelas):
    """Jika CSV punya kolom label_asli: persentase benar & tabel asli vs tebakan."""
    cocok = label_asli.isin(kelas)
    if not cocok.any():
        return None, None
    benar = float((label_asli[cocok] == prediksi_kelas[cocok]).mean())
    tabel = pd.crosstab(label_asli[cocok], prediksi_kelas[cocok], rownames=["Label asli"], colnames=["Prediksi"])
    return benar, tabel.reindex(index=kelas, columns=kelas, fill_value=0)


def peringatan(baris):
    """Daftar peringatan untuk 1 baris isian (Series berisi 21 kolom input): kosong & tidak wajar."""
    p = [f"**{NAMA_ISIAN[c]}** tidak diisi → diganti nilai tengah (median) data." for c in KOLOM_INPUT if pd.isna(baris.get(c))]
    kal, gula, karbo, lemak, protein = (baris.get(c) for c in ["kalori", "gula", "karbo", "lemak", "protein"])
    if pd.notna(kal) and not 500 <= kal <= 5000:
        p.append(f"Energi {kal:,.0f} kkal/hari di luar kisaran wajar (500–5.000 kkal). Hasil bisa kurang tepat.")
    if pd.notna(gula) and pd.notna(karbo) and gula > karbo:
        p.append("Gula lebih besar dari karbohidrat, padahal gula termasuk karbohidrat. Mohon cek kembali.")
    if all(pd.notna(v) for v in [kal, karbo, lemak, protein]) and kal > 0 and (karbo * 4 + lemak * 9 + protein * 4) > 1.3 * kal:
        p.append("Energi dari karbohidrat, lemak, dan protein jauh melebihi energi yang diisi. Mohon cek kembali.")
    if pd.notna(baris.get("fastfood_mgg")) and pd.notna(baris.get("makan_luar_rumah_mgg")) \
            and baris["fastfood_mgg"] > baris["makan_luar_rumah_mgg"]:
        p.append("Fast food lebih sering daripada makan di luar rumah, padahal fast food termasuk makan di luar.")
    if baris.get("pakai_suplemen") == 0 and pd.notna(baris.get("jumlah_suplemen")) and baris["jumlah_suplemen"] > 0:
        p.append("Menjawab tidak minum suplemen, tetapi jumlah jenis suplemen lebih dari 0.")
    return p


def periksa_csv(data):
    """Memeriksa file CSV unggahan. Hasil: (pesan_error, daftar_peringatan, data_bersih)."""
    kurang = [c for c in KOLOM_INPUT if c not in data.columns]
    if kurang:
        return f"Kolom berikut tidak ada di file: {', '.join(kurang)}. Gunakan template CSV.", [], None
    if data.empty:
        return "File CSV tidak berisi data.", [], None
    bersih = data[KOLOM_INPUT].apply(pd.to_numeric, errors="coerce")
    pesan = []
    bukan_angka = int((bersih.isna() & data[KOLOM_INPUT].notna()).sum().sum())
    if bukan_angka:
        pesan.append(f"{bukan_angka} sel berisi teks/bukan angka → dianggap kosong.")
    for c in YA_TIDAK:
        salah = bersih[c].notna() & ~bersih[c].isin([0, 1])
        if salah.any():
            pesan.append(f"Kolom {c}: {int(salah.sum())} baris bukan 0/1 → dianggap kosong.")
            bersih.loc[salah, c] = np.nan
    for c, (_, lo, hi, _) in ANGKA.items():
        luar = bersih[c].notna() & ~bersih[c].between(lo, hi)
        if luar.any():
            pesan.append(f"Kolom {c}: {int(luar.sum())} baris di luar kisaran {lo}–{hi}. Hasil baris tersebut bisa kurang tepat.")
    kosong = int(bersih.isna().sum().sum())
    if kosong:
        pesan.append(f"Total {kosong} sel kosong → diganti nilai tengah (median) data oleh model.")
    return None, pesan, bersih


def baca_csv(berkas):
    """Membaca CSV dengan pemisah koma ATAU titik koma (Excel berbahasa Indonesia menyimpan CSV dengan ';'
    dan desimal ','). Hasil: DataFrame, atau None jika gagal."""
    try:
        mentah = berkas.getvalue() if hasattr(berkas, "getvalue") else berkas.read()
        teks = mentah.decode("utf-8-sig", errors="replace")
        baris1 = teks.splitlines()[0] if teks.strip() else ""
        if baris1.count(";") > baris1.count(","):
            return pd.read_csv(io.StringIO(teks), sep=";", decimal=",")
        return pd.read_csv(io.StringIO(teks))
    except Exception:
        return None


def nama_segmen(latih, fitur_kmeans):
    """Menamai tiap segmen dari 2 ciri yang paling berbeda dibanding rata-rata semua responden."""
    rata, sd = latih[fitur_kmeans].mean(), latih[fitur_kmeans].std()
    nama = {}
    for s, g in latih.groupby("segmen"):
        z = ((g[fitur_kmeans].mean() - rata) / sd).dropna()
        top = []
        for f in z.abs().sort_values(ascending=False).index:      # ambil 2 ciri, suplemen cukup sekali
            if f in CIRI and not (("suplemen" in f) and any("suplemen" in t for t in top)):
                top.append(f)
            if len(top) == 2:
                break
        nama[s] = ", ".join(CIRI[f][0] if z[f] > 0 else CIRI[f][1] for f in top).capitalize()
    return nama


def saran(X):
    """Saran umum dari kebiasaan yang diisi (bukan saran medis)."""
    r = X.iloc[0]
    s = []
    if r["fastfood_mgg"] >= 3: s.append("Kurangi fast food; usahakan kurang dari 2 kali per minggu.")
    if r["makan_luar_rumah_mgg"] >= 7: s.append("Lebih sering memasak sendiri supaya porsi dan bahan lebih terkontrol.")
    if r["persen_energi_gula"] > 25: s.append("Kurangi minuman manis dan camilan bergula.")
    if r["serat"] < 25: s.append("Tambah sayur, buah, dan biji-bijian utuh (target serat ±25–30 g/hari).")
    if r["menit_duduk_hari"] >= 480: s.append("Selingi duduk lama dengan berdiri atau berjalan setiap 30–60 menit.")
    if r["olahraga_berat"] != 1 and r["olahraga_sedang"] != 1:
        s.append("Mulai olahraga ringan–sedang, misalnya jalan cepat 30 menit, 5 hari per minggu.")
    return s or ["Pertahankan kebiasaan baik dan cek berat badan secara berkala."]


# ================================================================ tampilan
def batang(nilai, teks):
    """Batang horizontal berwarna, urut Normal -> Overweight -> Obesitas.
    nilai: dict kelas -> lebar (0–1); teks: dict kelas -> tulisan di kanan."""
    for k, v in nilai.items():
        st.markdown(f"<div style='display:flex;align-items:center;gap:10px;margin:4px 0'>"
                    f"<span style='width:95px'>{k}</span>"
                    f"<div style='flex:1;background:#e5e7eb;border-radius:6px;height:16px'>"
                    f"<div style='width:{v * 100:.1f}%;background:{WARNA[k]};height:16px;border-radius:6px'></div></div>"
                    f"<span style='width:70px;text-align:right'>{teks[k]}</span></div>", unsafe_allow_html=True)


CATATAN_YAKIN = {
    "Rendah": "Keyakinan model **rendah**: peluang kelas teratas di bawah 50% atau hampir sama dengan kelas lain. "
              "Hasil sebaiknya dipastikan dengan menimbang berat dan mengukur tinggi badan.",
    "Sedang": "Keyakinan model **sedang**. Tetap pastikan dengan menimbang berat dan mengukur tinggi badan.",
    "Tinggi": "Keyakinan model **cukup tinggi**, tetapi tetap bukan diagnosis.",
}


def tampil_satu(pk, latih, median):
    st.write("Nilai awal adalah nilai tengah (median) responden NHANES, jadi kalau tidak tahu angkanya, biarkan saja. "
             "Untuk pertanyaan Ya/Tidak, pilih **Tidak tahu** jika tidak yakin.")
    isian = {}
    with st.form("form"):
        st.subheader("1. Data diri")
        isian["umur"] = st.number_input(ANGKA["umur"][0], 20, 80, int(median["umur"]), 1)
        jk = st.radio("Jenis kelamin", ["Laki-laki", "Perempuan"], horizontal=True)
        isian["jenis_kelamin"] = 1 if jk == "Laki-laki" else 0

        def angka(kolom, wadah=st):
            label, lo, hi, step = ANGKA[kolom]
            isian[kolom] = wadah.number_input(label, min_value=float(lo), max_value=float(hi), step=float(step),
                                              value=float(round(median[kolom])), format="%.0f", help=BANTUAN.get(kolom))

        def ya_tidak(kolom, wadah=st):
            p = wadah.radio(YA_TIDAK[kolom], ["Ya", "Tidak", "Tidak tahu"], horizontal=True,
                            index=0 if median[kolom] >= 0.5 else 1, key=kolom, help=BANTUAN.get(kolom))
            isian[kolom] = {"Ya": 1, "Tidak": 0}.get(p)

        st.subheader("2. Asupan makan harian")
        st.info("Isian gizi (gram per hari) idealnya diisi dengan bantuan ahli gizi atau aplikasi pencatat makanan. "
                "Arahkan kursor ke ikon ⓘ untuk melihat contoh takaran.")
        k1, k2 = st.columns(2)
        for i, c in enumerate(["kalori", "protein", "karbo", "gula", "lemak", "serat", "air_putih"]):
            angka(c, k1 if i % 2 == 0 else k2)
        st.subheader("3. Kebiasaan makan")
        for c in ["makan_luar_rumah_mgg", "fastfood_mgg", "makanan_siapsaji_bln", "makanan_beku_bln"]:
            angka(c)
        st.subheader("4. Suplemen")
        ya_tidak("pakai_suplemen")
        angka("jumlah_suplemen")
        st.subheader("5. Aktivitas fisik")
        for c in ["aktivitas_berat_kerja", "aktivitas_sedang_kerja", "jalan_sepeda", "olahraga_berat", "olahraga_sedang"]:
            ya_tidak(c)
        angka("menit_duduk_hari")
        kirim = st.form_submit_button("Prediksi", type="primary", use_container_width=True)

    if not kirim:
        return
    pesan = peringatan(pd.Series(isian))
    if pesan:
        st.warning("**Perhatian:**\n" + "\n".join(f"- {m}" for m in pesan))

    X = siapkan_input(isian, pk["fitur"])
    kelas, peluang, seg = prediksi(X, pk)
    nama = nama_segmen(latih, pk["fitur_kmeans"])

    st.divider()
    st.subheader("Hasil")
    st.markdown(f"<div style='padding:16px;border-radius:10px;background:{WARNA[kelas]}1a;"
                f"border:2px solid {WARNA[kelas]}'><span style='font-size:15px'>Perkiraan tingkat obesitas</span><br>"
                f"<span style='font-size:30px;font-weight:700;color:{WARNA[kelas]}'>{kelas}</span>"
                f"<span style='font-size:15px'> (peluang {peluang[kelas]:.0%})</span></div>", unsafe_allow_html=True)
    st.markdown("**Peluang tiap kelas**")
    batang(peluang, {k: f"{p:.0%}" for k, p in peluang.items()})   # urutan Normal -> Overweight -> Obesitas
    yakin = keyakinan(peluang)
    (st.warning if yakin == "Rendah" else st.info)(CATATAN_YAKIN[yakin])
    with st.expander("Cara membaca hasil"):
        st.markdown("- Ketiga peluang dijumlahkan = 100%. Hasil akhir adalah kelas dengan peluang **tertinggi**.\n"
                    "- Contoh: Obesitas 44% artinya, dari 100 orang NHANES dengan kebiasaan mirip, model "
                    "memperkirakan sekitar 44 orang obesitas.\n"
                    "- Model sengaja dibuat lebih peka terhadap Obesitas (untuk skrining), sehingga orang dengan "
                    "berat normal juga bisa ditandai Obesitas. Umur dan aktivitas fisik paling memengaruhi hasil.")
    st.write("")
    st.markdown(f"**Segmen pola makan kamu: Segmen {seg + 1}** — {nama[seg]}")
    g = latih[latih["segmen"] == seg]
    c1, c2, c3 = st.columns(3)
    c1.metric("Anggota segmen", f"{len(g):,} orang")
    c2.metric("% obesitas di segmen", f"{g['obesitas_biner'].mean():.0%}")
    c3.metric("% obesitas semua responden", f"{latih['obesitas_biner'].mean():.0%}")
    st.markdown("**Saran umum**")
    for s in saran(X.fillna(median)):
        st.markdown(f"- {s}")
    with st.expander("Lihat data yang dipakai model"):
        st.dataframe(X.T.rename(columns={0: "nilai"}).round(1))


def tampil_csv(pk, latih, median):
    st.write("Untuk memprediksi **banyak orang sekaligus**. Unduh template, isi satu baris per orang, lalu unggah. "
             "Kolom Ya/Tidak diisi **1** (ya) atau **0** (tidak); `jenis_kelamin` 1 = laki-laki, 0 = perempuan. "
             "Kolom tambahan (mis. `nama`) akan ikut ditampilkan; jika ada kolom `label_asli` "
             "(Normal/Overweight/Obesitas), hasil prediksi akan dibandingkan dengannya.")
    contoh = pd.DataFrame([median[KOLOM_INPUT].round(0)] * 3).reset_index(drop=True)
    st.download_button("Unduh template CSV", contoh.to_csv(index=False).encode("utf-8"),
                       "template_skrining_obesitas.csv", "text/csv")
    berkas = st.file_uploader("Unggah file CSV", type="csv")
    if berkas is None:
        return
    data = baca_csv(berkas)
    if data is None:
        st.error("File tidak bisa dibaca sebagai CSV. Pastikan formatnya .csv (dipisah koma atau titik koma).")
        return
    error, pesan, bersih = periksa_csv(data)
    if error:
        st.error(error)
        return
    if pesan:
        st.warning("**Perhatian:**\n" + "\n".join(f"- {m}" for m in pesan))
    pred = prediksi_banyak(siapkan_data(bersih, pk["fitur"]), pk)
    pred["keyakinan"] = [keyakinan(dict(zip(pk["kelas"], r))) for r in pred[[f"peluang_{k}" for k in pk["kelas"]]].values]
    data = data.reset_index(drop=True).drop(columns=[c for c in pred.columns if c in data.columns])
    hasil = pd.concat([data, pred], axis=1)
    hasil.index = hasil.index + 1                       # nomor baris mulai dari 1
    st.success(f"{len(hasil)} baris berhasil diprediksi.")

    jml = hasil["prediksi"].value_counts().reindex(pk["kelas"], fill_value=0)
    kolom = st.columns(4)
    kolom[0].metric("Total baris", len(hasil))
    for i, k in enumerate(pk["kelas"]):
        kolom[i + 1].metric(k, f"{jml[k]} orang")
    st.markdown("**Jumlah prediksi per kelas**")
    batang({k: jml[k] / len(hasil) for k in pk["kelas"]}, {k: f"{jml[k]} ({jml[k] / len(hasil):.0%})" for k in pk["kelas"]})
    rendah = int((hasil["keyakinan"] == "Rendah").sum())
    if rendah:
        st.caption(f"{rendah} dari {len(hasil)} baris memiliki keyakinan model rendah; hasilnya perlu dipastikan "
                   "dengan pengukuran berat dan tinggi badan.")

    tambahan = [c for c in data.columns if c not in KOLOM_INPUT]       # mis. kolom nama/skenario/label_asli
    st.markdown("**Hasil per baris**")
    st.dataframe(hasil[tambahan + ["prediksi", "keyakinan", "segmen"] + [f"peluang_{k}" for k in pk["kelas"]]
                       + KOLOM_INPUT[:3]])

    if "label_asli" in hasil.columns:
        benar, tabel = evaluasi_label(hasil["label_asli"].astype(str).str.strip(), hasil["prediksi"], pk["kelas"])
        if benar is not None:
            st.markdown("**Perbandingan dengan label asli**")
            st.write(f"Prediksi yang sama dengan label asli: **{benar:.0%}**")
            st.dataframe(tabel)
    st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       "hasil_skrining_obesitas.csv", "text/csv")


def main():
    st.set_page_config(page_title="Prediksi Tingkat Obesitas", page_icon="🥗", layout="centered")
    pk, latih = st.cache_resource(muat_semua)()
    median = latih[pk["fitur"]].median()

    st.title("🥗 Prediksi Tingkat Obesitas")
    st.markdown("Skrining awal berdasarkan **pola makan, suplemen, dan aktivitas fisik**.")
    st.caption(f"Model: {pk['nama']} + K-Means ({pk['K']} segmen pola makan) · data NHANES 2017–2018")
    st.warning("Hasil ini hanya **skrining awal**, bukan diagnosis. Untuk kepastian, ukur berat & tinggi badan "
               "dan konsultasikan dengan tenaga kesehatan.")
    tab1, tab2 = st.tabs(["Isi form (1 orang)", "Unggah CSV (banyak orang)"])
    with tab1:
        tampil_satu(pk, latih, median)
    with tab2:
        tampil_csv(pk, latih, median)


if __name__ == "__main__":
    main()
