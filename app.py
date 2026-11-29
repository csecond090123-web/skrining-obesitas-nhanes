"""Prototype skrining tingkat obesitas (K-Means + XGBoost, NHANES 2017–2018).

Jalankan di laptop:  streamlit run app.py
File yang harus satu folder: app.py, fitur_cluster.py, model_obesitas.pkl,
nhanes_obesitas_clean.csv, pembagian_data.csv
"""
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
HALAMAN = [
    ("beranda", "🏠 Beranda"),
    ("form", "📝 Skrining 1 Orang"),
    ("csv", "📂 Unggah CSV (Banyak Orang)"),
    ("segmen", "📊 Profil Segmen Pola Makan"),
]

LANGKAH_FORM = [
    "1. Data diri",
    "2. Asupan makan harian",
    "3. Kebiasaan makan",
    "4. Suplemen",
    "5. Aktivitas fisik",
    "6. Hasil skrining",
]


def suntik_css():
    st.markdown("""
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1080px;
    }
    .hero-box {
        background: linear-gradient(135deg, #0f766e 0%, #0d9488 55%, #14b8a6 100%);
        color: #ffffff;
        padding: 1.75rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(15, 118, 110, 0.18);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.25;
        margin: 0 0 0.4rem 0;
    }
    .hero-sub {
        font-size: 0.96rem;
        opacity: 0.94;
        margin: 0;
    }
    .badge-slide {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.18);
        margin-bottom: 0.6rem;
    }
    .hasil-box {
        padding: 1.25rem 1.4rem;
        border-radius: 14px;
        margin-bottom: 0.6rem;
    }
    .bar-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 8px 0;
    }
    .bar-track {
        flex: 1;
        background: rgba(148, 163, 184, 0.25);
        border-radius: 999px;
        height: 16px;
        overflow: hidden;
    }
    .bar-fill {
        height: 16px;
        border-radius: 999px;
    }
    .slide-banner {
        background: linear-gradient(135deg, rgba(15, 118, 110, 0.12) 0%, rgba(20, 184, 166, 0.08) 100%);
        border-left: 4px solid #0d9488;
        padding: 0.85rem 1.1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .slide-kicker {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #0f766e;
        margin-bottom: 0.15rem;
    }
    .slide-heading {
        font-size: 1.25rem;
        font-weight: 700;
        margin: 0;
    }
    .slide-desc {
        font-size: 0.88rem;
        opacity: 0.82;
        margin: 0.2rem 0 0 0;
    }
    .slide-dots {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 8px;
        margin: 0.65rem 0 0.85rem 0;
    }
    .slide-dot {
        height: 9px;
        width: 9px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.45);
        display: inline-block;
    }
    .slide-dot.aktif {
        width: 28px;
        background: #0d9488;
    }
    </style>
    """, unsafe_allow_html=True)


def nilai_awal_isian(median):
    """Nilai awal 21 isian diambil dari median data latih (sama seperti versi awal)."""
    awal = {"umur": int(median["umur"]), "jenis_kelamin": 1}
    for c in ANGKA:
        if c != "umur":
            awal[c] = float(round(median[c]))
    for c in YA_TIDAK:
        if c != "jenis_kelamin":
            awal[c] = 1 if median[c] >= 0.5 else 0
    return awal


def inisialisasi_state(median):
    if "halaman" not in st.session_state:
        st.session_state["halaman"] = "beranda"
    if "langkah_form" not in st.session_state:
        st.session_state["langkah_form"] = 0
    if "isian_form" not in st.session_state:
        st.session_state["isian_form"] = nilai_awal_isian(median)


def simpan_input_aktif():
    """Menyalin nilai widget yang baru diubah ke isian_form sebelum pindah slide/halaman."""
    if "isian_form" not in st.session_state:
        return
    isian = st.session_state["isian_form"]
    if "inp_umur" in st.session_state:
        isian["umur"] = st.session_state["inp_umur"]
    if "inp_jenis_kelamin" in st.session_state:
        isian["jenis_kelamin"] = 1 if st.session_state["inp_jenis_kelamin"] == "Laki-laki" else 0
    for c in ANGKA:
        if c != "umur" and f"inp_{c}" in st.session_state:
            isian[c] = st.session_state[f"inp_{c}"]
    for c in YA_TIDAK:
        if c != "jenis_kelamin" and f"inp_{c}" in st.session_state:
            isian[c] = {"Ya": 1, "Tidak": 0}.get(st.session_state[f"inp_{c}"])


def pindah_halaman(kode):
    simpan_input_aktif()
    st.session_state["halaman"] = kode


def pindah_langkah(langkah):
    simpan_input_aktif()
    st.session_state["langkah_form"] = langkah


def reset_form(median):
    st.session_state["isian_form"] = nilai_awal_isian(median)
    for k in list(st.session_state.keys()):
        if k.startswith("inp_"):
            del st.session_state[k]
    st.session_state["langkah_form"] = 0


def keyakinan(peluang):
    """Mengelompokkan tingkat keyakinan model: Rendah, Sedang, atau Tinggi."""
    urut = sorted(peluang.values(), reverse=True)
    maks = urut[0]
    selisih = urut[0] - urut[1] if len(urut) > 1 else urut[0]
    if maks < 0.50 or selisih < 0.10:
        return "Rendah"
    if maks >= 0.60:
        return "Tinggi"
    return "Sedang"


def evaluasi_label(label_asli, prediksi_col, kelas):
    """Menghitung persentase prediksi benar dan tabel silang terhadap label_asli."""
    asli = label_asli.astype(str).str.strip()
    valid = asli.isin(kelas)
    if not valid.any():
        return None, None
    asli_v = asli[valid]
    pred_v = prediksi_col[valid]
    benar = (asli_v == pred_v).mean() * 100
    tabel = pd.crosstab(asli_v, pred_v, rownames=["Label asli"], colnames=["Prediksi"]).reindex(
        index=kelas, columns=kelas, fill_value=0
    )
    return benar, tabel


def batang(nilai, teks, kelas=("Normal", "Overweight", "Obesitas")):
    """Menampilkan batang horizontal HTML berwarna sesuai WARNA."""
    html = ""
    for k in kelas:
        if k not in nilai:
            continue
        p = max(0.0, min(100.0, float(nilai[k]) * 100))
        lbl = teks.get(k, f"{p:.0f}%")
        html += (
            f"<div class='bar-wrap'>"
            f"<span style='width:95px;font-weight:600'>{k}</span>"
            f"<div class='bar-track'>"
            f"<div class='bar-fill' style='width:{p:.1f}%;background:{WARNA[k]}'></div></div>"
            f"<span style='width:95px;text-align:right;font-weight:600'>{lbl}</span></div>"
        )
    st.markdown(html, unsafe_allow_html=True)


def jelaskan_peluang(peluang, kelas):
    """Mengubah peluang dict menjadi kalimat ringkas berbasis pola responden NHANES."""
    persen = [round(peluang[k] * 100) for k in kelas]
    selisih = 100 - sum(persen)
    if selisih != 0:
        idx_maks = max(range(len(kelas)), key=lambda i: peluang[kelas[i]])
        persen[idx_maks] += selisih
    rincian = ", ".join(f"{p}% {k}" for k, p in zip(kelas, persen))
    return f"Berdasarkan pola dari 3.546 responden NHANES, peluang profilmu: sekitar {rincian}."


def tampil_beranda(pk, latih):
    st.markdown(
        f"<div class='hero-box'>"
        f"<div class='badge-slide'>Model: {pk['nama']} + K-Means ({pk['K']} segmen) · NHANES 2017–2018</div>"
        f"<div class='hero-title'>🥗 Prediksi Tingkat Obesitas</div>"
        f"<p class='hero-sub'>Skrining awal berdasarkan pola makan, suplemen, dan aktivitas fisik.</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.warning("Hasil ini hanya **skrining awal**, bukan diagnosis. Untuk kepastian, ukur berat & tinggi badan "
               "dan konsultasikan dengan tenaga kesehatan.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Responden data latih", f"{len(latih):,} orang")
    m2.metric("Isian pengguna", f"{len(KOLOM_INPUT)} kolom")
    m3.metric("Fitur model", f"{len(pk['fitur'])} fitur")
    m4.metric("Segmen pola makan", f"{pk['K']} segmen")

    st.subheader("Pilih halaman skrining")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("### 📝 Skrining 1 Orang")
            st.write("Isi form bertahap dalam 5 slide singkat (data diri, asupan makan, kebiasaan makan, suplemen, aktivitas fisik) untuk melihat hasil prediksi dan saran.")
            st.button("Mulai Skrining 1 Orang", type="primary", width="stretch",
                      on_click=pindah_halaman, args=("form",))
    with c2:
        with st.container(border=True):
            st.markdown("### 📂 Unggah CSV")
            st.write("Untuk memprediksi **banyak orang sekaligus**. Unduh template, isi satu baris per orang, lalu unggah dan unduh hasilnya.")
            st.button("Buka Mode Unggah CSV", width="stretch",
                      on_click=pindah_halaman, args=("csv",))
    with c3:
        with st.container(border=True):
            st.markdown("### 📊 Profil Segmen")
            st.write(f"Lihat ringkasan {pk['K']} segmen pola makan dari responden data latih NHANES beserta proporsi obesitas di tiap segmen.")
            st.button("Lihat Profil Segmen", width="stretch",
                      on_click=pindah_halaman, args=("segmen",))

    with st.container(border=True):
        st.markdown("**Sebaran kelas pada data latih NHANES**")
        prop = latih["tingkat_obesitas"].value_counts(normalize=True).reindex(pk["kelas"], fill_value=0)
        batang(prop.to_dict(), {k: f"{prop[k]:.0%}" for k in pk["kelas"]}, kelas=pk["kelas"])


def tampil_satu(pk, latih, median):
    isian = st.session_state["isian_form"]
    langkah = st.session_state["langkah_form"]

    st.header("📝 Skrining 1 Orang")
    st.write("Nilai awal adalah nilai tengah (median) responden NHANES, jadi kalau tidak tahu angkanya, biarkan saja. "
             "Untuk pertanyaan Ya/Tidak, pilih **Tidak tahu** jika tidak yakin.")

    # Bar navigasi langkah (slide) di bagian atas
    st.progress((langkah + 1) / len(LANGKAH_FORM), text=f"Slide {langkah + 1} dari {len(LANGKAH_FORM)}: {LANGKAH_FORM[langkah]}")
    cols_step = st.columns(len(LANGKAH_FORM))
    for idx, label in enumerate(LANGKAH_FORM):
        cols_step[idx].button(
            label,
            key=f"step_nav_{idx}",
            type="primary" if idx == langkah else "secondary",
            width="stretch",
            on_click=pindah_langkah,
            args=(idx,),
        )

    def angka(kolom, wadah=st):
        label, lo, hi, step = ANGKA[kolom]
        k = f"inp_{kolom}"
        if k not in st.session_state:
            st.session_state[k] = float(isian[kolom])
        val = wadah.number_input(
            label, min_value=float(lo), max_value=float(hi), step=float(step),
            format="%.0f", help=BANTUAN.get(kolom), key=k,
        )
        isian[kolom] = val

    def ya_tidak(kolom, wadah=st):
        k = f"inp_{kolom}"
        if k not in st.session_state:
            cur = isian[kolom]
            st.session_state[k] = "Ya" if cur == 1 else ("Tidak" if cur == 0 else "Tidak tahu")
        p = wadah.radio(YA_TIDAK[kolom], ["Ya", "Tidak", "Tidak tahu"], horizontal=True,
                        help=BANTUAN.get(kolom), key=k)
        isian[kolom] = {"Ya": 1, "Tidak": 0}.get(p)

    # ---- Area Slide dengan navigasi kiri & kanan ----
    info_slide = [
        ("👤 1. Data diri", "Usia dan jenis kelamin responden."),
        ("🍽️ 2. Asupan makan harian", "Perkiraan energi dan zat gizi harian (gram/hari)."),
        ("🍔 3. Kebiasaan makan", "Frekuensi makan di luar, fast food, siap saji, dan makanan beku."),
        ("💊 4. Suplemen", "Penggunaan vitamin, mineral, herbal, atau suplemen lain dalam 30 hari terakhir."),
        ("🏃 5. Aktivitas fisik", "Aktivitas kerja, berjalan/bersepeda, olahraga, dan lama duduk harian."),
        ("🎯 6. Hasil skrining", "Perkiraan kelas obesitas, tingkat keyakinan model, segmen pola makan, dan saran."),
    ]
    judul_slide, ket_slide = info_slide[langkah]

    col_kiri_nav, col_kartu, col_kanan_nav = st.columns([0.65, 8.7, 0.65], vertical_alignment="center")
    col_kiri_nav.button(
        "◀",
        key="slide_prev_side",
        help="Slide sebelumnya",
        disabled=(langkah == 0),
        width="stretch",
        on_click=pindah_langkah,
        args=(max(0, langkah - 1),),
    )
    col_kanan_nav.button(
        "▶",
        key="slide_next_side",
        type="primary",
        help="Slide berikutnya" if langkah < 5 else "Sudah di slide terakhir",
        disabled=(langkah == 5),
        width="stretch",
        on_click=pindah_langkah,
        args=(min(5, langkah + 1),),
    )

    with col_kartu:
        with st.container(border=True):
            st.markdown(
                f"<div class='slide-banner'>"
                f"<div class='slide-kicker'>Slide {langkah + 1} dari {len(LANGKAH_FORM)}</div>"
                f"<div class='slide-heading'>{judul_slide}</div>"
                f"<p class='slide-desc'>{ket_slide}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if langkah == 0:
                c1, c2 = st.columns(2)
                if "inp_umur" not in st.session_state:
                    st.session_state["inp_umur"] = int(isian["umur"])
                isian["umur"] = c1.number_input(ANGKA["umur"][0], 20, 80, step=1, key="inp_umur")
                if "inp_jenis_kelamin" not in st.session_state:
                    st.session_state["inp_jenis_kelamin"] = "Laki-laki" if isian["jenis_kelamin"] == 1 else "Perempuan"
                jk = c2.radio("Jenis kelamin", ["Laki-laki", "Perempuan"], horizontal=True, key="inp_jenis_kelamin")
                isian["jenis_kelamin"] = 1 if jk == "Laki-laki" else 0

            elif langkah == 1:
                st.info("Isian gizi (gram per hari) idealnya diisi dengan bantuan ahli gizi atau aplikasi pencatat makanan. "
                        "Arahkan kursor ke ikon ⓘ untuk melihat contoh takaran.")
                k1, k2 = st.columns(2)
                for i, c in enumerate(["kalori", "protein", "karbo", "gula", "lemak", "serat", "air_putih"]):
                    angka(c, k1 if i % 2 == 0 else k2)

            elif langkah == 2:
                k1, k2 = st.columns(2)
                for i, c in enumerate(["makan_luar_rumah_mgg", "fastfood_mgg", "makanan_siapsaji_bln", "makanan_beku_bln"]):
                    angka(c, k1 if i % 2 == 0 else k2)

            elif langkah == 3:
                k1, k2 = st.columns(2)
                ya_tidak("pakai_suplemen", k1)
                angka("jumlah_suplemen", k2)

            elif langkah == 4:
                k1, k2 = st.columns(2)
                for i, c in enumerate(["aktivitas_berat_kerja", "aktivitas_sedang_kerja", "jalan_sepeda", "olahraga_berat", "olahraga_sedang"]):
                    ya_tidak(c, k1 if i % 2 == 0 else k2)
                angka("menit_duduk_hari", k2)

            else:
                pesan = peringatan(pd.Series(isian))
                if pesan:
                    st.warning("**Perhatian:**\n" + "\n".join(f"- {m}" for m in pesan))

                X = siapkan_input(isian, pk["fitur"])
                kelas, peluang, seg = prediksi(X, pk)
                nama = nama_segmen(latih, pk["fitur_kmeans"])

                col_kiri, col_kanan = st.columns([1, 1.2])
                with col_kiri:
                    st.markdown(
                        f"<div class='hasil-box' style='background:{WARNA[kelas]}1a;border:2px solid {WARNA[kelas]}'>"
                        f"<span style='font-size:15px'>Perkiraan tingkat obesitas</span><br>"
                        f"<span style='font-size:32px;font-weight:800;color:{WARNA[kelas]}'>{kelas}</span>"
                        f"<span style='font-size:15px'> (peluang {peluang[kelas]:.0%})</span></div>",
                        unsafe_allow_html=True,
                    )
                with col_kanan:
                    with st.container(border=True):
                        st.markdown("**Peluang tiap kelas**")
                        batang(peluang, {k: f"{peluang[k]:.0%}" for k in pk["kelas"]}, kelas=pk["kelas"])
                        st.caption(jelaskan_peluang(peluang, pk["kelas"]))

                kyk = keyakinan(peluang)
                if kyk == "Rendah":
                    st.warning("Keyakinan model rendah: peluang kelas teratas di bawah 50% atau hampir sama dengan kelas lain. "
                               "Hasil sebaiknya dipastikan dengan menimbang berat dan mengukur tinggi badan.")
                elif kyk == "Sedang":
                    st.info("Keyakinan model sedang. Tetap pastikan dengan menimbang berat dan mengukur tinggi badan.")
                else:
                    st.info("Keyakinan model cukup tinggi, tetapi tetap bukan diagnosis.")

                with st.expander("Cara membaca hasil"):
                    st.markdown(
                        "1. Ketiga peluang dijumlahkan = 100%, dan hasil akhir adalah kelas dengan peluang tertinggi.\n"
                        "2. Contoh: Obesitas 44% artinya dari 100 orang NHANES dengan kebiasaan mirip, sekitar 44 orang obesitas.\n"
                        "3. Model sengaja lebih peka terhadap Obesitas untuk skrining, sehingga orang berberat normal juga bisa "
                        "ditandai Obesitas; umur dan aktivitas fisik paling memengaruhi hasil."
                    )

                with st.container(border=True):
                    st.markdown(f"**Segmen pola makan kamu: Segmen {seg + 1}** — {nama[seg]}")
                    g = latih[latih["segmen"] == seg]
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Anggota segmen", f"{len(g):,} orang")
                    c2.metric("% obesitas di segmen", f"{g['obesitas_biner'].mean():.0%}")
                    c3.metric("% obesitas semua responden", f"{latih['obesitas_biner'].mean():.0%}")

                with st.container(border=True):
                    st.markdown("**Saran umum**")
                    for s in saran(X.fillna(median)):
                        st.markdown(f"- {s}")

                with st.expander("Lihat data yang dipakai model"):
                    st.dataframe(X.T.rename(columns={0: "nilai"}).round(1), width="stretch")

    # Indikator titik slide di bawah kartu
    dots = "".join(
        f"<span class='slide-dot {'aktif' if i == langkah else ''}'></span>"
        for i in range(len(LANGKAH_FORM))
    )
    st.markdown(f"<div class='slide-dots'>{dots}</div>", unsafe_allow_html=True)

    # Tombol aksi cepat di bawah indikator slide
    if langkah < 5:
        nav1, nav2, nav3, nav4 = st.columns([1.2, 1.3, 1.3, 1.4])
        nav1.button("⬅️ Sebelumnya", disabled=(langkah == 0), width="stretch",
                    on_click=pindah_langkah, args=(max(0, langkah - 1),))
        nav2.button("↺ Reset ke Nilai Tengah", width="stretch",
                    on_click=reset_form, args=(median,))
        if langkah < 4:
            nav3.button("Selanjutnya ➡️", type="primary", width="stretch",
                        on_click=pindah_langkah, args=(langkah + 1,))
            nav4.button("⚡ Langsung Prediksi", width="stretch",
                        on_click=pindah_langkah, args=(5,))
        else:
            nav3.button("Prediksi", type="primary", width="stretch",
                        on_click=pindah_langkah, args=(5,))
            nav4.empty()
    else:
        b1, b2 = st.columns(2)
        b1.button("⬅️ Ubah Isian", width="stretch", on_click=pindah_langkah, args=(4,))
        b2.button("🔄 Skrining Baru (Reset)", type="primary", width="stretch", on_click=reset_form, args=(median,))


def tampil_csv(pk, latih, median):
    st.header("📂 Unggah CSV (Banyak Orang)")
    st.write("Untuk memprediksi **banyak orang sekaligus**. Unduh template, isi satu baris per orang, lalu unggah. "
             "Kolom Ya/Tidak diisi **1** (ya) atau **0** (tidak); `jenis_kelamin` 1 = laki-laki, 0 = perempuan. "
             "Kolom tambahan (mis. nama) akan ikut ditampilkan; jika ada kolom `label_asli` "
             "(Normal/Overweight/Obesitas), hasil prediksi akan dibandingkan dengannya.")

    k1, k2 = st.columns(2)
    with k1:
        with st.container(border=True):
            st.markdown("**Langkah 1 · Unduh Template**")
            contoh = pd.DataFrame([median[KOLOM_INPUT].round(0)] * 3).reset_index(drop=True)
            st.download_button("Unduh template CSV", contoh.to_csv(index=False).encode("utf-8"),
                               "template_skrining_obesitas.csv", "text/csv", width="stretch")
    with k2:
        with st.container(border=True):
            st.markdown("**Langkah 2 · Unggah File CSV**")
            berkas = st.file_uploader("Unggah file CSV", type="csv", label_visibility="collapsed")

    if berkas is None:
        return
    try:
        data = pd.read_csv(berkas)
    except Exception:
        st.error("File tidak bisa dibaca sebagai CSV. Pastikan formatnya .csv (dipisah koma).")
        return
    error, pesan, bersih = periksa_csv(data)
    if error:
        st.error(error)
        return
    if pesan:
        st.warning("**Perhatian:**\n" + "\n".join(f"- {m}" for m in pesan))

    kolom_hasil = ["prediksi", "keyakinan", "segmen"] + [f"peluang_{k}" for k in pk["kelas"]]
    data_bersih_kolom = data.drop(columns=[c for c in kolom_hasil if c in data.columns])
    pred_df = prediksi_banyak(siapkan_data(bersih, pk["fitur"]), pk)
    pred_df["keyakinan"] = [
        keyakinan({k: row[f"peluang_{k}"] for k in pk["kelas"]})
        for _, row in pred_df.iterrows()
    ]
    hasil = pd.concat([data_bersih_kolom.reset_index(drop=True), pred_df], axis=1)
    hasil.index = range(1, len(hasil) + 1)
    st.success(f"{len(hasil)} baris berhasil diprediksi.")

    jml = hasil["prediksi"].value_counts().reindex(pk["kelas"], fill_value=0)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total baris", f"{len(hasil)} orang")
    m2.metric("Normal", f"{int(jml['Normal'])} orang")
    m3.metric("Overweight", f"{int(jml['Overweight'])} orang")
    m4.metric("Obesitas", f"{int(jml['Obesitas'])} orang")

    prop = (jml / len(hasil)).to_dict()
    teks_bar = {k: f"{int(jml[k])} ({jml[k] / len(hasil) * 100:.0f}%)" for k in pk["kelas"]}
    batang(prop, teks_bar, kelas=pk["kelas"])

    n_rendah = int((hasil["keyakinan"] == "Rendah").sum())
    if n_rendah > 0:
        st.caption(f"{n_rendah} dari {len(hasil)} baris memiliki keyakinan model rendah; "
                   "hasilnya perlu dipastikan dengan pengukuran berat dan tinggi badan.")

    kolom_tambahan = [c for c in data_bersih_kolom.columns if c not in KOLOM_INPUT]
    kolom_tampil = (
        kolom_tambahan
        + ["prediksi", "keyakinan", "segmen"]
        + [f"peluang_{k}" for k in pk["kelas"]]
        + ["umur", "kalori", "protein"]
    )
    st.markdown("**Hasil per baris**")
    st.dataframe(hasil[kolom_tampil], width="stretch")

    if "label_asli" in hasil.columns:
        benar, tabel = evaluasi_label(hasil["label_asli"], hasil["prediksi"], pk["kelas"])
        if benar is not None:
            st.markdown("**Perbandingan dengan `label_asli`**")
            st.metric("Prediksi sesuai label_asli", f"{benar:.1f}%")
            st.caption("Baris = label_asli, Kolom = hasil prediksi model")
            st.dataframe(tabel, width="stretch")

    st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       "hasil_skrining_obesitas.csv", "text/csv", type="primary")


def tampil_segmen(pk, latih):
    st.header("📊 Profil Segmen Pola Makan")
    st.write(f"Ringkasan **{pk['K']} segmen pola makan** hasil K-Means pada data latih NHANES 2017–2018 ({len(latih):,} responden).")

    nama = nama_segmen(latih, pk["fitur_kmeans"])
    rata_obes = latih["obesitas_biner"].mean() * 100

    baris = []
    for s in sorted(nama):
        g = latih[latih["segmen"] == s]
        baris.append({
            "Segmen": f"Segmen {s + 1}",
            "Ciri utama": nama[s],
            "Jumlah anggota": len(g),
            "% Obesitas": round(g["obesitas_biner"].mean() * 100, 1),
            "Rata-rata energi (kkal)": round(g["kalori"].mean(), 0),
            "Rata-rata serat (g)": round(g["serat"].mean(), 1),
            "Fast food (/mgg)": round(g["fastfood_mgg"].mean(), 1),
        })
    df_seg = pd.DataFrame(baris)

    c1, c2 = st.columns([1.15, 1])
    with c1:
        with st.container(border=True):
            st.markdown(f"**Proporsi obesitas per segmen** (rata-rata semua responden: {rata_obes:.1f}%)")
            st.bar_chart(df_seg.set_index("Segmen")["% Obesitas"])
    with c2:
        with st.container(border=True):
            st.markdown("**Daftar segmen pola makan**")
            for r in baris:
                st.markdown(f"- **{r['Segmen']}** ({r['Jumlah anggota']:,} orang · {r['% Obesitas']:.0f}% obesitas): {r['Ciri utama']}")

    st.dataframe(df_seg, width="stretch", hide_index=True)


def main():
    st.set_page_config(page_title="Prediksi Tingkat Obesitas", page_icon="🥗", layout="wide",
                       initial_sidebar_state="expanded")
    suntik_css()
    pk, latih = st.cache_resource(muat_semua)()
    median = latih[pk["fitur"]].median()
    inisialisasi_state(median)

    with st.sidebar:
        st.title("🥗 Prediksi Tingkat Obesitas")
        st.caption(f"Model: {pk['nama']} + K-Means ({pk['K']} segmen)")
        st.divider()
        for kode, label in HALAMAN:
            st.button(
                label,
                key=f"nav_{kode}",
                type="primary" if st.session_state["halaman"] == kode else "secondary",
                width="stretch",
                on_click=pindah_halaman,
                args=(kode,),
            )
        st.divider()
        st.info("Hasil aplikasi ini hanya **skrining awal**, bukan pengganti diagnosis tenaga kesehatan.")

    hal = st.session_state["halaman"]
    if hal == "beranda":
        tampil_beranda(pk, latih)
    elif hal == "form":
        tampil_satu(pk, latih, median)
    elif hal == "csv":
        tampil_csv(pk, latih, median)
    else:
        tampil_segmen(pk, latih)


if __name__ == "__main__":
    main()
