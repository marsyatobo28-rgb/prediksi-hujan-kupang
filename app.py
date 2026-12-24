"""
Aplikasi Prediksi Hari Hujan Kota Kupang
Proyek Data Mining (CRISP-DM, Pertemuan 13 – Deployment)
Alexandria Helouisha Tobo (248111076) – Teknologi Informasi, Universitas Citra Bangsa

Menjalankan di komputer sendiri:
    pip install -r requirements.txt
    streamlit run app.py
"""
import datetime as dt
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

import fitur as F

st.set_page_config(page_title="Prediksi Hujan Kupang", page_icon="🌧️", layout="centered")

MATA_ANGIN = ["Utara", "Timur Laut", "Timur", "Tenggara", "Selatan", "Barat Daya", "Barat", "Barat Laut"]


BULAN_ID = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September",
            "Oktober", "November", "Desember"]


def tgl_id(t):
    t = pd.Timestamp(t)
    return f"{t.day} {BULAN_ID[t.month - 1]} {t.year}"


def tgl_pendek(t):
    t = pd.Timestamp(t)
    return f"{t.day} {BULAN_ID[t.month - 1][:3]}"


def hari_ini_kupang():
    """Tanggal sekarang menurut waktu Kupang (WITA)."""
    return dt.datetime.now(ZoneInfo("Asia/Makassar")).date()


st.markdown("""<style>
.stApp{background:linear-gradient(180deg,#E3F1FC 0,#F7FBFF 420px)}
.langit{border-radius:22px;padding:26px 28px;margin-bottom:14px;color:#fff;position:relative;overflow:hidden}
.langit *{color:#fff!important;position:relative}
.kepala{background:linear-gradient(135deg,#0B3558,#1F74C4)}
.kepala .judul{font-size:2rem;font-weight:800;line-height:1.2}
.hujan{background:linear-gradient(160deg,#0B2F52,#2C5F8E)}
.awan{background:linear-gradient(160deg,#47657F,#6F8EA8)}
.cerah{background:linear-gradient(160deg,#0E6FB8,#2A93D5)}
.hujan:before,.kepala:before{content:"";position:absolute;inset:0;opacity:.18;
background:repeating-linear-gradient(105deg,transparent 0 17px,#fff 17px 18px,transparent 18px 31px)}
.baris{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
.angka{font-size:4.2rem;font-weight:800;line-height:1}
.ikon{font-size:5rem;line-height:1}
.saran{background:#fff;border-left:6px solid #1F74C4;border-radius:10px;padding:12px 16px;margin-bottom:14px;color:#123}
[data-testid="stForm"],[data-testid="stExpander"]{background:#fff;border:1px solid #C9DFF2;border-radius:16px}
.stFormSubmitButton button,.stButton button{width:100%;border-radius:12px;background:#1F74C4;border-color:#1F74C4;color:#fff}
</style>""", unsafe_allow_html=True)


def arah(derajat):
    return MATA_ANGIN[int(((derajat % 360) + 22.5) // 45) % 8]


# ---------------------------------------------------------------------------
# Data dan model (dimuat sekali, lalu disimpan di cache)
# ---------------------------------------------------------------------------
@st.cache_data
def muat_data():
    return F.siapkan(pd.read_csv("data/kupang_bersih_2016_2025.csv"))


@st.cache_resource(show_spinner="Menyiapkan model Random Forest ...")
def muat_model():
    try:
        paket = joblib.load("models/model_rf_final.joblib")
        if list(paket["fitur"]) != F.FITUR_RF:
            raise ValueError("daftar fitur di file model tidak sesuai")
        return paket["model"], "file model hasil Pertemuan 11"
    except Exception as e:  # versi scikit-learn berbeda, file hilang, dll. -> latih ulang dengan parameter P11
        f = F.buat_fitur(muat_data())
        latih = f[f["tanggal"].dt.year <= 2023].dropna(subset=F.FITUR_RF)
        model = RandomForestClassifier(random_state=42, n_jobs=-1, **F.PARAM_RF)
        model.fit(latih[F.FITUR_RF], latih["hujan_besok"])
        return model, f"dilatih ulang dari data 2016–2023 dengan parameter P11 ({type(e).__name__})"


@st.cache_data(ttl=3600, show_spinner="Mengambil data terbaru dari NASA POWER ...")
def data_terbaru(hari_ini):
    return F.ambil_nasa_power(hari_ini - dt.timedelta(days=40), hari_ini)


@st.cache_data(ttl=6 * 3600, show_spinner="Mengambil data 2026 dari NASA POWER ...")
def data_setelah_2025(hari_ini):
    """Data cuaca 2026 (beserta 12 hari terakhir 2025 sebagai riwayat) langsung dari NASA POWER."""
    return F.ambil_nasa_power(dt.date(2025, 12, 20), hari_ini)


def tambah_target(d):
    """Menghitung hujan_besok = curah hujan hari berikutnya >= 1 mm (kosong jika hari berikutnya belum ada)."""
    d = d.sort_values("tanggal").reset_index(drop=True)
    esok = d["curah_hujan"].shift(-1)
    ada = ((d["tanggal"].shift(-1) - d["tanggal"]) == pd.Timedelta(days=1)) & esok.notna()
    d["hujan_besok"] = np.where(ada, (esok >= F.AMBANG_HUJAN_MM).astype(float), np.nan)
    return d


data = muat_data()
model, sumber_model = muat_model()
AKHIR_DATASET = data["tanggal"].max().date()


def prediksi(baris):
    return model.predict_proba(baris[F.FITUR_RF])[:, 1]


# ---------------------------------------------------------------------------
# Tampilan hasil
# ---------------------------------------------------------------------------
def tampilkan_hasil(riwayat, peluang, aktual=None, hujan_esok_mm=None, sebutan=None):
    hari = riwayat.iloc[-1]
    tgl = hari["tanggal"].date()
    tingkat, jenis, saran = F.tingkat_peluang(peluang)
    label = "HUJAN" if peluang >= F.AMBANG else "TIDAK HUJAN"

    if sebutan == "hari ini":
        saran = saran.replace("besok pagi", "pagi ini").replace("besok", "hari ini")
    langit, ikon = {"TINGGI": ("hujan", "🌧️"), "SEDANG": ("awan", "⛅"), "RENDAH": ("cerah", "☀️")}[tingkat]
    awalan = f"{sebutan.capitalize()}, " if sebutan else ""
    st.markdown(
        f'<div class="langit {langit}"><div>{awalan}{tgl_id(hari["tanggal"] + pd.Timedelta(days=1))}</div>'
        f'<div class="baris"><div><div class="angka">{peluang:.0%}</div><div>peluang hujan</div></div>'
        f'<div class="ikon">{ikon}</div></div>'
        f'<div style="font-size:1.5rem;font-weight:700">{label.capitalize()}</div>'
        f'<div>Peluang {tingkat.lower()}, dihitung dari cuaca {tgl_id(tgl)} dan 6 hari sebelumnya</div></div>'
        f'<div class="saran"><b>Saran:</b> {saran}</div>', unsafe_allow_html=True)

    if aktual is not None:
        benar = (peluang >= F.AMBANG) == bool(aktual)
        mm = "" if hujan_esok_mm is None or np.isnan(hujan_esok_mm) else f" ({hujan_esok_mm:.1f} mm)"
        kejadian = ("HUJAN" if aktual else "TIDAK HUJAN") + mm
        naif = "HUJAN" if hari["hujan_hari_ini"] == 1 else "TIDAK HUJAN"
        (st.success if benar else st.error)(
            f"**Kejadian sebenarnya:** {kejadian} → prediksi model **{'BENAR' if benar else 'SALAH'}**. "
            f"Sebagai pembanding, baseline naif (besok = hari ini) menebak **{naif}**.")

    with st.expander("Lihat kondisi cuaca yang dipakai model"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Hujan hari ini", f"{hari['curah_hujan']:.1f} mm")
        c1.metric("Total hujan 7 hari", f"{np.expm1(hari['hujan_7hari_log']):.1f} mm")
        c2.metric("Kelembapan", f"{hari['kelembapan']:.0f}%", f"{hari['perubahan_kelembapan']:+.1f} dari kemarin")
        c2.metric("Tutupan awan", f"{hari['tutupan_awan']:.0f}%", f"{hari['perubahan_awan']:+.1f} dari kemarin")
        c3.metric("Tekanan udara", f"{hari['tekanan_udara']:.2f} kPa", f"{hari['perubahan_tekanan']:+.2f} dari kemarin")
        c3.metric("Angin", f"{hari['kecepatan_angin']:.1f} m/s", f"dari {arah(hari['arah_angin'])}", delta_color="off")
        g = riwayat.tail(7)[["tanggal", "curah_hujan"]].copy()
        g["hari"] = g["tanggal"].map(tgl_pendek)
        dasar = alt.Chart(g[["hari", "curah_hujan"]]).encode(
            x=alt.X("hari:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("curah_hujan:Q", title="mm"))
        batang = dasar.mark_bar(color="#1F74C4", cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        nilai = dasar.mark_text(dy=-8, color="#0B3558").encode(text=alt.Text("curah_hujan:Q", format=".1f"))
        batas = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color="#E08A00", strokeDash=[6, 4]).encode(y="y:Q")
        st.markdown("**Curah hujan 7 hari terakhir**")
        st.altair_chart(batang + nilai + batas, width="stretch")
        st.caption("Garis oranye adalah batas hari hujan (1 mm).")


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------
st.markdown('<div class="langit kepala"><div class="judul">🌧️ Prediksi hari hujan Kota Kupang</div>'
            '<div>Lihat peluang hujan untuk membantu merencanakan tanam, pupuk, dan siram.</div></div>',
            unsafe_allow_html=True)

tab_prediksi, tab_kinerja, tab_tentang = st.tabs(["Prediksi", "Kinerja model", "Tentang"])

with tab_prediksi:
    mode = st.radio("Sumber data cuaca", ["Tanggal historis", "Data terbaru (NASA POWER)", "Upload CSV", "Form manual"],
                    horizontal=True)

    # ---------------- 1. Tanggal historis ----------------
    if mode == "Tanggal historis":
        st.write("Pilih tanggal mulai 2016 sampai sekarang. Model memprediksi hujan **esok harinya**, lalu "
                 "hasilnya dibandingkan dengan kejadian sebenarnya.")
        st.caption("Tanggal 2016–2025 memakai dataset proyek. Tanggal **2026** diambil langsung dari NASA POWER "
                   "saat dipilih (data NASA biasanya terlambat beberapa hari).")
        hari_ini = hari_ini_kupang()
        tgl = st.date_input("Tanggal", value=dt.date(2024, 11, 28), min_value=dt.date(2016, 1, 7),
                            max_value=hari_ini - dt.timedelta(days=1), format="DD/MM/YYYY")
        sumber = data
        if tgl > AKHIR_DATASET:
            try:
                baru = data_setelah_2025(hari_ini)
                baru = baru[baru["tanggal"].dt.date > AKHIR_DATASET]
                sumber = tambah_target(pd.concat([data[["tanggal", "bulan"] + F.KOLOM_CUACA], baru],
                                                 ignore_index=True))
            except Exception as e:
                st.error(f"Gagal mengambil data 2026 dari NASA POWER ({type(e).__name__}). Coba lagi beberapa saat, "
                         "atau pilih tanggal 2016–2025.")
                sumber = None
        siap = F.baris_siap_prediksi(sumber) if sumber is not None else None
        baris = siap[siap["tanggal"].dt.date == tgl] if siap is not None else None
        if siap is None:
            pass
        elif baris.empty:
            if tgl > AKHIR_DATASET and not siap.empty:
                st.warning(f"Data NASA POWER untuk {tgl_id(tgl)} belum tersedia atau belum lengkap. "
                           f"Tanggal terakhir yang bisa diprediksi: **{tgl_id(siap['tanggal'].max())}**.")
            else:
                st.warning("Data untuk tanggal ini belum lengkap (butuh 7 hari riwayat).")
        else:
            if tgl.year <= 2023:
                st.info("Tanggal ini termasuk **data latih** (2016–2023), jadi model sudah pernah melihatnya. "
                        "Untuk menguji secara adil, pilih tanggal tahun **2024** ke atas.")
            elif tgl > AKHIR_DATASET:
                st.info("Data tanggal ini **baru diambil dari NASA POWER** dan sama sekali tidak dipakai saat "
                        "membangun model – ini pengujian paling jujur.")
            riwayat = siap[siap["tanggal"] <= baris["tanggal"].iloc[0]].tail(7)
            esok = sumber.loc[sumber["tanggal"] == baris["tanggal"].iloc[0] + pd.Timedelta(days=1), "curah_hujan"]
            target = baris["hujan_besok"].iloc[0]
            if pd.isna(target):
                tampilkan_hasil(riwayat, float(prediksi(baris)[0]))
                st.caption("Kejadian sebenarnya untuk esok hari belum tersedia di NASA POWER, "
                           "jadi prediksi belum bisa dibandingkan.")
            else:
                tampilkan_hasil(riwayat, float(prediksi(baris)[0]), int(target),
                                float(esok.iloc[0]) if len(esok) else np.nan)

    # ---------------- 2. Data terbaru NASA POWER ----------------
    elif mode == "Data terbaru (NASA POWER)":
        st.write("Mengambil data cuaca harian Kota Kupang 40 hari terakhir langsung dari NASA POWER, "
                 "lalu memprediksi hujan esok hari dari **tanggal terbaru yang datanya sudah lengkap**.")
        st.caption("Catatan: NASA POWER biasanya terlambat beberapa hari, dan tutupan awan kadang lebih lambat lagi. "
                   "Jadi prediksi bisa untuk beberapa hari yang lalu, bukan persis besok.")
        if st.button("Ambil data terbaru", type="primary"):
            try:
                terbaru = data_terbaru(hari_ini_kupang())
                siap = F.baris_siap_prediksi(terbaru)
                if siap.empty:
                    st.error("Data NASA POWER yang tersedia belum cukup lengkap (butuh 7 hari berturut-turut). "
                             "Coba lagi beberapa hari lagi, atau gunakan mode Upload CSV / Form manual.")
                else:
                    akhir = siap.iloc[[-1]]
                    riwayat = F.buat_fitur(terbaru)
                    riwayat = riwayat[riwayat["tanggal"] <= akhir["tanggal"].iloc[0]].tail(7)
                    st.success(f"Data lengkap terakhir: {tgl_id(akhir['tanggal'].iloc[0])}")
                    tampilkan_hasil(riwayat, float(prediksi(akhir)[0]))
            except Exception as e:
                st.error(f"Gagal mengambil data dari NASA POWER ({type(e).__name__}). Periksa koneksi atau coba "
                         "beberapa saat lagi. Mode lain tetap bisa dipakai.")

    # ---------------- 3. Upload CSV ----------------
    elif mode == "Upload CSV":
        st.write("Unggah file CSV berisi **minimal 7 hari berturut-turut** data cuaca harian. Format yang diterima:")
        st.markdown("- file CSV yang diunduh dari situs **NASA POWER** (kolom kode seperti `T2M`, `RH2M`, ...);\n"
                    "- dataset mentah/bersih proyek ini (P5/P7);\n"
                    "- template di bawah (kolom bahasa Indonesia).")
        contoh = data[["tanggal"] + F.KOLOM_CUACA].tail(7).copy()
        contoh["tanggal"] = contoh["tanggal"].dt.date
        st.download_button("Unduh template CSV (contoh 7 hari)", contoh.to_csv(index=False).encode(),
                           "template_cuaca_7hari.csv", "text/csv")
        berkas = st.file_uploader("Pilih file CSV", type="csv")
        if berkas is not None:
            try:
                unggah = F.baca_csv(berkas.getvalue())
                siap = F.baris_siap_prediksi(unggah)
                if siap.empty:
                    st.error("Tidak ada tanggal yang bisa diprediksi. Pastikan ada minimal 7 hari berturut-turut "
                             "tanpa nilai kosong.")
                else:
                    siap["peluang_hujan_besok"] = prediksi(siap)
                    siap["prediksi"] = np.where(siap["peluang_hujan_besok"] >= F.AMBANG, "hujan", "tidak hujan")
                    siap["tingkat"] = siap["peluang_hujan_besok"].map(lambda p: F.tingkat_peluang(p)[0])
                    st.write(f"**{len(siap)} tanggal** berhasil diprediksi:")
                    tabel = siap[["tanggal", "curah_hujan", "kelembapan", "tutupan_awan", "peluang_hujan_besok",
                                  "prediksi", "tingkat"]].copy()
                    tabel["tanggal"] = tabel["tanggal"].dt.date
                    st.dataframe(tabel.style.format({"peluang_hujan_besok": "{:.0%}", "curah_hujan": "{:.1f}",
                                                     "kelembapan": "{:.0f}", "tutupan_awan": "{:.0f}"}),
                                 hide_index=True, width="stretch")
                    st.download_button("Unduh hasil prediksi", tabel.to_csv(index=False).encode(),
                                       "hasil_prediksi_hujan.csv", "text/csv")
                    st.divider()
                    akhir = siap.iloc[[-1]]
                    riwayat = F.buat_fitur(unggah)
                    riwayat = riwayat[riwayat["tanggal"] <= akhir["tanggal"].iloc[0]].tail(7)
                    tampilkan_hasil(riwayat, float(akhir["peluang_hujan_besok"].iloc[0]))
            except Exception as e:
                st.error(f"File tidak bisa dibaca: {e}")

    # ---------------- 4. Form manual ----------------
    else:
        sekarang = hari_ini_kupang()
        untuk = st.radio("Prediksi hujan untuk", ["Hari ini", "Besok"], horizontal=True)
        sebutan = untuk.lower()
        tgl = sekarang - dt.timedelta(days=1) if untuk == "Hari ini" else sekarang
        nama_input = "kemarin" if untuk == "Hari ini" else "hari ini"
        st.info(f"Isi cuaca **{nama_input} ({tgl_id(tgl)})** dan 6 hari sebelumnya. Nilai awal hanyalah nilai "
                "tipikal bulan ini, jadi ganti dengan data dari BMKG atau aplikasi cuaca.")
        if untuk == "Besok":
            st.caption("Jika hari ini belum selesai, datanya belum lengkap dan hasilnya kurang akurat.")
        tipikal = data[data["bulan"] == tgl.month][F.KOLOM_CUACA].median()

        with st.form("form_cuaca"):
            st.markdown(f"#### 🌡️ Suhu, air, dan angin {nama_input}")
            a1, a2, a3 = st.columns(3)
            suhu_maks = a1.number_input("Suhu maks (°C)", 15.0, 45.0, round(float(tipikal["suhu_maks"]), 1), 0.1)
            suhu_min = a2.number_input("Suhu min (°C)", 10.0, 35.0, round(float(tipikal["suhu_min"]), 1), 0.1)
            suhu_rata = a3.number_input("Suhu rata-rata (°C)", 10.0, 40.0, round(float(tipikal["suhu_rata"]), 1), 0.1)
            b1, b2, b3 = st.columns(3)
            kelembapan = b1.number_input("Kelembapan (%)", 0.0, 100.0, round(float(tipikal["kelembapan"]), 1), 0.5)
            titik_embun = b2.number_input("Titik embun (°C)", 5.0, 35.0, round(float(tipikal["titik_embun"]), 1), 0.1)
            kel_spesifik = b3.number_input("Kelembapan spesifik (g/kg)", 5.0, 30.0,
                                           round(float(tipikal["kelembapan_spesifik"]), 2), 0.1)
            c1, c2, c3 = st.columns(3)
            curah_hujan = c1.number_input("Curah hujan (mm)", 0.0, 500.0, round(float(tipikal["curah_hujan"]), 1), 0.5)
            tutupan_awan = c2.number_input("Tutupan awan (%)", 0.0, 100.0, round(float(tipikal["tutupan_awan"]), 1), 1.0)
            radiasi = c3.number_input("Radiasi matahari (MJ/m²/hari)", 0.0, 45.0,
                                      round(float(tipikal["radiasi_matahari"]), 1), 0.5)
            d1, d2, d3 = st.columns(3)
            tekanan = d1.number_input("Tekanan udara (kPa)", 90.0, 105.0, round(float(tipikal["tekanan_udara"]), 2), 0.05)
            kec_angin = d2.number_input("Kecepatan angin (m/s)", 0.0, 40.0, round(float(tipikal["kecepatan_angin"]), 1), 0.1)
            arah_angin = d3.number_input("Arah angin (derajat, 0 = utara, 90 = timur)", 0.0, 360.0,
                                         round(float(tipikal["arah_angin"]), 0), 5.0)

            st.markdown("#### 📅 6 hari sebelumnya")
            st.caption("Isi curah hujan, kelembapan, tekanan, dan tutupan awan.")
            awal = pd.DataFrame({
                "tanggal": [tgl - dt.timedelta(days=i) for i in range(6, 0, -1)],
                "curah_hujan": round(float(tipikal["curah_hujan"]), 1),
                "kelembapan": round(float(tipikal["kelembapan"]), 1),
                "tekanan_udara": round(float(tipikal["tekanan_udara"]), 2),
                "tutupan_awan": round(float(tipikal["tutupan_awan"]), 1),
            })
            sebelumnya = st.data_editor(awal, hide_index=True, width="stretch", disabled=["tanggal"],
                                        column_config={"tanggal": st.column_config.DateColumn("tanggal")})
            kirim = st.form_submit_button(f"Prediksi hujan {sebutan}", type="primary")

        if kirim:
            galat = []
            if not suhu_min <= suhu_rata <= suhu_maks:
                galat.append("Suhu harus memenuhi: suhu min ≤ suhu rata-rata ≤ suhu maks.")
            if titik_embun > suhu_rata:
                galat.append("Titik embun tidak boleh lebih tinggi dari suhu rata-rata.")
            if sebelumnya[["curah_hujan", "kelembapan", "tekanan_udara", "tutupan_awan"]].isna().any().any():
                galat.append("Tabel 6 hari sebelumnya masih ada yang kosong.")
            if galat:
                for g in galat:
                    st.error(g)
            else:
                hari_ini = {"tanggal": tgl, "suhu_rata": suhu_rata, "suhu_maks": suhu_maks, "suhu_min": suhu_min,
                            "kelembapan": kelembapan, "curah_hujan": curah_hujan, "tekanan_udara": tekanan,
                            "kecepatan_angin": kec_angin, "radiasi_matahari": radiasi, "titik_embun": titik_embun,
                            "kelembapan_spesifik": kel_spesifik, "arah_angin": arah_angin, "tutupan_awan": tutupan_awan}
                lalu = sebelumnya.copy()
                for k in F.KOLOM_CUACA:            # kolom yang tidak dipakai model untuk hari-hari lalu
                    if k not in lalu.columns:
                        lalu[k] = hari_ini[k]
                tabel = pd.concat([lalu[["tanggal"] + F.KOLOM_CUACA], pd.DataFrame([hari_ini])], ignore_index=True)
                siap = F.baris_siap_prediksi(tabel)
                riwayat = F.buat_fitur(F.siapkan(tabel))
                tampilkan_hasil(riwayat, float(prediksi(siap.iloc[[-1]])[0]), sebutan=sebutan)

with tab_kinerja:
    st.subheader("Kinerja pada data uji 2024–2025")
    st.write("Data uji (730 hari) tidak dipakai sama sekali selama pelatihan dan pemilihan model.")
    tabel_metrik = pd.DataFrame(F.METRIK_UJI).T.map(lambda v: "–" if pd.isna(v) else f"{v:.3f}")
    st.dataframe(tabel_metrik, width="stretch")
    st.markdown("""
- Model **mengungguli baseline naif** ("besok sama dengan hari ini") di tahun 2024 dan 2025.
- Keunggulan terbesar ada pada **hari-hari ketika cuaca berubah**, yang selalu salah ditebak baseline naif.
- **Musim hujan** (Des–Mar): sangat akurat. **Musim peralihan** (Apr–Mei, Okt–Nov): lebih sulit, tetapi model tetap
  lebih baik dari baseline. **Kemarau** (Jun–Sep): hujan sangat jarang dan sulit diprediksi.
- Peluang dari model dapat dipercaya: pada peluang 80–100% sekitar 96% hari benar-benar hujan,
  dan pada 0–20% hanya sekitar 5%.
""")
    st.subheader("Fitur paling berpengaruh")
    penting = (pd.Series(model.feature_importances_, index=F.FITUR_RF).sort_values(ascending=False).head(10)
               .rename("kepentingan").rename_axis("fitur").to_frame())
    st.bar_chart(penting, horizontal=True, height=320, sort=False)
    st.caption(f"Sumber model: {sumber_model}")

with tab_tentang:
    st.markdown(f"""
**Prediksi Hari Hujan di Kota Kupang Menggunakan Perbandingan Algoritma Logistic Regression dan Random Forest
untuk Mendukung Perencanaan Pertanian Lahan Kering**

Proyek mata kuliah Data Mining – Teknologi Informasi, Universitas Citra Bangsa
Alexandria Helouisha Tobo (248111076) · Dosen: Meinahen Budi Bansoma, S.Kom., M.Kom

- **Data:** cuaca harian Kota Kupang 2016–2025 dari NASA POWER (titik 10,18° LS; 123,61° BT); tanggal 2026 diambil langsung dari NASA saat dipilih.
- **Target:** hujan esok hari jika curah hujan ≥ {F.AMBANG_HUJAN_MM:.0f} mm.
- **Model:** Random Forest (500 pohon, tuned dengan RandomizedSearchCV dan TimeSeriesSplit), ambang keputusan {F.AMBANG}.
- **Tingkat peluang:** rendah < 40%, sedang 40–69%, tinggi ≥ 70%.

**Batasan:** data NASA POWER adalah hasil model/satelit untuk satu sel grid, bukan pengukuran stasiun.
Aplikasi ini hanya memprediksi ada/tidaknya hujan, bukan jumlahnya, dan **bukan pengganti prakiraan resmi BMKG**.
""")
