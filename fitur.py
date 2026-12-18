"""
Fungsi pengolahan data untuk aplikasi Prediksi Hari Hujan Kota Kupang.

PENTING: fungsi buat_fitur() di file ini SAMA PERSIS dengan yang dipakai di
notebook Pertemuan 9. Jika salah satu diubah, yang lain juga harus diubah,
supaya fitur yang masuk ke model saat prediksi sama dengan saat pelatihan.
"""
import io
import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Nama kolom dan daftar fitur (sesuai konfigurasi_fitur.json hasil P9)
# ---------------------------------------------------------------------------
KODE_KE_NAMA = {
    "T2M": "suhu_rata", "T2M_MAX": "suhu_maks", "T2M_MIN": "suhu_min",
    "RH2M": "kelembapan", "PRECTOTCORR": "curah_hujan", "PS": "tekanan_udara",
    "WS2M": "kecepatan_angin", "ALLSKY_SFC_SW_DWN": "radiasi_matahari",
    "T2MDEW": "titik_embun", "QV2M": "kelembapan_spesifik", "WD2M": "arah_angin",
    "CLOUD_AMT": "tutupan_awan",
}
KOLOM_CUACA = list(KODE_KE_NAMA.values())

SATUAN = {
    "suhu_rata": "°C", "suhu_maks": "°C", "suhu_min": "°C", "kelembapan": "%",
    "curah_hujan": "mm", "tekanan_udara": "kPa", "kecepatan_angin": "m/s",
    "radiasi_matahari": "MJ/m²/hari", "titik_embun": "°C", "kelembapan_spesifik": "g/kg",
    "arah_angin": "derajat", "tutupan_awan": "%",
}

FITUR_RF = [
    "suhu_rata", "suhu_maks", "suhu_min", "kelembapan", "tekanan_udara", "kecepatan_angin",
    "radiasi_matahari", "titik_embun", "kelembapan_spesifik", "tutupan_awan",
    "curah_hujan_log", "hujan_hari_ini", "hujan_3hari_log", "hujan_7hari_log", "selisih_suhu",
    "kelembapan_kemarin", "tekanan_kemarin", "awan_kemarin",
    "perubahan_kelembapan", "perubahan_tekanan", "perubahan_awan",
    "kelembapan_rata3", "awan_rata3", "bulan_sin", "bulan_cos", "angin_sin", "angin_cos",
]

# Hyperparameter Random Forest terbaik dari Pertemuan 11 (dipakai jika file model gagal dimuat)
PARAM_RF = {"n_estimators": 500, "max_depth": 12, "min_samples_leaf": 1,
            "max_features": 0.5, "class_weight": "balanced_subsample"}
AMBANG = 0.48          # ambang keputusan hasil P11
AMBANG_HUJAN_MM = 1.0  # definisi hari hujan

# Kinerja pada data uji 2024–2025 (hasil P12)
METRIK_UJI = {
    "Random Forest (dipakai)": {"Akurasi": 0.877, "Presisi": 0.868, "Recall": 0.868, "F1": 0.868, "ROC-AUC": 0.947},
    "Logistic Regression": {"Akurasi": 0.875, "Presisi": 0.833, "Recall": 0.918, "F1": 0.873, "ROC-AUC": 0.955},
    "Baseline naif (besok = hari ini)": {"Akurasi": 0.867, "Presisi": 0.859, "Recall": 0.857, "F1": 0.858, "ROC-AUC": float("nan")},
}


# ---------------------------------------------------------------------------
# Rekayasa fitur (identik dengan notebook P9)
# ---------------------------------------------------------------------------
def buat_fitur(d):
    # Membuat fitur turunan. HANYA memakai data hari ini dan sebelumnya (tanpa shift negatif).
    d = d.copy()
    hujan = d["curah_hujan"]
    d["hujan_hari_ini"] = (hujan >= 1.0).astype(int)
    d["curah_hujan_log"] = np.log1p(hujan)
    d["hujan_3hari_log"] = np.log1p(hujan.rolling(3).sum())
    d["hujan_7hari_log"] = np.log1p(hujan.rolling(7).sum())
    d["selisih_suhu"] = d["suhu_maks"] - d["suhu_min"]
    for kolom, nama in [("kelembapan", "kelembapan"), ("tekanan_udara", "tekanan"), ("tutupan_awan", "awan")]:
        d[f"{nama}_kemarin"] = d[kolom].shift(1)
        d[f"perubahan_{nama}"] = d[kolom] - d[kolom].shift(1)
    d["kelembapan_rata3"] = d["kelembapan"].rolling(3).mean()
    d["awan_rata3"] = d["tutupan_awan"].rolling(3).mean()
    d["bulan_sin"] = np.sin(2 * np.pi * d["bulan"] / 12)
    d["bulan_cos"] = np.cos(2 * np.pi * d["bulan"] / 12)
    rad = np.deg2rad(d["arah_angin"])
    d["angin_sin"] = np.sin(rad)
    d["angin_cos"] = np.cos(rad)
    return d


def siapkan(d):
    """Merapikan tabel cuaca: urut tanggal, isi kolom bulan, ganti -999 menjadi NaN."""
    d = d.copy()
    d["tanggal"] = pd.to_datetime(d["tanggal"])
    d = d.sort_values("tanggal").drop_duplicates("tanggal").reset_index(drop=True)
    d["bulan"] = d["tanggal"].dt.month
    d[KOLOM_CUACA] = d[KOLOM_CUACA].astype(float).replace(-999.0, np.nan)
    return d


def baris_siap_prediksi(d):
    """Mengembalikan tabel fitur, hanya baris yang semua fiturnya lengkap (butuh 7 hari riwayat)."""
    f = buat_fitur(siapkan(d))
    # 7 hari terakhir harus berurutan tanpa tanggal yang bolong
    berurutan = (f["tanggal"] - f["tanggal"].shift(6)) == pd.Timedelta(days=6)
    return f[berurutan].dropna(subset=FITUR_RF).reset_index(drop=True)


def tingkat_peluang(p):
    if p >= 0.70:
        return ("TINGGI", "info",
                "Hujan sangat mungkin turun besok. Tunda penyemprotan pestisida dan pemupukan di permukaan "
                "agar tidak tercuci; penyiraman kemungkinan tidak perlu.")
    if p >= 0.40:
        return ("SEDANG", "warning",
                "Cuaca belum pasti. Siapkan rencana cadangan dan pantau langit besok pagi, "
                "terutama di bulan peralihan (April–Mei, Oktober–November).")
    return ("RENDAH", "success",
            "Kemungkinan besar tidak hujan. Siapkan penyiraman untuk tanaman yang membutuhkan air.")


# ---------------------------------------------------------------------------
# Membaca CSV unggahan (format NASA POWER asli, dataset P5/P7, atau template aplikasi)
# ---------------------------------------------------------------------------
def baca_csv(isi_bytes):
    teks = isi_bytes.decode("utf-8-sig", errors="ignore")
    if "-END HEADER-" in teks:                       # CSV dari situs NASA POWER
        teks = teks.split("-END HEADER-", 1)[1].lstrip("\r\n")
    d = pd.read_csv(io.StringIO(teks))
    d.columns = [c.strip() for c in d.columns]
    d = d.rename(columns=KODE_KE_NAMA)
    d = d.rename(columns={c: c.lower() for c in d.columns if c.upper() in ("TANGGAL", "YEAR", "MO", "DY", "DOY")})
    if "tanggal" not in d.columns:
        if {"year", "mo", "dy"} <= set(d.columns):
            d["tanggal"] = pd.to_datetime(dict(year=d["year"], month=d["mo"], day=d["dy"]))
        elif {"year", "doy"} <= set(d.columns):
            d["tanggal"] = pd.to_datetime(d["year"].astype(str), format="%Y") + pd.to_timedelta(d["doy"] - 1, unit="D")
        else:
            raise ValueError("Kolom tanggal tidak ditemukan. Sediakan kolom 'tanggal' (YYYY-MM-DD) "
                             "atau YEAR, MO, DY seperti file NASA POWER.")
    kurang = [k for k in KOLOM_CUACA if k not in d.columns]
    if kurang:
        raise ValueError("Kolom berikut tidak ada di file: " + ", ".join(kurang))
    return siapkan(d[["tanggal"] + KOLOM_CUACA])


# ---------------------------------------------------------------------------
# Mengambil data terbaru dari NASA POWER
# ---------------------------------------------------------------------------
URL_API = "https://power.larc.nasa.gov/api/temporal/daily/point"
LAT, LON = -10.18, 123.61


def ambil_nasa_power(tgl_mulai, tgl_selesai, timeout=60):
    query = {"parameters": ",".join(KODE_KE_NAMA), "community": "AG", "longitude": LON, "latitude": LAT,
             "start": tgl_mulai.strftime("%Y%m%d"), "end": tgl_selesai.strftime("%Y%m%d"), "format": "JSON"}
    r = requests.get(URL_API, params=query, timeout=timeout)
    r.raise_for_status()
    data = r.json()["properties"]["parameter"]
    d = pd.DataFrame(data)
    d.index = pd.to_datetime(d.index, format="%Y%m%d")
    d = d.rename(columns=KODE_KE_NAMA).rename_axis("tanggal").reset_index()
    return siapkan(d[["tanggal"] + KOLOM_CUACA])
