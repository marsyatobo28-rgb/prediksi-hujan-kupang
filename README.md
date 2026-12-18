# 🌧️ Prediksi Hari Hujan Kota Kupang

Aplikasi web untuk memperkirakan **peluang hujan esok hari (≥ 1 mm) di Kota Kupang** berdasarkan data cuaca harian, sebagai alat bantu perencanaan pertanian lahan kering di Nusa Tenggara Timur.

Proyek mata kuliah **Data Mining** (kerangka CRISP-DM), Program Studi Teknologi Informasi, Universitas Citra Bangsa.
**Alexandria Helouisha Tobo** (248111076) · Dosen pengampu: Meinahen Budi Bansoma, S.Kom., M.Kom

🔗 **Aplikasi:** _(isi link Streamlit setelah deploy)_
🎬 **Video demo:** _(isi link YouTube)_

## Ringkasan proyek
| | |
|---|---|
| Data | Cuaca harian Kota Kupang 2016–2025 dari [NASA POWER](https://power.larc.nasa.gov) (12 parameter, 3.653 hari) |
| Target | `hujan_besok` = 1 jika curah hujan esok hari ≥ 1 mm |
| Fitur | 27 fitur (cuaca hari ini, akumulasi hujan 3/7 hari, nilai kemarin, perubahan harian, musim & arah angin sin/cos) |
| Model | Random Forest (500 pohon, `max_depth` 12, `max_features` 0,5, `balanced_subsample`), ambang 0,48 |
| Pembanding | Logistic Regression dan baseline naif (besok = hari ini) |
| Validasi | Latih 2016–2023 dengan TimeSeriesSplit 5 lipatan; uji 2024–2025 |

### Hasil pada data uji 2024–2025
| Model | Akurasi | F1 | ROC-AUC |
|---|---|---|---|
| Baseline naif | 0,867 | 0,858 | – |
| **Random Forest** | **0,877** | **0,868** | 0,947 |
| Logistic Regression | 0,875 | 0,873 | 0,955 |

## Fitur aplikasi
1. **Tanggal historis** – pilih tanggal 2016–2025, bandingkan prediksi dengan kejadian sebenarnya.
2. **Data terbaru (NASA POWER)** – mengambil cuaca 40 hari terakhir secara otomatis lalu memprediksi.
3. **Upload CSV** – file dari situs NASA POWER, dataset proyek, atau template aplikasi (min. 7 hari berturut-turut).
4. **Form manual** – isi cuaca hari ini dan 6 hari sebelumnya.

Hasil ditampilkan sebagai **peluang**, prediksi (ambang 48%), dan **tingkat peluang** (rendah < 40%, sedang 40–69%, tinggi ≥ 70%) beserta saran kegiatan pertanian.

**Contoh tanggal untuk demo:** `2024-11-28` (model benar, baseline naif salah – awal musim hujan) · `2025-03-10` (hujan 14 mm tertebak) · `2024-04-13` (contoh model salah pada hujan pertama setelah hari kering).

## Struktur repositori
```
├── app.py                        # aplikasi Streamlit
├── fitur.py                      # rekayasa fitur (identik dengan notebook P9), baca CSV, ambil data NASA POWER
├── requirements.txt
├── data/kupang_bersih_2016_2025.csv   # dataset bersih (hasil P7)
├── models/model_rf_final.joblib       # model Random Forest final (hasil P11)
├── notebooks/                    # notebook Colab P5–P12 (tambahkan saat pengumpulan akhir)
└── .streamlit/config.toml
```

## Menjalankan di komputer sendiri
```bash
pip install -r requirements.txt
streamlit run app.py
```
Jika file model tidak bisa dimuat (misalnya versi scikit-learn berbeda), aplikasi otomatis melatih ulang model dari data 2016–2023 dengan hyperparameter yang sama.

## Batasan
Data NASA POWER adalah hasil model/satelit untuk satu sel grid, bukan pengukuran stasiun. Aplikasi hanya memprediksi ada/tidaknya hujan, dan **bukan pengganti prakiraan resmi BMKG**.
