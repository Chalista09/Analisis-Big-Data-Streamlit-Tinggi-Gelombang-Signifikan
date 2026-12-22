"""
Aplikasi Streamlit: Prediksi Tinggi Gelombang Signifikan (SWH) 1 jam ke depan
Model  : Neural Network LSTM (Skenario 1 = gabungan 3 titik, Skenario 2 = satu model per titik)
Data   : ERA5 - Paloh, Kijing, Ketapang (Perairan Kalimantan Barat)

Letakkan file-file ini dalam SATU folder yang sama dengan app.py:
    era5_gabungan.csv
    hasil_evaluasi_lstm.csv
    model_lstm_gabungan.keras           preprocessing_lstm_gabungan.joblib
    model_lstm_Ketapang.keras           preprocessing_lstm_Ketapang.joblib
    model_lstm_Kijing.keras             preprocessing_lstm_Kijing.joblib
    model_lstm_Paloh.keras              preprocessing_lstm_Paloh.joblib
(semua dihasilkan notebook LSTM pada bagian "Menyimpan Model dan Hasil")

Jalankan:  streamlit run app.py
"""
from datetime import datetime, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view

# ---------------------------------------------------------------------------
# Konfigurasi (harus sama dengan notebook)
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "era5_gabungan.csv"
HASIL_PATH = BASE / "hasil_evaluasi_lstm.csv"
MODEL_GAB = BASE / "model_lstm_gabungan.keras"
PREP_GAB = BASE / "preprocessing_lstm_gabungan.joblib"

LOKASI = ["Ketapang", "Kijing", "Paloh"]
VAL_END = pd.Timestamp("2024-12-31 23:00")      # target setelah ini = data uji (2025)
SK1 = "Skenario 1 (gabungan)"
SK2 = "Skenario 2 (terpisah)"


def path_model(lok: str) -> Path:
    return BASE / f"model_lstm_{lok}.keras"


def path_prep(lok: str) -> Path:
    return BASE / f"preprocessing_lstm_{lok}.joblib"


# ---------------------------------------------------------------------------
# Fungsi bantu
# ---------------------------------------------------------------------------
def tambah_fitur(df: pd.DataFrame) -> pd.DataFrame:
    """Fitur per jam: identik dengan langkah 5 di notebook."""
    df = df.sort_values(["lokasi", "valid_time"]).reset_index(drop=True).copy()
    df["ws10"] = np.sqrt(df["u10"] ** 2 + df["v10"] ** 2)
    df["mwd_sin"] = np.sin(np.deg2rad(df["mwd"]))
    df["mwd_cos"] = np.cos(np.deg2rad(df["mwd"]))
    df["hour_sin"] = np.sin(2 * np.pi * df["valid_time"].dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["valid_time"].dt.hour / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["valid_time"].dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["valid_time"].dt.month / 12)
    return df


def skala(g: pd.DataFrame, prep: dict, onehot_lokasi=None) -> np.ndarray:
    """Normalisasi dengan scaler dari training; tambah one-hot lokasi untuk model gabungan."""
    A = prep["scaler_x"].transform(g[prep["fitur"]]).astype("float32")
    if onehot_lokasi is not None:
        oh = np.zeros((len(g), len(prep["lokasi"])), dtype="float32")
        oh[:, prep["lokasi"].index(onehot_lokasi)] = 1.0
        A = np.hstack([A, oh])
    return A


def bangun_window(A: np.ndarray, window: int, idx) -> np.ndarray:
    """Window `window` jam yang berakhir pada baris idx -> (n, window, fitur)."""
    idx = np.asarray(idx, dtype=int)
    V = sliding_window_view(A, window_shape=window, axis=0)       # (n-window+1, F, window)
    return np.ascontiguousarray(V[idx - window + 1].transpose(0, 2, 1))


def prediksi(entri: dict, g: pd.DataFrame, idx) -> np.ndarray:
    """Prediksi swh 1 jam setelah baris idx (meter)."""
    prep = entri["prep"]
    idx = np.asarray(idx, dtype=int)
    X = bangun_window(entri["A"], prep["window"], idx)
    p = np.asarray(entri["model"].predict(X, batch_size=1024, verbose=0)).reshape(-1, 1)
    p = prep["scaler_y"].inverse_transform(p).ravel()
    if prep["prediksi_selisih"]:
        p = g["swh"].to_numpy()[idx] + p
    return np.maximum(p, 0.0)


def mata_angin(derajat: float) -> str:
    arah = ["Utara", "Timur Laut", "Timur", "Tenggara",
            "Selatan", "Barat Daya", "Barat", "Barat Laut"]
    return arah[int((derajat % 360 + 22.5) // 45) % 8]


def arah_angin_dari(u: float, v: float) -> float:
    """Arah ASAL angin (derajat, konvensi meteorologi) dari komponen u10, v10."""
    return (270 - np.degrees(np.arctan2(v, u))) % 360


def muat_model(path: str):
    from tensorflow import keras            # jika error: pip install tensorflow
    return keras.models.load_model(path, compile=False)


# ---------------------------------------------------------------------------
# Memuat data + model (di-cache supaya tidak dimuat ulang tiap interaksi)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat data dan model LSTM...")
def muat_semua():
    raw = pd.read_csv(DATA_PATH, parse_dates=["valid_time"])
    df = tambah_fitur(raw)
    per_lok = {lok: df[df["lokasi"] == lok].reset_index(drop=True) for lok in LOKASI}

    paket = {SK1: {}, SK2: {}}
    prep_gab = joblib.load(PREP_GAB)
    model_gab = muat_model(str(MODEL_GAB))
    for lok in LOKASI:
        paket[SK1][lok] = {"model": model_gab, "prep": prep_gab,
                           "A": skala(per_lok[lok], prep_gab, onehot_lokasi=lok)}
        prep_lok = joblib.load(path_prep(lok))
        paket[SK2][lok] = {"model": muat_model(str(path_model(lok))), "prep": prep_lok,
                           "A": skala(per_lok[lok], prep_lok)}
    return {"raw": raw, "per_lok": per_lok, "paket": paket}


# ---------------------------------------------------------------------------
# Tampilan
# ---------------------------------------------------------------------------
def tab_prediksi(info: dict, lokasi: str, waktu: pd.Timestamp):
    g = info["per_lok"][lokasi]
    e1, e2 = info["paket"][SK1][lokasi], info["paket"][SK2][lokasi]
    w = e1["prep"]["window"]

    hit = np.flatnonzero((g["valid_time"] == waktu).to_numpy())
    if len(hit) == 0:
        st.warning("Data pada waktu tersebut tidak tersedia. Pilih tanggal dan jam lain.")
        return
    i = int(hit[0])
    if i < w - 1:
        st.warning(f"Model membutuhkan {w} jam data sebelumnya. Pilih waktu yang lebih akhir.")
        return

    waktu_target = waktu + pd.Timedelta(hours=1)
    skrg = float(g["swh"].iloc[i])
    p1 = float(prediksi(e1, g, [i])[0])
    p2 = float(prediksi(e2, g, [i])[0])
    aktual = float(g["swh"].iloc[i + 1]) if i + 1 < len(g) else np.nan

    st.subheader(f"Prediksi untuk {lokasi}")
    st.caption(
        f"Berdasarkan {w} jam data sampai **{waktu:%d %b %Y %H:%M}** → prediksi untuk "
        f"**{waktu_target:%d %b %Y %H:%M}** (UTC)"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tinggi gelombang saat ini", f"{skrg:.2f} m")
    c2.metric("Prediksi Skenario 1 (gabungan)", f"{p1:.2f} m", delta=f"{p1 - skrg:+.2f} m", delta_color="off")
    c3.metric("Prediksi Skenario 2 (terpisah)", f"{p2:.2f} m", delta=f"{p2 - skrg:+.2f} m", delta_color="off")
    if np.isnan(aktual):
        c4.metric("Aktual ERA5 (t+1)", "belum tersedia")
    else:
        c4.metric("Aktual ERA5 (t+1)", f"{aktual:.2f} m")
        st.caption(f"Galat Skenario 1: {p1 - aktual:+.3f} m · Galat Skenario 2: {p2 - aktual:+.3f} m")

    st.markdown("**Kondisi pada waktu dasar prediksi**")
    wd = float(g["mwd"].iloc[i])
    ws = float(g["ws10"].iloc[i])
    wdir = arah_angin_dari(float(g["u10"].iloc[i]), float(g["v10"].iloc[i]))
    k1, k2, k3 = st.columns(3)
    k1.metric("Periode gelombang (mwp)", f"{g['mwp'].iloc[i]:.2f} s")
    k2.metric("Arah datang gelombang (mwd)", f"{wd:.0f}° ({mata_angin(wd)})")
    k3.metric("Kecepatan angin 10 m", f"{ws:.1f} m/s", delta=f"dari {mata_angin(wdir)}", delta_color="off")

    # Grafik 72 jam terakhir: aktual vs prediksi (sejajar pada waktu target)
    lo = max(w - 1, i - 71)
    idx = np.arange(lo, i + 1)
    waktu_tgt = pd.DatetimeIndex(g["valid_time"].iloc[idx]) + pd.Timedelta(hours=1)
    swh = g["swh"].to_numpy()
    aktual_seri = np.where(idx + 1 < len(g), swh[np.minimum(idx + 1, len(g) - 1)], np.nan)
    grafik = pd.DataFrame({
        "Aktual ERA5": aktual_seri,
        "Prediksi Skenario 1": prediksi(e1, g, idx),
        "Prediksi Skenario 2": prediksi(e2, g, idx),
    }, index=waktu_tgt)
    st.markdown("**72 jam terakhir: aktual vs prediksi 1 jam ke depan** (sumbu Y: swh dalam meter)")
    st.line_chart(grafik)
    st.caption(
        "Catatan: data ERA5 adalah data reanalisis (bukan pengamatan langsung) dan aplikasi ini "
        "dibuat untuk keperluan akademik, bukan prakiraan operasional pelayaran."
    )


def tab_evaluasi(info: dict, lokasi: str):
    st.subheader("Evaluasi pada data uji (tahun 2025)")
    st.caption("Model dilatih dengan data 2021–2023, early stopping memakai 2024, dan diuji pada 2025.")
    urut = LOKASI + ["Semua titik"]

    if HASIL_PATH.exists():
        tabel = pd.read_csv(HASIL_PATH)
        st.dataframe(tabel.round(4), hide_index=True)
        for met in ("MAE (m)", "RMSE (m)"):
            if met in tabel.columns:
                pv = tabel.pivot(index="Lokasi", columns="Model", values=met).reindex(urut)
                st.markdown(f"**{met} per titik**")
                st.dataframe(pv.round(4))
                if met == "RMSE (m)" and "Baseline persistensi" in pv.columns:
                    red = pd.DataFrame({
                        f"Penurunan RMSE {c.split(':')[0]} (%)": (1 - pv[c] / pv["Baseline persistensi"]) * 100
                        for c in pv.columns if c != "Baseline persistensi"
                    })
                    st.markdown("**Penurunan RMSE terhadap baseline persistensi (%)**")
                    st.dataframe(red.round(2))
        st.caption("Baseline persistensi: tinggi gelombang 1 jam ke depan dianggap sama dengan saat ini.")
    else:
        st.info("File hasil_evaluasi_lstm.csv belum ada. Jalankan notebook sampai bagian penyimpanan hasil.")

    st.markdown(f"**Aktual vs prediksi: {lokasi}**")
    g = info["per_lok"][lokasi]
    e1, e2 = info["paket"][SK1][lokasi], info["paket"][SK2][lokasi]
    target = g["valid_time"] + pd.Timedelta(hours=1)
    kandidat = np.flatnonzero(((target > VAL_END) & (np.arange(len(g)) < len(g) - 1)).to_numpy())
    tt = target.iloc[kandidat]

    cA, cB = st.columns(2)
    hari = cA.selectbox("Panjang jendela", [3, 7, 14, 30, 90], index=2, format_func=lambda x: f"{x} hari")
    mulai_min = tt.min().date()
    mulai_max = (tt.max() - pd.Timedelta(days=hari)).date()
    mulai = cB.date_input("Mulai tanggal", value=mulai_min, min_value=mulai_min, max_value=mulai_max)
    awal = pd.Timestamp(mulai)
    pilih = kandidat[((tt >= awal) & (tt < awal + pd.Timedelta(days=hari))).to_numpy()]
    if len(pilih) == 0:
        st.warning("Tidak ada data pada rentang tersebut.")
        return
    swh = g["swh"].to_numpy()
    grafik = pd.DataFrame({
        "Aktual ERA5": swh[pilih + 1],
        "Prediksi Skenario 1": prediksi(e1, g, pilih),
        "Prediksi Skenario 2": prediksi(e2, g, pilih),
        "Baseline persistensi": swh[pilih],
    }, index=pd.DatetimeIndex(target.iloc[pilih]))
    st.line_chart(grafik)


def tab_eksplorasi(raw: pd.DataFrame):
    st.subheader("Eksplorasi data ERA5")
    st.markdown("**Ringkasan tinggi gelombang signifikan (swh) per titik**")
    ringkas = raw.groupby("lokasi")["swh"].agg(["count", "mean", "std", "min", "max"]).round(3)
    ringkas.columns = ["Jumlah data", "Rata-rata (m)", "Std (m)", "Min (m)", "Maks (m)"]
    st.dataframe(ringkas)

    skala_waktu = st.radio("Agregasi waktu", ["Harian", "Mingguan", "Bulanan"], horizontal=True)
    kode = {"Harian": "D", "Mingguan": "W", "Bulanan": "MS"}[skala_waktu]
    pivot = raw.pivot(index="valid_time", columns="lokasi", values="swh")
    st.line_chart(pivot.resample(kode).mean())
    st.caption("Sumbu Y: swh rata-rata (m)")

    st.markdown("**Pola musiman: rata-rata swh per bulan**")
    musiman = pivot.groupby(pivot.index.month).mean()
    musiman.index.name = "Bulan"
    st.line_chart(musiman)

    with st.expander("Statistik semua parameter"):
        st.dataframe(raw[["swh", "mwp", "mwd", "u10", "v10"]].describe().T.round(3))


def tab_model(info: dict):
    e1 = info["paket"][SK1][LOKASI[0]]
    prep = e1["prep"]
    st.subheader("Tentang model")

    def jumlah_param(model):
        try:
            return f"{int(model.count_params()):,}".replace(",", ".")
        except Exception:
            return "-"

    st.markdown(
        f"""
- **Algoritma:** Neural Network **LSTM** (*Long Short-Term Memory*) untuk data deret waktu.
- **Input:** {prep['window']} jam terakhir dengan {len(prep['fitur'])} fitur per jam (`{'`, `'.join(prep['fitur'])}`).
- **Target:** tinggi gelombang signifikan (`swh`) **1 jam ke depan**
  ({'model memprediksi perubahan swh lalu ditambahkan ke nilai saat ini' if prep['prediksi_selisih'] else 'diprediksi langsung'}).
- **Skenario 1 (gabungan):** satu model untuk tiga titik, titik dibedakan lewat fitur one-hot `lokasi`
  ({jumlah_param(e1['model'])} parameter).
- **Skenario 2 (terpisah):** satu model per titik (Ketapang, Kijing, Paloh).
- **Normalisasi:** MinMaxScaler untuk fitur dan StandardScaler untuk target, keduanya di-fit hanya pada data training.
- **Pembagian data:** berdasarkan waktu (training 2021–2023, validasi 2024, testing 2025).
- **Metrik:** MAE dan RMSE (meter), dengan R² sebagai pelengkap.
"""
    )
    st.caption(
        "Keterbatasan: data ERA5 merupakan reanalisis dengan resolusi grid sekitar 25–50 km, "
        "sehingga belum menggantikan data pengamatan. Pengembangan lanjutan: validasi dengan data BMKG."
    )


# ---------------------------------------------------------------------------
# Halaman utama
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Prediksi Tinggi Gelombang Kalbar", page_icon="🌊", layout="wide")
    st.title("🌊 Prediksi Tinggi Gelombang Signifikan 1 Jam ke Depan")
    st.caption("LSTM berbasis data ERA5 · Perairan Kalimantan Barat (Paloh, Kijing, Ketapang)")

    wajib = [DATA_PATH, MODEL_GAB, PREP_GAB] + [path_model(l) for l in LOKASI] + [path_prep(l) for l in LOKASI]
    hilang = [p.name for p in wajib if not p.exists()]
    if hilang:
        st.error(
            "File berikut belum ada di folder yang sama dengan app.py: " + ", ".join(hilang)
            + ". Jalankan notebook LSTM sampai bagian **Menyimpan Model dan Hasil** terlebih dahulu."
        )
        st.stop()
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        st.error("TensorFlow belum terpasang. Jalankan: pip install tensorflow")
        st.stop()

    info = muat_semua()
    w = info["paket"][SK1][LOKASI[0]]["prep"]["window"]

    with st.sidebar:
        st.header("Pengaturan")
        lokasi = st.selectbox("Titik perairan", LOKASI)
        g = info["per_lok"][lokasi]["valid_time"]
        tgl_min, tgl_max = g.iloc[w - 1].date(), g.iloc[-1].date()
        tanggal = st.date_input("Tanggal", value=tgl_max, min_value=tgl_min, max_value=tgl_max)
        jam = st.slider("Jam (UTC)", 0, 23, 23)
        waktu = pd.Timestamp(datetime.combine(tanggal, time(jam)))
        st.caption("Waktu data ERA5 dalam UTC (WIB = UTC + 7).")
        st.divider()
        st.caption(f"Data terakhir tersedia: {g.iloc[-1]:%d %b %Y %H:%M} UTC")

    t1, t2, t3, t4 = st.tabs(["Prediksi", "Evaluasi Model", "Eksplorasi Data", "Tentang Model"])
    with t1:
        tab_prediksi(info, lokasi, waktu)
    with t2:
        tab_evaluasi(info, lokasi)
    with t3:
        tab_eksplorasi(info["raw"])
    with t4:
        tab_model(info)


if __name__ == "__main__":
    main()
