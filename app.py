"""HydroWatch Surabaya: kecenderungan hujan 1 jam ke depan (LSTM) + indikator risiko banjir berbasis aturan.

Fondasi tampilan: aplikasi cuaca Open-Meteo "Weather & Flood AI Indonesia".
Model LSTM dijalankan dengan NumPy (lstm_numpy.py), tanpa PyTorch.
"""
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from lstm_numpy import RainLSTMNumpy

BASE = Path(__file__).parent
TZ = "Asia/Jakarta"

st.set_page_config(page_title="HydroWatch Surabaya", page_icon="🌦️", layout="centered")

# ---------------------------------------------------------------- gaya (dari aplikasi awal)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: Inter, sans-serif;}
.stApp {background: linear-gradient(180deg,#e8eef7 0%,#f4f6fa 48%,#e8edf5 100%); color:#1d2a3f; color-scheme: light;}
/* Cadangan jika tema gelap tetap aktif (mis. dipilih di menu Settings): paksa teks gelap dan input terang */
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp summary,
[data-testid="stWidgetLabel"] *, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
[data-testid="stMarkdownContainer"], .stTabs [data-baseweb="tab"] p, .stRadio label *, [data-testid="stExpander"] summary * {color:#1d2a3f;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {color:#52607a;}
.stTabs [aria-selected="true"] p {color:#244c86; font-weight:700;}
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div, [data-baseweb="input"] input,
.stNumberInput button, [data-testid="stExpander"] details, [data-testid="stDateInput"] input {background:#ffffff !important; color:#1d2a3f !important; border-color:#cfd8e6 !important;}
.stNumberInput button svg {fill:#1d2a3f;}
[data-baseweb="select"] *, [data-baseweb="popover"] li {color:#1d2a3f;}
[data-baseweb="popover"] ul, [data-baseweb="menu"] {background:#ffffff;}
div[data-testid="stMetric"] * {color:#1d2a3f;}
.stButton>button, .stButton>button *, .stDownloadButton>button, .stDownloadButton>button * {color:#ffffff !important;}
.stDownloadButton>button {background:#244c86 !important; border:0 !important; border-radius:14px;}
.block-container {max-width: 820px; padding-top: 1.2rem; padding-bottom: 2rem;}
#MainMenu, footer {visibility:hidden;}
.hero {background: linear-gradient(145deg,#173c76 0%,#345f9f 52%,#6b8dbb 100%);
 border-radius: 28px; padding: 24px 24px 20px; color: white;
 box-shadow: 0 18px 45px rgba(26,55,99,.20); margin-bottom: 14px;}
.brand {font-size:12px; letter-spacing:2px; font-weight:800; opacity:.82;}
.hero h1 {color:white; font-size:26px; line-height:1.15; margin:9px 0 4px; font-weight:800;}
.hero p {color:#e8f0ff; margin:0; font-size:13px;}
.weather-card {background: linear-gradient(155deg,#101a3c 0%,#202b63 58%,#394c88 100%);
 color:white; border-radius:26px; padding:24px; margin:12px 0 16px; box-shadow:0 16px 36px rgba(23,34,78,.22);}
.loc {font-size:14px; color:#d9e4ff; font-weight:600;}
.current {display:flex; align-items:center; justify-content:space-between; gap:10px; margin:18px 0;}
.condition {font-size:14px;color:#cbd8ff;margin-bottom:3px;}
.temp {font-size:52px; font-weight:700; line-height:1;}
.temp small {font-size:21px;vertical-align:top;}
.weather-icon {font-size:62px; filter:drop-shadow(0 8px 10px #080f2e);}
.substats {display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:16px;}
.stat {background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.10);padding:11px;border-radius:14px;}
.stat b {display:block;font-size:16px;color:white;}
.stat span {font-size:10px;color:#cbd8ff;}
.section {font-size:17px;font-weight:800;color:#1d3154;margin:18px 2px 10px;}
.badge {display:inline-block;font-size:11px;font-weight:700;padding:3px 9px;border-radius:999px;
 background:rgba(255,255,255,.16);color:#fff;margin-right:6px;}
.risk {border-radius:22px;padding:20px 22px;color:white;margin:10px 0 14px;}
.risk h2 {color:white;margin:4px 0 2px;font-size:28px;}
.risk p {margin:0;font-size:13px;opacity:.92;color:#ffffff;}
.stButton>button {border-radius:14px;background:#244c86;color:white;border:0;font-weight:700;height:46px;}
.stButton>button:hover {background:#173c76;color:white;border:0;}
.note {font-size:11px;color:#64748b;line-height:1.5;margin-top:12px;}
div[data-testid="stMetric"] {background:#fff;border-radius:15px;padding:12px;border:1px solid #e6ebf2;}
@media (max-width:600px) {.hero h1{font-size:22px}.temp{font-size:44px}.weather-card{padding:20px}}
</style>
""", unsafe_allow_html=True)

GEO = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
ELEVATION = "https://api.open-meteo.com/v1/elevation"


# ---------------------------------------------------------------- sumber daya
@st.cache_resource
def load_model():
    return RainLSTMNumpy(BASE / "model")


def _get(url, params, timeout=60):
    r = requests.get(url, params=params, timeout=timeout)
    if not r.ok:
        try:
            msg = r.json().get("reason", r.text)
        except Exception:
            msg = r.text
        raise RuntimeError(msg)
    return r.json()


@st.cache_data(ttl=900, show_spinner=False)
def fetch_recent(lat, lon, hourly_vars):
    """Data per jam 2 hari terakhir + hari ini dari Open-Meteo Forecast API."""
    js = _get(FORECAST, {"latitude": lat, "longitude": lon, "hourly": ",".join(hourly_vars),
                         "past_days": 2, "forecast_days": 2, "timezone": TZ})
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    info = {k: js.get(k) for k in ("latitude", "longitude", "elevation")}
    return df, info


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_elevation(lat, lon):
    js = _get(ELEVATION, {"latitude": lat, "longitude": lon}, timeout=30)
    return float(js["elevation"][0])


@st.cache_data(ttl=3600, show_spinner=False)
def geocode(name):
    js = _get(GEO, {"name": name, "count": 10, "language": "id", "format": "json", "countryCode": "ID"}, timeout=30)
    return js.get("results", [])


# ---------------------------------------------------------------- aturan dan label
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]


def tgl_id(t):
    return f"{t.day} {BULAN[t.month - 1]} {t.year}"


def label_kecenderungan(mm):
    """Label bahasa awam untuk keluaran model (sengaja tidak memakai kelas 'lebat',
    karena model cenderung meremehkan hujan deras)."""
    if mm < 0.1:
        return "Kemungkinan tidak hujan", "🌤️", "Satu jam lagi kemungkinan tidak turun hujan."
    if mm < 0.5:
        return "Mungkin gerimis", "🌦️", "Ada kecenderungan gerimis tipis."
    if mm < 1.0:
        return "Kemungkinan hujan ringan", "🌧️", "Sebaiknya bawa payung kalau akan bepergian."
    return "Hujan cenderung meningkat", "⛈️", ("Siapkan payung atau jas hujan. Hujan yang sebenarnya "
                                             "bisa lebih deras daripada angka perkiraan ini.")


# Kelas intensitas hujan per jam (mm/jam)
KELAS_JAM = [(0.1, 0, "Tidak hujan"), (5, 1, "Ringan"), (10, 2, "Sedang"), (20, 3, "Lebat"), (np.inf, 4, "Sangat lebat")]
# Kelas akumulasi hujan harian BMKG (mm/hari)
KELAS_HARI = [(0.5, 0, "Tidak hujan"), (20, 1, "Ringan"), (50, 2, "Sedang"), (100, 3, "Lebat"), (np.inf, 4, "Sangat lebat/ekstrem")]
# Asumsi prototipe untuk kelas elevasi (BUKAN ambang baku)
ELEV_RULES = [(5, 1, "dataran sangat rendah"), (10, 0, "dataran rendah"), (np.inf, -1, "dataran lebih tinggi")]
_RENDAH = ("Rendah", "#2f855a", "🟢", ["Kondisi aman. Tetap pantau perkembangan cuaca."])
_SEDANG = ("Sedang", "#b7791f", "🟡", ["Waspadai genangan di jalan atau gang yang rendah.",
                                        "Hindari parkir kendaraan di cekungan atau dekat saluran air.",
                                        "Bersihkan selokan di sekitar rumah bila tersumbat."])
_TINGGI = ("Tinggi", "#c05621", "🟠", ["Hindari melintasi genangan, terutama yang arusnya deras atau dalamnya tidak terlihat.",
                                        "Pindahkan barang elektronik dan dokumen penting ke tempat yang lebih tinggi.",
                                        "Pantau informasi resmi dari BMKG dan BPBD Kota Surabaya."])
_SANGAT = ("Sangat tinggi", "#c53030", "🔴", ["Siapkan tas berisi dokumen penting, obat, dan senter.",
                                              "Hindari bepergian ke daerah rendah dan matikan listrik bila air mulai masuk rumah.",
                                              "Ikuti arahan petugas. Dalam keadaan darurat hubungi 112."])
RISK_LABEL = {0: _RENDAH, 1: _RENDAH, 2: _SEDANG, 3: _TINGGI, 4: _SANGAT, 5: _SANGAT}


def kelas(v, rules):
    for batas, skor, nama in rules:
        if v < batas:
            return skor, nama
    return rules[-1][1], rules[-1][2]


def indikator_risiko(akum24, maks_jam, prediksi_t1, elev):
    s24, n24 = kelas(akum24 + prediksi_t1, KELAS_HARI)
    sj, nj = kelas(max(maks_jam, prediksi_t1), KELAS_JAM)
    s_hujan = max(s24, sj)
    s_elev, n_elev = kelas(elev, ELEV_RULES)
    skor = 0 if s_hujan == 0 else int(np.clip(s_hujan + s_elev, 0, 5))
    return {"skor": skor, "s24": (s24, n24), "sj": (sj, nj), "s_hujan": s_hujan, "elev": (s_elev, n_elev)}


def plot_hujan(x_obs, y_obs, t_pred=None, y_pred=None, y_aktual=None, y_nwp=None, height=260):
    fig = go.Figure(go.Bar(x=x_obs, y=y_obs, marker_color="#6aa6d8", name="Hujan yang sudah turun"))
    if t_pred is not None:
        fig.add_trace(go.Bar(x=[t_pred], y=[y_pred], width=[3600 * 1000 * 0.8], marker_color="#e07a1f",
                             name="Perkiraan 1 jam lagi"))
    if y_aktual is not None:
        fig.add_trace(go.Scatter(x=[t_pred], y=[y_aktual], mode="markers", marker=dict(size=13, color="#1d3154", symbol="x"),
                                 name="Aktual (data historis)"))
    if y_nwp is not None:
        fig.add_trace(go.Scatter(x=[t_pred], y=[y_nwp], mode="markers", marker=dict(size=12, color="#6b46c1", symbol="diamond"),
                                 name="Prakiraan numerik Open-Meteo"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=5), paper_bgcolor="white", plot_bgcolor="white",
                      barmode="overlay", legend=dict(orientation="h", y=-0.25),
                      xaxis=dict(tickformat="%d/%m %H:%M", showgrid=False), yaxis=dict(title="mm/jam", gridcolor="#edf1f6"))
    return fig


# ---------------------------------------------------------------- header
model = load_model()
meta = model.meta
st.markdown("""
<div class="hero">
 <div class="brand">HYDROWATCH SURABAYA</div>
 <h1>Perkiraan Hujan 1 Jam Lagi<br>& Risiko Banjir Surabaya</h1>
 <p>Cek perkiraan hujan untuk satu jam ke depan dan gambaran risiko genangan di daerahmu.
 Perkiraan dibuat oleh kecerdasan buatan (AI) yang belajar dari data cuaca Surabaya beberapa tahun terakhir.</p>
</div>
""", unsafe_allow_html=True)

with st.expander("📖 Cara membaca aplikasi ini (3 langkah)", expanded=True):
    st.markdown("""
1. **Buka tab "Hujan 1 jam lagi"** lalu tekan tombol **Lihat perkiraan hujan**.
   Aplikasi mengambil data cuaca terbaru Surabaya secara otomatis.
2. **Baca kartu biru**: ikon dan kalimat besar menunjukkan perkiraan hujan untuk satu jam ke depan
   (🌤️ kemungkinan tidak hujan · 🌦️ mungkin gerimis · 🌧️ hujan ringan · ⛈️ hujan cenderung meningkat).
3. **Buka tab "Risiko banjir"**, pilih daerahmu, lalu lihat warnanya
   (🟢 rendah · 🟡 sedang · 🟠 tinggi · 🔴 sangat tinggi) beserta saran yang sebaiknya dilakukan.
""")

tab_pred, tab_risk, tab_cuaca = st.tabs(
    ["🌧️ Hujan 1 jam lagi", "🌊 Risiko banjir", "🌦️ Cuaca kota lain"])

# ================================================================ TAB 1: prediksi LSTM
with tab_pred:
    W = model.window
    hv = meta["hourly_vars"]
    st.caption("Aplikasi membaca kondisi cuaca Surabaya selama 24 jam terakhir (hujan, suhu, kelembapan, angin, awan, "
               "tekanan udara), lalu memperkirakan hujan untuk satu jam ke depan.")
    if st.button("Lihat perkiraan hujan", width="stretch"):
        try:
            with st.spinner("Mengambil data cuaca terbaru..."):
                raw, info = fetch_recent(meta["latitude"], meta["longitude"], tuple(hv))
            now = pd.Timestamp.now(tz=TZ).floor("h").tz_localize(None)
            past = raw[raw.time <= now].dropna(subset=hv)
            inp = past.tail(W)
            y, t_target = model.prediksi_jam_berikutnya(inp)
            nwp = raw.loc[raw.time == t_target, "precipitation"]
            st.session_state.pred = {
                "inp": inp, "y": y, "t": t_target, "info": info,
                "nwp": float(nwp.iloc[0]) if len(nwp) and pd.notna(nwp.iloc[0]) else None,
                "akum24": float(inp.precipitation.sum()), "maks3": float(inp.precipitation.tail(3).max()),
            }
        except Exception as e:
            st.error(f"Data cuaca terbaru belum dapat diambil. Coba lagi beberapa saat lagi. ({type(e).__name__})")

    p = st.session_state.get("pred")
    if p:
        label, icon, saran = label_kecenderungan(p["y"])
        last = p["inp"].iloc[-1]
        st.markdown(f"""
        <div class="weather-card">
          <div class="loc">📍 Kota Surabaya</div>
          <div class="current">
            <div><div class="condition"><span class="badge">Perkiraan untuk pukul {p['t']:%H:00} WIB · {tgl_id(p['t'])}</span></div>
            <div class="temp" style="font-size:34px;line-height:1.15">{label}</div>
            <div class="condition" style="margin-top:8px">{saran}</div></div>
            <div class="weather-icon">{icon}</div>
          </div>
          <div class="substats">
            <div class="stat"><b>{p['y']:.1f} mm</b><span>Perkiraan curah hujan 1 jam lagi</span></div>
            <div class="stat"><b>{p['akum24']:.1f} mm</b><span>Hujan 24 jam terakhir</span></div>
            <div class="stat"><b>{last['temperature_2m']:.1f} °C</b><span>Suhu saat ini</span></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.caption("Patokan membaca angka (mm per jam): di bawah 1 mm = gerimis sampai hujan ringan · 5–10 mm = hujan sedang · "
                   "di atas 10 mm = hujan lebat.")
        st.warning("**Perlu diketahui:** ini hanya perkiraan, bukan kepastian. Aplikasi ini sering **meremehkan hujan deras** "
                   "dan kadang **terlambat** menangkap awal hujan. Jadi, kalau langit sudah gelap, jangan menunggu aplikasi; "
                   "ikuti informasi resmi BMKG.")
        st.markdown("**Grafik hujan**: batang biru = hujan yang sudah turun, batang oranye = perkiraan 1 jam lagi.")

        st.plotly_chart(plot_hujan(p["inp"].time, p["inp"].precipitation, p["t"], p["y"], None, None),
                        width="stretch", config={"displayModeBar": False})
        with st.expander("Ingin membandingkan?"):
            if p.get("nwp") is not None:
                st.write(f"Prakiraan cuaca dari Open-Meteo untuk jam yang sama: **{p['nwp']:.1f} mm**.")
            st.write("Perkiraan berlaku untuk Kota Surabaya secara umum. Kondisi di tiap kelurahan bisa berbeda.")
    else:
        st.info("Tekan tombol **Lihat perkiraan hujan** di atas.")


# ================================================================ TAB 2: indikator risiko
with tab_risk:
    st.markdown('<div class="section">Seberapa besar risiko genangan/banjir di daerahmu?</div>', unsafe_allow_html=True)
    st.caption("Dihitung dari dua hal: **banyaknya hujan** (yang sudah turun dan perkiraan 1 jam lagi) dan "
               "**ketinggian daerah**. Ini gambaran kasar, bukan peringatan resmi.")

    lok = st.radio("Daerah yang ingin dicek", ["Surabaya (umum)", "Cari nama daerah", "Masukkan koordinat"],
                   horizontal=True)
    lat, lon = meta["grid_cell"]
    nama_lok = "Surabaya"
    if lok == "Cari nama daerah":
        q = st.text_input("Ketik nama kecamatan/kelurahan di Surabaya (mis. Rungkut, Gubeng)", "Gubeng")
        try:
            hasil = [r for r in geocode(q.strip()) if -7.40 <= r["latitude"] <= -7.15 and 112.55 <= r["longitude"] <= 112.90]
        except Exception:
            hasil = []
            st.error("Pencarian daerah sedang tidak bisa dilakukan. Coba lagi nanti.")
        if hasil:
            i = st.selectbox("Pilih yang dimaksud", range(len(hasil)),
                             format_func=lambda k: f"{hasil[k]['name']} — {hasil[k].get('admin2', '')}")
            lat, lon, nama_lok = hasil[i]["latitude"], hasil[i]["longitude"], hasil[i]["name"]
        else:
            st.info("Daerah tidak ditemukan di Surabaya; memakai Surabaya secara umum.")
    elif lok == "Masukkan koordinat":
        c1, c2 = st.columns(2)
        lat = c1.number_input("Lintang", value=float(lat), min_value=-7.40, max_value=-7.15, format="%.4f")
        lon = c2.number_input("Bujur", value=float(lon), min_value=112.55, max_value=112.90, format="%.4f")
        nama_lok = f"{lat:.3f}; {lon:.3f}"

    try:
        elev = fetch_elevation(round(lat, 4), round(lon, 4))
        elev_ok = True
    except Exception:
        elev, elev_ok = 6.0, False

    p = st.session_state.get("pred")
    if p:
        akum, maks, yp = p["akum24"], p["maks3"], p["y"]
    else:
        akum, maks, yp = 0.0, 0.0, 0.0
        st.info("Belum ada data hujan. Tekan **Lihat perkiraan hujan** di tab \"Hujan 1 jam lagi\" terlebih dahulu, "
                "atau isi angka sendiri di bagian simulasi di bawah.")

    with st.expander("🔧 Ubah angka sendiri (simulasi)"):
        if not elev_ok:
            st.caption("Ketinggian daerah tidak dapat diambil otomatis; nilai awal 6 m.")
        elev = st.number_input("Ketinggian daerah dari permukaan laut (meter)", value=float(elev), step=0.5)
        c1, c2, c3 = st.columns(3)
        akum = c1.number_input("Hujan 24 jam terakhir (mm)", value=float(round(akum, 1)), min_value=0.0, step=1.0)
        maks = c2.number_input("Hujan terderas 3 jam terakhir (mm/jam)", value=float(round(maks, 1)), min_value=0.0, step=0.5)
        yp = c3.number_input("Perkiraan hujan 1 jam lagi (mm)", value=float(round(yp, 2)), min_value=0.0, step=0.1)

    r = indikator_risiko(akum, maks, yp, elev)
    nama, warna, ikon, saran = RISK_LABEL[r["skor"]]
    hujan_txt = r["s24"][1].lower() if r["s24"][0] >= r["sj"][0] else r["sj"][1].lower()
    st.markdown(f"""
    <div class="risk" style="background:{warna}">
      <p>RISIKO GENANGAN/BANJIR · {nama_lok.upper()}</p><h2>{ikon} {nama}</h2>
      <p>Hujan: {hujan_txt} · Daerah: {r['elev'][1]} (sekitar {elev:.0f} m di atas permukaan laut)</p>
    </div>""", unsafe_allow_html=True)
    st.markdown("**Apa yang sebaiknya dilakukan?**\n" + "\n".join(f"- {x}" for x in saran))

    with st.expander("Bagaimana tingkat risiko ini dihitung?"):
        st.markdown("""
- **Makin banyak hujan, makin tinggi risikonya.** Yang dihitung adalah hujan 24 jam terakhir ditambah perkiraan 1 jam lagi,
  serta hujan terderas dalam 3 jam terakhir.
- **Makin rendah daerahnya, makin tinggi risikonya.** Daerah di bawah 5 m dinaikkan satu tingkat, sedangkan daerah 10 m ke atas diturunkan satu tingkat.
- **Kalau tidak hujan, risikonya selalu rendah.**

Belum diperhitungkan: kondisi selokan dan saluran air, pasang air laut (penting untuk Surabaya utara dan timur),
banyaknya lahan yang tertutup beton, dan hujan kiriman dari daerah lain. Karena itu, kondisi nyata bisa berbeda.
        """)

# ================================================================ TAB 3: cuaca wilayah lain
with tab_cuaca:
    st.caption("Lihat cuaca per jam untuk kota/kabupaten lain di Indonesia. Bagian ini hanya menampilkan data cuaca, "
               "tanpa perkiraan hujan 1 jam lagi dan tanpa risiko banjir.")

    @st.cache_data(ttl=1800, show_spinner=False)
    def weather(lat, lon, day, tz):
        d = datetime.strptime(day, "%Y-%m-%d").date()
        # Archive API tertinggal beberapa hari; tanggal dekat hari ini diambil dari Forecast API.
        url = ARCHIVE if d < date.today() - timedelta(days=7) else FORECAST
        js = _get(url, {"latitude": lat, "longitude": lon,
                        "hourly": "precipitation,rain,temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover",
                        "start_date": day, "end_date": day, "timezone": tz})
        h = js.get("hourly", {})
        if not h or "time" not in h:
            raise RuntimeError("Data per jam tidak tersedia.")
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"])
        return df, ("Riwayat cuaca" if d <= date.today() else "Prakiraan cuaca")

    a, b2 = st.columns([1.5, 1])
    place = a.text_input("Lokasi", "Surabaya", placeholder="Kota atau kabupaten")
    day = b2.date_input("Tanggal", value=date.today(), max_value=date.today() + timedelta(days=15), key="day_cuaca")
    hour = st.select_slider("Pilih jam", options=list(range(24)), value=datetime.now().hour, format_func=lambda x: f"{x:02d}:00")
    if st.button("Cari lokasi", width="stretch"):
        try:
            st.session_state.locs = geocode(place.strip())
            st.session_state.wres = None
            if not st.session_state.locs:
                st.error("Lokasi tidak ditemukan. Coba nama kota/kabupaten lain.")
        except Exception as e:
            st.error(f"Gagal mencari lokasi: {e}")
    if st.session_state.get("locs"):
        opts = st.session_state.locs
        chosen = st.selectbox("Pastikan lokasi yang dimaksud", range(len(opts)),
                              format_func=lambda i: f"{opts[i].get('name', '')} — {opts[i].get('admin1', '')}")
        if st.button("Tampilkan cuaca", width="stretch"):
            loc = opts[chosen]
            try:
                df, kind = weather(loc["latitude"], loc["longitude"], day.strftime("%Y-%m-%d"), loc.get("timezone", TZ))
                st.session_state.wres = {"df": df, "loc": loc, "kind": kind, "day": day, "hour": hour}
            except Exception as e:
                st.error(f"Data belum dapat diambil: {e}")
    res = st.session_state.get("wres")
    if res:
        df, loc = res["df"], res["loc"]
        sel = df[df.time.dt.hour == res["hour"]]
        row = sel.iloc[0] if not sel.empty else None
        g = lambda k: row[k] if row is not None else np.nan
        temp, rain, hum, wind = g("temperature_2m"), g("precipitation"), g("relative_humidity_2m"), g("wind_speed_10m")
        icon = "⛈️" if pd.notna(rain) and rain >= 5 else ("🌧️" if pd.notna(rain) and rain > 0 else "🌤️")
        fmt = lambda v, f: f.format(v) if pd.notna(v) else "--"
        st.markdown(f"""
        <div class="weather-card">
          <div class="loc">📍 {loc.get('name', '')} · {loc.get('admin1', 'Indonesia')}</div>
          <div class="current">
            <div><div class="condition">{res['kind']} · {res['day']:%d %B %Y} · {res['hour']:02d}:00</div>
            <div class="temp">{fmt(temp, '{:.0f}')}<small>°C</small></div>
            <div class="condition">{'Hujan' if pd.notna(rain) and rain > 0 else 'Cerah / berawan'}</div></div>
            <div class="weather-icon">{icon}</div>
          </div>
          <div class="substats">
            <div class="stat"><b>{fmt(rain, '{:.1f} mm')}</b><span>Presipitasi/jam</span></div>
            <div class="stat"><b>{fmt(hum, '{:.0f}%')}</b><span>Kelembapan</span></div>
            <div class="stat"><b>{fmt(wind, '{:.1f} km/j')}</b><span>Kecepatan angin</span></div>
          </div>
        </div>""", unsafe_allow_html=True)
        rainfig = go.Figure(go.Bar(x=df.time, y=df.precipitation, marker_color="#6aa6d8"))
        rainfig.update_layout(height=200, margin=dict(l=10, r=10, t=5, b=5), paper_bgcolor="white", plot_bgcolor="white",
                              xaxis=dict(tickformat="%H:%M", dtick=3 * 3600, showgrid=False), yaxis=dict(title="mm", gridcolor="#edf1f6"))
        st.plotly_chart(rainfig, width="stretch", config={"displayModeBar": False})
        st.download_button("Unduh data cuaca (CSV)", df.to_csv(index=False).encode("utf-8"), "data_cuaca.csv", "text/csv")

with st.expander("ℹ️ Tentang aplikasi (istilah teknis)"):
    st.markdown("""
- **Model perkiraan hujan**: *Long Short-Term Memory* (LSTM), jenis jaringan saraf tiruan untuk data deret waktu.
  Model membaca 24 jam data per jam (presipitasi, suhu, kelembapan, angin, tutupan awan, tekanan permukaan, jam, dan hari dalam setahun)
  lalu memperkirakan presipitasi jam berikutnya (t+1).
- **Data**: Open-Meteo. Model dilatih dengan data historis (reanalisis) untuk satu titik grid Surabaya,
  sedangkan aplikasi memakai data terbaru dari Forecast API. Keduanya hasil model cuaca, bukan pengukuran stasiun.
- **Ketinggian daerah**: Copernicus DEM GLO-90 melalui Open-Meteo Elevation API.
- **Indikator risiko banjir**: berbasis aturan (*rule-based*), bukan keluaran AI. Kelas hujan harian mengikuti kategori BMKG
  (ringan 0,5–20; sedang 20–50; lebat 50–100; sangat lebat ≥ 100 mm/hari), kelas hujan per jam
  (ringan 0,1–5; sedang 5–10; lebat 10–20; sangat lebat ≥ 20 mm/jam). Koreksi ketinggian (< 5 m naik satu tingkat,
  ≥ 10 m turun satu tingkat) adalah asumsi pengembang dan belum dikalibrasi dengan catatan kejadian banjir.
- **Keterbatasan model**: cenderung meremehkan hujan deras dan dapat tertinggal dari awal hujan.
""")

st.markdown("""
<div class="note">Prototipe akademik. Data cuaca: <a href="https://open-meteo.com/" target="_blank">Open-Meteo</a> (CC BY 4.0), bukan layanan resmi BMKG.
Perkiraan hujan berlaku untuk Kota Surabaya secara umum dan bisa meleset; tingkat risiko banjir hanya gambaran kasar.
Untuk peringatan dini resmi, ikuti BMKG dan BPBD Kota Surabaya.</div>
""", unsafe_allow_html=True)
