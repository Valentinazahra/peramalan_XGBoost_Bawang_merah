import io, json, os, tempfile
import pandas as pd, streamlit as st, core

st.set_page_config("Peramalan XGBoost", "🧅", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@400;500;700&display=swap');
html, body, .stApp, button, input {font-family:'DM Sans',sans-serif}
.stApp {background:#FBF7F4}
[data-testid=stSidebar] {background:#F2E7EE}
h1, h2, h3 {font-family:'DM Serif Display',serif !important; color:#3E1B40; font-weight:400 !important}
.hero {background:linear-gradient(120deg,#3E1B40 0%,#8E3469 70%,#C9507A 100%); color:#fff; padding:2.2rem 2.6rem; border-radius:20px; margin-bottom:1.2rem}
.hero h1 {color:#fff; font-size:2.6rem; margin:.3rem 0}
.hero p {opacity:.9; max-width:48rem; margin:0}
.tag {display:inline-block; background:#E8A33D; color:#3E1B40; font-weight:700; font-size:.72rem; letter-spacing:.08em; padding:.25rem .7rem; border-radius:99px}
.kpi {background:#fff; border-radius:14px; padding:.9rem 1.1rem; border-left:5px solid #E8A33D; box-shadow:0 2px 10px #3E1B4015}
.kpi small {color:#7A6A74; text-transform:uppercase; letter-spacing:.06em; font-size:.7rem}
.kpi b {display:block; font-size:1.55rem; color:#5B2A5C}
.kotak {background:#fff; border-radius:14px; padding:1.1rem 1.3rem; box-shadow:0 2px 10px #3E1B4012; height:100%}
</style>""", unsafe_allow_html=True)

MENU = ["🏠 Beranda", "📊 Dashboard Data", "🗂️ Data Latih & Uji", "🧩 Ringkasan Model", "⚙️ Konfigurasi Model", "✅ Evaluasi",
        "📈 Aktual vs Prediksi", "🔍 Detail Pengujian", "🔮 Forecast", "🌳 Jalan Metode", "⬇️ Unduh"]
CONTOH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contoh_data.csv")

def kartu(items):
    for c, (a, b) in zip(st.columns(len(items)), items):
        c.markdown(f'<div class="kpi"><small>{a}</small><b>{b}</b></div>', unsafe_allow_html=True)

def tampil(isi):
    for x in isi:
        if isinstance(x, str): st.markdown(x)
        elif isinstance(x, pd.DataFrame): st.dataframe(x, hide_index=True, use_container_width=True)
        else: st.plotly_chart(x, use_container_width=True)

sb = st.sidebar
sb.markdown("## 🧅 Peramalan XGBoost")
hal = sb.radio("Navigasi", MENU, label_visibility="collapsed")
sb.divider()
up = sb.file_uploader("Upload data (CSV / Excel)", type=["csv", "txt", "xlsx", "xls"])
if sb.button("Gunakan data contoh", use_container_width=True): st.session_state.contoh = True
if up: st.session_state.contoh = False
h, galat = None, None
if up or (st.session_state.get("contoh") and os.path.exists(CONTOH)):
    try:
        if up:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1]) as f:
                f.write(up.getvalue())
            path = f.name
        else: path = CONTOH
        df = core.baca(path)
        if up: os.unlink(path)
        t, v = core.tebak(df)
        kolom = ["(urutan baris)"] + list(df.columns)
        t = sb.selectbox("Kolom tanggal", kolom, kolom.index(t) if t else 0)
        v = sb.selectbox("Kolom yang diramal", list(df.columns), list(df.columns).index(v))
        with sb.expander("Pengaturan model", expanded=True):
            D = core.DEFAULT
            cfg = st.file_uploader("Muat konfigurasi (.json)", type="json")
            if cfg: D = {**D, **json.load(cfg)}
            p = dict(n_pohon=st.number_input("Jumlah pohon", 1, 500, D["n_pohon"]),
                     max_depth=st.number_input("max_depth", 1, 6, D["max_depth"]),
                     eta=st.number_input("η (learning rate)", 0.01, 1.0, float(D["eta"])),
                     lam=st.number_input("λ (lambda)", 0.0, 100.0, float(D["lam"])),
                     gamma=st.number_input("γ (gamma)", 0.0, value=float(D["gamma"])),
                     rasio_latih=st.slider("Proporsi data latih", 0.5, 0.95, float(D["rasio_latih"]), 0.05),
                     horizon=st.number_input("Horizon forecast", 1, 90, D["horizon"]))
        h = st.cache_data(core.jalankan)(df, None if t == kolom[0] else t, v, p)
    except Exception as e:
        galat = str(e)

if hal == MENU[0]:
    st.markdown("""<div class="hero"><span class="tag">GRADIENT BOOSTING · PERAMALAN DERET WAKTU</span>
    <h1>Peramalan Harga dengan XGBoost</h1>
    <p>Setiap langkah dihitung terbuka, dari residual, Similarity, Gain, sampai bobot daun, sama dengan lembar perhitungan manual. Upload data apa pun yang punya kolom tanggal dan angka.</p></div>""", unsafe_allow_html=True)
    if galat: st.error(f"Data tidak bisa diproses: {galat}")
    elif h:
        ev = h["eval"].iloc[-1]
        kartu([("Baris data", f"{len(h['d']):,}"), ("Rentang", f"{h['d'].Tanggal.min():%b %Y} – {h['d'].Tanggal.max():%b %Y}"),
               ("Jumlah pohon", h["p"]["n_pohon"]), ("MAPE uji", f"{ev['MAPE (%) uji']:.2f}%"), ("Forecast langkah 1", f"{h['fc'].Forecast.iloc[0]:,.0f}")])
    else: st.info("Mulai dari panel kiri: upload data Anda atau klik **Gunakan data contoh**.")
    a, b = st.columns(2)
    with a:
        st.markdown("### Alur metode")
        st.markdown("""1. **Fitur**: lag1, lag2, lag3, lag5, MA5, hari, bulan, selisih hari
2. **Pembagian** data latih dan uji secara kronologis
3. **Prediksi awal** ŷ⁰ = rata-rata data latih
4. **Residual** r = y − ŷ
5. **Cari split** dengan Gain terbesar, lalu hitung bobot daun
6. **Perbarui** prediksi, ulangi untuk setiap pohon
7. **Evaluasi** dengan MAE, RMSE, MAPE, lalu **forecast** rekursif""")
        st.markdown("### Cara memakai")
        st.markdown("Upload data → atur parameter → buka menu di kiri (Evaluasi, Forecast, Jalan Metode) → unduh hasil di menu Unduh.")
    with b:
        st.markdown("### Rumus utama")
        st.latex(r"\text{Similarity}=\frac{(\sum r_i)^2}{n+\lambda}")
        st.latex(r"\text{Gain}=Sim_{kiri}+Sim_{kanan}-Sim_{akar}-\gamma")
        st.latex(r"w=\frac{\sum r_i}{n+\lambda}\qquad \hat y^{(k)}=\hat y^{(k-1)}+\eta\,w")
        st.caption("λ = regularisasi, γ = ambang minimal Gain, η = learning rate.")
    st.stop()

if galat: st.error(f"Data tidak bisa diproses: {galat}"); st.stop()
if h is None: st.info("Upload data atau klik **Gunakan data contoh** di panel kiri."); st.stop()

nama = hal.split(" ", 1)[1]
st.markdown(f"## {nama}")
kartu([("Baris data", f"{len(h['d']):,}"), ("Jumlah pohon", h["p"]["n_pohon"]), ("max_depth", h["p"]["max_depth"]),
       ("MAPE uji", f"{h['eval'].iloc[-1]['MAPE (%) uji']:.2f}%"), ("RMSE uji", f"{h['eval'].iloc[-1]['RMSE uji']:,.0f}")])
st.write("")
halaman = core.halaman(h)
if nama in halaman: tampil(halaman[nama])
elif nama == "Jalan Metode":
    k = st.number_input("Tampilkan pohon ke-", 1, h["p"]["n_pohon"], 1)
    tampil(core.jalan_metode(h, k))
else:
    st.markdown("Unduh hasil analisis untuk laporan atau dokumentasi.")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        for s, d in {"Fitur": h["F"], "Ringkasan Pohon": h["ringkas"], "Evaluasi": h["eval"], "Hitung Pohon": h["detail"],
                     "Detail Pengujian": halaman["Detail Pengujian"][0], "Forecast": h["fc"]}.items():
            d.to_excel(w, sheet_name=s, index=False)
    c = st.columns(3)
    c[0].download_button("📥 Laporan lengkap (Excel)", buf.getvalue(), "hasil_xgboost.xlsx", use_container_width=True)
    c[1].download_button("📥 Forecast (CSV)", h["fc"].to_csv(index=False), "forecast.csv", use_container_width=True)
    c[2].download_button("📥 Konfigurasi (JSON)", json.dumps(h["p"], indent=2), "konfigurasi.json", use_container_width=True)