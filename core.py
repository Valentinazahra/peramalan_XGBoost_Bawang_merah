"""Mesin XGBoost manual (regresi, squared error) sesuai lembar perhitungan Excel."""
import json, re
import numpy as np, pandas as pd, plotly.graph_objects as go

DEFAULT = dict(n_pohon=10, max_depth=1, eta=0.4, lam=1.0, gamma=0.0, rasio_latih=0.8, horizon=10)
FITUR = ["lag1", "lag2", "lag3", "lag5", "MA5", "hari_ke", "bulan", "selisih_hari"]

def baca(path):
    """CSV/TXT/Excel. Format lebar (tanggal sebagai judul kolom, mis. ekspor PIHPS) dibalik otomatis."""
    p = str(path)
    if p.lower().endswith((".xlsx", ".xls")):
        buku = pd.read_excel(p, sheet_name=None)
        df = buku["Data"] if "Data" in buku else next(iter(buku.values()))
    else:
        df = pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig")
    tgl = [c for c in df.columns if not pd.isna(tanggal(pd.Series([c]))[0])]
    if len(tgl) >= max(5, len(df.columns) // 2):
        lain = [c for c in df.columns if c not in tgl]
        nama = df[lain[-1]].astype(str) if lain else df.index.astype(str)
        w = df[tgl].T
        w.columns = pd.io.common.dedup_names(list(nama), False)
        df = w.rename_axis("Tanggal").reset_index()
    df.columns = [str(c) for c in df.columns]
    return df

def tanggal(s):
    if pd.api.types.is_datetime64_any_dtype(s): return s
    def satu(v):
        if isinstance(v, (int, float, np.number)): return pd.NaT
        if hasattr(v, "year"): return pd.Timestamp(v)
        t = re.sub(r"\s*([/-])\s*", r"\1", str(v).strip())
        t = re.sub(r"(?i)\b(mei|agu|agt|agustus|okt|oktober|des|desember|januari|februari|maret|juni|juli)\b",
                   lambda m: dict(mei="May", agu="Aug", agt="Aug", agustus="Aug", okt="Oct", oktober="Oct", des="Dec",
                                  desember="Dec", januari="Jan", februari="Feb", maret="Mar", juni="Jun", juli="Jul")[m[0].lower()], t)
        if not re.search(r"\d", t) or re.fullmatch(r"[\d.,]+", t): return pd.NaT
        return pd.to_datetime(t, dayfirst=not re.match(r"\d{4}", t), errors="coerce")
    return pd.to_datetime(s.map(satu), errors="coerce")

def angka(s):
    if pd.api.types.is_numeric_dtype(s): return s.astype(float)
    def satu(v):
        if isinstance(v, (int, float)): return float(v)
        t = re.sub(r"[^\d.,-]", "", re.sub(r"(?i)rp\.?", "", str(v)))
        if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", t): t = re.sub(r"[.,]", "", t)
        elif "," in t and "." in t:
            d = max(",.", key=t.rfind)
            t = t.replace("." if d == "," else ",", "").replace(d, ".")
        else: t = t.replace(",", ".")
        try: return float(t)
        except ValueError: return np.nan
    return s.map(satu).astype(float)

def tebak(df):
    skor = {c: tanggal(df[c].head(30)).notna().mean() for c in df}
    t = max(skor, key=skor.get)
    t = t if skor[t] > 0.6 else None
    num = [c for c in df if c != t and c.lower() not in ("no", "no.") and angka(df[c].head(30)).notna().mean() > 0.6]
    if not num: raise ValueError("Tidak ditemukan kolom angka pada data.")
    return t, next((c for c in num if "harga" in c.lower()), num[-1])

def baris_fitur(riwayat, t, t_lalu):
    h = {f"lag{k}": riwayat[-k] for k in (1, 2, 3, 5)}
    h.update(MA5=round(float(np.mean(riwayat[-5:])), 2), hari_ke=t.weekday() + 1, bulan=t.month, selisih_hari=(t - t_lalu).days)
    return h

def split_terbaik(X, r, lam, gamma):
    akar = r.sum() ** 2 / (len(r) + lam)
    kand, best = [], None
    for f in FITUR:
        urut = np.argsort(X[f].values, kind="stable")
        x, cs = X[f].values[urut], np.cumsum(r[urut])
        i = np.nonzero(np.diff(x))[0]
        if not len(i): continue
        nl, sl = i + 1, cs[i]
        nr, sr = len(r) - nl, cs[-1] - sl
        gain = sl**2 / (nl + lam) + sr**2 / (nr + lam) - akar - gamma
        k = pd.DataFrame({"Fitur": f, "Batas": (x[i] + x[i + 1]) / 2, "n kiri": nl, "n kanan": nr,
                          "Σr kiri": sl, "Σr kanan": sr, "Gain": gain})
        kand.append(k)
        b = k.loc[k["Gain"].idxmax()]
        if best is None or b["Gain"] > best["Gain"] + 1e-6: best = b
    return best, (pd.concat(kand) if kand else None), akar

def bangun(X, r, p, depth, log, jalur):
    b = None
    if depth < p["max_depth"] and len(r) > 1:
        b, kand, akar = split_terbaik(X, r, p["lam"], p["gamma"])
    if b is None or b["Gain"] <= 0:
        w = float(r.sum() / (len(r) + p["lam"]))
        log.append(dict(Simpul=jalur, Jenis="daun", n=len(r), **{"Σr": r.sum(), "w": w}))
        return w
    kiri = X[b["Fitur"]].values < b["Batas"]
    log.append(dict(Simpul=jalur, Jenis="split", n=len(r), Fitur=b["Fitur"], Batas=b["Batas"], Gain=b["Gain"],
                    Similarity=akar, kandidat=kand.nlargest(10, "Gain")))
    return (b["Fitur"], float(b["Batas"]), bangun(X[kiri], r[kiri], p, depth + 1, log, jalur + "-L"),
            bangun(X[~kiri], r[~kiri], p, depth + 1, log, jalur + "-R"))

def nilai(pohon, x):
    while isinstance(pohon, tuple):
        pohon = pohon[2] if x[pohon[0]] < pohon[1] else pohon[3]
    return pohon

def metrik(y, yh):
    e = y - yh
    nz = y != 0
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()),
                **{"MAPE (%)": (np.abs(e[nz] / y[nz])).mean() * 100 if nz.any() else np.nan})

def tgl_depan(t, n):
    d = t.diff().dropna().dt.days.median()
    if d <= 1: langkah = pd.offsets.BDay(1) if (t.dt.weekday < 5).all() else pd.Timedelta(days=1)
    elif 28 <= d <= 31: langkah = pd.DateOffset(months=1)
    else: langkah = pd.Timedelta(days=int(round(d)))
    out = [t.iloc[-1]]
    for _ in range(n): out.append(out[-1] + langkah)
    return out[1:]

def grafik(judul, *seri):
    f = go.Figure([go.Scatter(x=x, y=y, name=n, mode="lines") for n, x, y in seri])
    return f.update_layout(title=judul, hovermode="x unified", legend=dict(orientation="h"), colorway=["#5B2A5C", "#E8A33D", "#2A9D8F"], plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)")

def jalankan(df, kol_tgl, kol_nilai, p):
    p = {**DEFAULT, **p}
    for k in ("n_pohon", "max_depth", "horizon"): p[k] = int(p[k])
    if p["rasio_latih"] > 1: p["rasio_latih"] /= 100  # 80 dibaca 80%
    if not 0.5 <= p["rasio_latih"] <= 0.95: raise ValueError("Proporsi latih harus 0,5 sampai 0,95 (contoh 0,8).")
    t = tanggal(df[kol_tgl]) if kol_tgl else pd.Series(pd.date_range("2000-01-01", periods=len(df)))
    d = pd.DataFrame({"Tanggal": t.values, "y": angka(df[kol_nilai]).values})
    d = d.dropna().groupby("Tanggal", as_index=False)["y"].mean()
    if len(d) < 25: raise ValueError(f"Data valid hanya {len(d)} baris; minimal 25.")
    y = d["y"].tolist()
    F = pd.DataFrame([dict(Tanggal=d.Tanggal[i], y=y[i], **baris_fitur(y[:i], d.Tanggal[i], d.Tanggal[i - 1]))
                      for i in range(5, len(d))])
    n = int(len(F) * p["rasio_latih"] + 0.5)
    F["Set"] = np.where(np.arange(len(F)) < n, "Latih", "Uji")
    latih = F.Set == "Latih"
    ya = F.y.values
    base = ya[:n].mean()
    pred = np.full(len(F), base)
    rec = F.to_dict("records")
    pohon, logs, ringkas, riwayat, detail = [], [], [], [], F[["Tanggal", "Set", "y"]].assign(**{"ŷ0": pred.copy()})
    def evaluasi(k):
        riwayat.append({"Pohon": k, **{f"{a} latih": v for a, v in metrik(ya[latih], pred[latih]).items()},
                        **{f"{a} uji": v for a, v in metrik(ya[~latih], pred[~latih]).items()}})
    evaluasi(0)
    for k in range(1, p["n_pohon"] + 1):
        r = ya - pred
        log = []
        T = bangun(F[latih], r[:n], p, 0, log, "akar")
        pred = pred + p["eta"] * np.array([nilai(T, x) for x in rec])
        pohon.append(T); logs.append(log)
        detail[f"r{k}"], detail[f"ŷ{k}"] = r, pred.copy()
        a = log[0]
        ringkas.append({"Pohon": k, "Fitur": a.get("Fitur", "(daun)"), "Batas": a.get("Batas"), "Gain": a.get("Gain"),
                        "Daun (w)": ", ".join(f"{s['w']:.2f}" for s in log if s["Jenis"] == "daun")})
        evaluasi(k)
    hist, th, fc = y.copy(), d.Tanggal.iloc[-1], []
    for i, tb in enumerate(tgl_depan(d.Tanggal, p["horizon"]), 1):
        x = baris_fitur(hist, tb, th)
        yh = base + p["eta"] * sum(nilai(T, x) for T in pohon)
        fc.append(dict(Langkah=i, Tanggal=tb, Forecast=yh, **x))
        hist.append(yh); th = tb
    return dict(p=p, d=d, F=F, n=n, base=base, pred=pred, ringkas=pd.DataFrame(ringkas), logs=logs, pohon=pohon,
                eval=pd.DataFrame(riwayat), detail=detail, fc=pd.DataFrame(fc), dibuang=len(df) - len(d), nilai=kol_nilai)

def halaman(h):
    """Isi semua menu; dipakai bersama oleh Streamlit dan Colab (teks, tabel, grafik)."""
    p, d, F, n, ev, fc = h["p"], h["d"], h["F"], h["n"], h["eval"], h["fc"]
    uji, akhir = F.Set == "Uji", ev.iloc[-1]
    naif = metrik(F.y[uji].values, F.lag1[uji].values)
    hasil = pd.DataFrame({"Model": ["XGBoost latih", "XGBoost uji", "Acuan naif uji (harga sebelumnya)"],
                          **{m: [akhir[f"{m} latih"], akhir[f"{m} uji"], naif[m]] for m in naif}})
    return {
        "Dashboard Data": [f"**{len(d)}** baris valid ({h['dibuang']} baris kosong/ganda diringkas), {d.Tanggal.min():%d-%m-%Y} s.d. {d.Tanggal.max():%d-%m-%Y}",
                           d.y.describe().rename(h["nilai"]).reset_index(), grafik("Data historis", (h["nilai"], d.Tanggal, d.y)), d],
        "Data Latih & Uji": [f"Fitur dibentuk (5 baris awal dibuang): **{len(F)}** baris. Latih **{n}**, uji **{len(F)-n}** (kronologis).",
                             "### Data latih", F[~uji], "### Data uji", F[uji]],
        "Ringkasan Model": [f"XGBoost manual: **{p['n_pohon']} pohon**, kedalaman {p['max_depth']}, ŷ⁰ = **{h['base']:,.4f}**", h["ringkas"]],
        "Konfigurasi Model": [pd.DataFrame({"Parameter": list(p), "Nilai": list(p.values())}),
                              "Fitur: " + ", ".join(FITUR), f"```json\n{json.dumps(p, indent=2)}\n```"],
        "Evaluasi": [hasil, "Jika MAPE acuan naif lebih kecil, model belum mengungguli tebakan harga sebelumnya.",
                     grafik("RMSE per jumlah pohon", ("Latih", ev.Pohon, ev["RMSE latih"]), ("Uji", ev.Pohon, ev["RMSE uji"])), ev],
        "Aktual vs Prediksi": [grafik("Aktual vs prediksi", ("Aktual", F.Tanggal, F.y), ("Prediksi latih", F.Tanggal[~uji], h["pred"][~uji]),
                                      ("Prediksi uji", F.Tanggal[uji], h["pred"][uji]))],
        "Detail Pengujian": [F.loc[uji, ["Tanggal", "y"]].assign(Prediksi=h["pred"][uji], Error=F.y[uji] - h["pred"][uji],
                             **{"APE (%)": (F.y[uji] - h["pred"][uji]).abs() / F.y[uji].abs() * 100})],
        "Forecast": [grafik("Forecast", ("Aktual", d.Tanggal.tail(60), d.y.tail(60)), ("Forecast", fc.Tanggal, fc.Forecast)),
                     fc, "Forecast rekursif; hari libur nasional tidak diperhitungkan."],
    }

def jalan_metode(h, k):
    """Langkah hitung pohon ke-k, urutannya sama dengan Excel."""
    p = h["p"]
    out = [f"""**1.** ŷ⁰ = rata-rata y latih = {h['base']:,.4f}
**2.** Residual r{k} = y − ŷ{k-1}
**3.** Similarity = (Σr)² / (n + λ), λ = {p['lam']}
**4.** Batas = (xᵢ + xᵢ₊₁) / 2
**5.** Gain = Sim kiri + Sim kanan − Sim akar − γ, γ = {p['gamma']}
**6.** Daun w = Σr / (n + λ)
**7.** ŷ{k} = ŷ{k-1} + η·w, η = {p['eta']}""".replace("\n", "\n\n")]
    for s in h["logs"][k - 1]:
        if s["Jenis"] == "split":
            out += [f"### Simpul {s['Simpul']} (n={s['n']}): {s['Fitur']} < {s['Batas']:g}, Gain {s['Gain']:,.2f}, Similarity {s['Similarity']:,.2f}",
                    "10 kandidat split dengan Gain terbesar:", s["kandidat"]]
        else:
            out.append(f"**Daun {s['Simpul']}**: w = {s['Σr']:,.4f} / ({s['n']} + {p['lam']}) = **{s['w']:,.4f}**")
    cols = ["Tanggal", "Set", "y", f"ŷ{k-1}", f"r{k}", f"ŷ{k}"]
    return out + ["### Pembaruan prediksi per baris", h["detail"][cols]]