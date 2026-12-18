"""Tabloların, örnek vakaların, tek sayfalık rehberin ve proje raporunun yazımı.

Rapordaki sayısal ifadeler sonuç tablolarından üretilir; elle yazılmış sayı yoktur.
"""

from __future__ import annotations

import html
from datetime import date

import numpy as np
import pandas as pd

from . import analysis as an
from . import datasets as veri
from .config import (EKSIK_SUTUNLAR, KATEGORI_SIRASI, MEKANIZMA_ETIKET, MEKANIZMA_KISA, MEKANIZMALAR,
                     MODEL_ETIKET, VERI_ETIKET, YONTEM_ETIKET, YONTEMLER, Config)
from .errors import RaporHatasi, korumali
from .utils import oran_etiketi


# -------------------------------------------------------------- biçimlendirme
def _f(x, d=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def md_tablo(basliklar: list, satirlar: list) -> str:
    if not satirlar:
        return "_Bu tablo için veri yok._\n"
    cikti = ["| " + " | ".join(basliklar) + " |", "|" + "|".join(["---"] * len(basliklar)) + "|"]
    for s in satirlar:
        cikti.append("| " + " | ".join(str(h) for h in s) + " |")
    return "\n".join(cikti) + "\n"


def _kosul_etiketi(mek, oran):
    return f"{MEKANIZMA_KISA[mek]} %{oran_etiketi(oran)}"


def pivot_md(ozet: pd.DataFrame, deger: str, filtre: dict, cfg: Config, digits: int = 3) -> str:
    """Satırlar yöntem, sütunlar (eksiklik türü, oran); hücreler 'ort ± std'."""
    d = ozet.copy()
    for k, v in filtre.items():
        d = d[d[k] == v]
    if d.empty or deger + "_ort" not in d:
        return "_Bu tablo için veri yok._\n"
    kosullar = [(m, r) for m in cfg.mechanisms for r in cfg.rates]
    basliklar = ["Yöntem"] + [_kosul_etiketi(m, r) for m, r in kosullar]
    en_cok = int(d["n_gecerli"].max())
    satirlar = []
    for yontem in cfg.methods:
        satir = [YONTEM_ETIKET[yontem]]
        for m, r in kosullar:
            h = d[(d["method"] == yontem) & (d["mechanism"] == m) & (np.isclose(d["rate"], r))]
            if h.empty or not np.isfinite(h[deger + "_ort"].iloc[0]):
                satir.append("-")
                continue
            ort, std, n = h[deger + "_ort"].iloc[0], h[deger + "_std"].iloc[0], int(h["n_gecerli"].iloc[0])
            metin = f"{ort:.{digits}f}" + (f" ± {std:.{digits}f}" if np.isfinite(std) else "")
            if n < en_cok:
                metin += f" (n={n})"
            satir.append(metin)
        satirlar.append(satir)
    return md_tablo(basliklar, satirlar)


# ---------------------------------------------------------------- tablo dosyaları
def tablolari_yaz(t: dict, v: dict, cfg: Config) -> list:
    yazilan = []
    with korumali("tablo dosyalarının yazımı", RaporHatasi, cozum="sonuclar/tablolar klasörüne yazma iznini kontrol edin."):
        cfg.tablo_dizin.mkdir(parents=True, exist_ok=True)
        for ad, df in t.items():
            yol = cfg.tablo_dizin / f"tablo_{ad}.csv"
            df.to_csv(yol, index=False, encoding="utf-8-sig")
            yazilan.append(yol)
        for ad in ("imp", "model", "ref"):
            yol = cfg.tablo_dizin / f"ham_{ad}.csv"
            v[ad].to_csv(yol, index=False, encoding="utf-8-sig")
            yazilan.append(yol)
        yol = cfg.tablo_dizin / "ham_onem_uzun.csv"
        v["uzun"].to_csv(yol, index=False, encoding="utf-8-sig")
        yazilan.append(yol)
    return yazilan


def tablolar_md(t: dict, cfg: Config) -> str:
    """Raporun bulgular bölümünde kullanılan pivot tablolar."""
    b = []
    n = 0

    def baslik(metin):
        nonlocal n
        n += 1
        b.append(f"**Tablo {n}.** {metin}\n")

    for ds in cfg.datasets:
        baslik(f"{VERI_ETIKET[ds]}: eksiksiz veriyle eğitilen referans modellerin başarımı (test kümesi, ort ± std).")
        r = t["referans"][t["referans"]["dataset"] == ds]
        b.append(md_tablo(["Model", "Doğruluk", "F1", "ROC-AUC"], [
            [MODEL_ETIKET[x["model"]], f"{_f(x['accuracy_ort'])} ± {_f(x['accuracy_std'])}",
             f"{_f(x['f1_ort'])} ± {_f(x['f1_std'])}", f"{_f(x['roc_auc_ort'])} ± {_f(x['roc_auc_std'])}"]
            for _, x in r.iterrows()]))
    for ds in cfg.datasets:
        baslik(f"{VERI_ETIKET[ds]}: sayısal sütunlarda doldurma hatası (normalleştirilmiş MAE, test hücreleri; düşük iyi).")
        b.append(pivot_md(t["doldurma_hatasi"], "nmae_test", {"dataset": ds}, cfg))
        baslik(f"{VERI_ETIKET[ds]}: kategorik sütunlarda doğru doldurulan hücre oranı (test hücreleri; yüksek iyi).")
        b.append(pivot_md(t["doldurma_hatasi"], "cat_acc_test", {"dataset": ds}, cfg))
    for ds in cfg.datasets:
        for model in cfg.models:
            for deger, ad in (("acc_loss", "doğruluk kaybı"), ("f1_loss", "F1 kaybı")):
                baslik(f"{VERI_ETIKET[ds]} · {MODEL_ETIKET[model]}: referansa göre {ad} (düşük iyi).")
                b.append(pivot_md(t["basarim_kaybi"], deger, {"dataset": ds, "model": model}, cfg))
    for ds in cfg.datasets:
        for model in cfg.models:
            baslik(f"{VERI_ETIKET[ds]} · {MODEL_ETIKET[model]}: referans ile ilk {cfg.top_k} özniteliğin ortak sayısı (yüksek iyi, en çok {cfg.top_k}).")
            b.append(pivot_md(t["onem_degisimi"], "top5_overlap", {"dataset": ds, "model": model}, cfg, 2))
    for ds in cfg.datasets:
        baslik(f"{VERI_ETIKET[ds]}: doldurma süresi, saniye (eğitim kümesinde uyarlama ve dönüştürme + test dönüştürme).")
        b.append(pivot_md(t["sure"], "imp_suresi", {"dataset": ds}, cfg, 4))
    return "\n".join(b)


# ------------------------------------------------------------------ örnek vakalar
def ornekler(v: dict, t: dict, cfg: Config) -> dict:
    top1 = an.top1_degisimleri(v["model"])
    ters = pd.concat([an.siralama_tersinmeleri(v["model"], m, cfg.siralama_tolerans)
                      for m in ("f1_loss", "acc_loss")], ignore_index=True)
    return {"top1": top1, "ters": ters}


def _kosul_metni(c) -> str:
    model, mek, oran = c
    return f"{MODEL_ETIKET[model]}, {MEKANIZMA_KISA[mek]} %{oran_etiketi(oran)}"


def ornekler_md(o: dict, cfg: Config, en_cok: int = 10) -> str:
    cikti = []
    top1 = o["top1"]
    cikti.append("### En önemli özniteliğin değiştiği durumlar\n")
    if top1.empty:
        cikti.append("Hiçbir kurulumda en önemli öznitelik referanstan farklı çıkmadı.\n")
    else:
        satirlar = []
        for _, x in top1.head(en_cok).iterrows():
            satirlar.append([VERI_ETIKET[x["dataset"]], MODEL_ETIKET[x["model"]],
                             _kosul_etiketi(x["mechanism"], x["rate"]), YONTEM_ETIKET[x["method"]],
                             x["referans_top1"], x["yontem_top1"], f"{x['degisen_tohum']}/{x['toplam_tohum']}"])
        cikti.append(md_tablo(["Veri seti", "Model", "Eksiklik", "Yöntem", "Referansta 1. öznitelik",
                               "Yöntemde 1. öznitelik", "Değişen tohum"], satirlar))
    cikti.append("\n### Başarım sıralamasının tersine döndüğü durumlar\n")
    cikti.append("Fark, ikinci yöntemin kaybından birincinin kaybının çıkarılmasıyla bulunur; pozitif değer birinci yöntemin "
                 "daha iyi olduğunu gösterir. Yalnızca tek bir faktör (oran, eksiklik türü ya da model) değişirken işaretin "
                 "değiştiği, farkın hem toleransı hem standart hatayı aştığı çiftler listelenmiştir.\n")
    ters = o["ters"]
    if ters.empty:
        cikti.append("Bu eşiklerde sıralama tersinmesi bulunmadı.\n")
    else:
        satirlar = []
        for _, x in ters.sort_values("skor", ascending=False).head(en_cok).iterrows():
            satirlar.append([VERI_ETIKET[x["dataset"]], "F1" if x["metrik"] == "f1_loss" else "Doğruluk",
                             f"{YONTEM_ETIKET[x['yontem_a']]} / {YONTEM_ETIKET[x['yontem_b']]}", x["faktor"],
                             f"{_kosul_metni(x['kosul_1'])}: {x['fark_1']:+.3f}",
                             f"{_kosul_metni(x['kosul_2'])}: {x['fark_2']:+.3f}"])
        cikti.append(md_tablo(["Veri seti", "Ölçüt", "Yöntem çifti", "Değişen faktör", "Koşul 1 (fark)", "Koşul 2 (fark)"],
                              satirlar))
    return "\n".join(cikti)


# ---------------------------------------------------------------- bulgu cümleleri
def _en_iyi(df, deger, kucuk=True):
    d = df.dropna(subset=[deger])
    if d.empty:
        return None
    i = d[deger].idxmin() if kucuk else d[deger].idxmax()
    return d.loc[i]


def bulgu_cumleleri(t: dict, o: dict, rehber: pd.DataFrame, cfg: Config) -> list:
    c = []
    yuksek = max(cfg.rates)
    ad = lambda m: YONTEM_ETIKET[m]  # noqa: E731

    for ds in cfg.datasets:
        for mek in cfg.mechanisms:
            d = t["doldurma_hatasi"]
            d = d[(d["dataset"] == ds) & (d["mechanism"] == mek) & np.isclose(d["rate"], yuksek)]
            en = _en_iyi(d, "nmae_test_ort")
            ort = d[d["method"] == "mean"]
            if en is not None and not ort.empty:
                c.append(f"{VERI_ETIKET[ds]}, {MEKANIZMA_ETIKET[mek].lower()} eksiklik %{oran_etiketi(yuksek)}: sayısal sütunlarda "
                         f"doldurma hatası en düşük {ad(en['method'])} yönteminde ({_f(en['nmae_test_ort'])}); "
                         f"ortalama doldurmada {_f(ort['nmae_test_ort'].iloc[0])}.")
    sayac = []
    d = t["doldurma_hatasi"]
    for (ds, mek, oran), g in d.groupby(["dataset", "mechanism", "rate"]):
        ort = g[g["method"] == "mean"]["nmae_test_ort"]
        for m in an.GELISMIS:
            x = g[g["method"] == m]["nmae_test_ort"]
            if len(ort) and len(x) and np.isfinite(ort.iloc[0]) and np.isfinite(x.iloc[0]):
                sayac.append((m, x.iloc[0] < ort.iloc[0]))
    if sayac:
        for m in an.GELISMIS:
            s = [k for mm, k in sayac if mm == m]
            if s:
                c.append(f"{ad(m)}, sayısal sütunlarda ortalama doldurmadan {sum(s)}/{len(s)} koşulda daha düşük hata verdi.")

    b = t["basarim_kaybi"]
    for ds in cfg.datasets:
        g = b[b["dataset"] == ds].groupby("method")["f1_loss_ort"].mean().dropna()
        if len(g):
            en = g.idxmin()
            c.append(f"{VERI_ETIKET[ds]}: tüm koşullar ve modeller üzerinden ortalama F1 kaybı en düşük {ad(en)} ({_f(g[en])}), "
                     f"en yüksek {ad(g.idxmax())} ({_f(g.max())}).")
    if len(rehber):
        oran = float(rehber["basit_yeterli"].mean())
        c.append(f"{len(rehber)} (veri seti, eksiklik türü, oran) kombinasyonunun %{oran * 100:.0f}'inde en iyi basit yöntem, "
                 f"en iyi yöntemden F1 kaybı bakımından {cfg.rehber_tolerans:.2f} ya da standart hata eşiği içinde kaldı.")

    ob = t["onem_degisimi"].dropna(subset=["top5_overlap_ort"])
    for m in cfg.methods:
        g = ob[ob["method"] == m]
        if len(g):
            c.append(f"{ad(m)}: referans ile ilk {cfg.top_k} ortak öznitelik sayısı ortalama {_f(g['top5_overlap_ort'].mean(), 2)}; "
                     f"en düşük koşulda {_f(g['top5_overlap_ort'].min(), 2)}.")
    s = t["sure"]
    for ds in cfg.datasets:
        g = s[s["dataset"] == ds].groupby("method")["imp_suresi_ort"].mean()
        if "mean" in g and g["mean"] > 0:
            for m in an.GELISMIS:
                if m in g:
                    c.append(f"{VERI_ETIKET[ds]}: {ad(m)} ortalama {_f(g[m], 3)} sn, ortalama doldurma {g['mean']:.4f} sn "
                             f"(yaklaşık {g[m] / g['mean']:.0f} kat).")
    top1 = o["top1"]
    c.append(f"{len(top1)} kurulumda en az bir tohumda en önemli öznitelik referanstan farklı çıktı."
             if len(top1) else "Hiçbir kurulumda en önemli öznitelik değişmedi.")
    c.append(f"Sıralama tersinmesi koşullarını sağlayan {len(o['ters'])} yöntem çifti bulundu."
             if len(o["ters"]) else "Tanımlı eşiklerde sıralama tersinmesi bulunmadı.")
    bas = t["basarisiz"]
    if len(bas):
        c.append(f"{int(bas['adet'].sum())} yöntem-tohum denemesi tamamlanamadı (ayrıntı: tablo_basarisiz.csv); "
                 f"bunlar ortalamalara girmemiştir.")
    return c


# ------------------------------------------------------------------------- rehber
def rehber_md(t: dict, rehber: pd.DataFrame, cfg: Config) -> str:
    ad = lambda m: YONTEM_ETIKET[m]  # noqa: E731
    s = ["# Eksik Veri Doldurma Yöntemi Seçim Rehberi\n",
         "Soru: hangi durumda basit doldurma yeterlidir, hangi durumda daha gelişmiş bir yöntem kullanılmalıdır?\n",
         "## Bu çalışmadaki kural\n",
         f"Her koşulda modeller ve tohumlar üzerinden ortalama F1 kaybı hesaplanır (satır silme öneri adayı değildir, yalnızca kıyas için gösterilir). En iyi basit yöntem (ortalama/mod, "
         f"ortalama + gösterge), en iyi yöntemden en fazla {cfg.rehber_tolerans:.2f} (ya da en iyi yöntemin standart hatası, hangisi "
         f"büyükse) kadar geride ise basit doldurma yeterli sayılır.\n"]
    for ds in cfg.datasets:
        s.append(f"### {VERI_ETIKET[ds]}\n")
        satirlar = []
        for _, x in rehber[rehber["dataset"] == ds].iterrows():
            satirlar.append([_kosul_etiketi(x["mechanism"], x["rate"]), ad(x["oneri"]),
                             "evet" if x["basit_yeterli"] else "hayır", ad(x["en_iyi"]), _f(x["en_iyi_f1_kaybi"]),
                             _f(x["listwise_f1_kaybi"])])
        s.append(md_tablo(["Koşul", "Önerilen yöntem", "Basit yeterli mi", "En düşük kayıplı yöntem", "O yöntemin F1 kaybı",
                           "Satır silme F1 kaybı (kıyas)"], satirlar))
    if len(rehber):
        s.append("## Genel çıkarımlar\n")
        s.append(f"- Basit doldurmanın yeterli olduğu koşul oranı: %{rehber['basit_yeterli'].mean() * 100:.0f}.")
        for mek in cfg.mechanisms:
            g = rehber[rehber["mechanism"] == mek]
            s.append(f"- {MEKANIZMA_ETIKET[mek]} eksiklikte basit yöntem yeterli oranı: %{g['basit_yeterli'].mean() * 100:.0f}.")
        lw = rehber["listwise_f1_kaybi"].dropna()
        if len(lw):
            s.append(f"- Satır silmenin ortalama F1 kaybı {lw.mean():.3f}; her koşuldaki en iyi imputasyon yönteminin ortalaması "
                     f"{rehber['en_iyi_f1_kaybi'].mean():.3f}. Satır silme öneri adayı değildir; eksiklik oranı arttıkça eğitim kümesi küçülür "
                     "ve yöntem uygulanamaz hale gelebilir.")
        sira = t["ortalama_siralama"]
        if len(sira):
            g = sira.groupby("method")[["sira_sayisal_hata", "sira_top5"]].mean()
            s.append("- Ortalama sıralama (1 en iyi): sayısal doldurma hatasında " +
                     ", ".join(f"{ad(m)} {g.loc[m, 'sira_sayisal_hata']:.2f}" for m in cfg.methods if m in g.index) + ".")
    s.append("\n## Uygulama notları\n")
    s.append("- Doldurmayı yalnızca eğitim verisinde öğrenin ve Pipeline içinde tutun; aksi halde test bilgisi sızar.")
    s.append("- Hedef tahminse önce ortalama/mod ile başlayın; scikit-learn belgeleri de basit doldurmanın güçlü ve ucuz bir "
             "başlangıç olduğunu, karmaşık yöntemlerin kazancının çoğu zaman sınırlı kaldığını belirtir.")
    s.append("- Eksiklik göstergesi eklemek maliyetsizdir; eksiklik bilgi taşıyorsa (değere bağlı durum) en çok bu fark yaratır.")
    s.append("- Doldurulan değerlerin kendisi (veriyi yeniden oluşturma) ya da öznitelik önemi yorumlanacaksa, yöntem seçimi "
             "tahmin başarımından bağımsız olarak ayrıca doğrulanmalıdır.")
    s.append("- Bu bulgular iki veri seti, ikişer sayısal ve kategorik sütunda yapılan eksiklik üretimi ve iki model için geçerlidir; "
             "başka veri yapılarına doğrudan genellenmemelidir.")
    return "\n".join(s) + "\n"


def md_to_html(md: str, baslik: str) -> str:
    """Rehber için sade bir Markdown -> HTML dönüştürücü (başlık, liste, tablo, kalın)."""
    import re

    def satir_ici(x):
        x = html.escape(x)
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", x)

    cikti, tablo, liste = [], [], False
    for ham in md.splitlines():
        if ham.startswith("|"):
            if set(ham.replace("|", "").strip()) <= set("- "):
                continue
            tablo.append([h.strip() for h in ham.strip().strip("|").split("|")])
            continue
        if tablo:
            cikti.append("<table>" + "".join(
                "<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{satir_ici(h)}</{'th' if i == 0 else 'td'}>" for h in r) + "</tr>"
                for i, r in enumerate(tablo)) + "</table>")
            tablo = []
        if ham.startswith("- "):
            if not liste:
                cikti.append("<ul>")
                liste = True
            cikti.append(f"<li>{satir_ici(ham[2:])}</li>")
            continue
        if liste:
            cikti.append("</ul>")
            liste = False
        if ham.startswith("### "):
            cikti.append(f"<h3>{satir_ici(ham[4:])}</h3>")
        elif ham.startswith("## "):
            cikti.append(f"<h2>{satir_ici(ham[3:])}</h2>")
        elif ham.startswith("# "):
            cikti.append(f"<h1>{satir_ici(ham[2:])}</h1>")
        elif ham.strip():
            cikti.append(f"<p>{satir_ici(ham)}</p>")
    if tablo:
        cikti.append("<table>" + "".join(
            "<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{satir_ici(h)}</{'th' if i == 0 else 'td'}>" for h in r) + "</tr>"
            for i, r in enumerate(tablo)) + "</table>")
    if liste:
        cikti.append("</ul>")
    css = ("@page{size:A4;margin:10mm}body{font:8.2pt/1.28 'Segoe UI',Arial,sans-serif;color:#111;max-width:190mm;margin:auto}"
           "h1{font-size:13pt;margin:0 0 3px}h2{font-size:10pt;margin:6px 0 2px}h3{font-size:9pt;margin:5px 0 2px}"
           "p,li{margin:1px 0}ul{margin:2px 0;padding-left:14px}table{border-collapse:collapse;width:100%;margin:2px 0}"
           "th,td{border:1px solid #999;padding:1px 3px;font-size:7.4pt;text-align:left}th{background:#eee}")
    return f"<!doctype html><html lang='tr'><head><meta charset='utf-8'><title>{html.escape(baslik)}</title><style>{css}</style></head><body>{''.join(cikti)}</body></html>"


# ------------------------------------------------------------------------- rapor
def _veri_tablosu(cfg: Config) -> str:
    satirlar = []
    for ds in cfg.datasets:
        d = veri.yukle(ds, cfg)
        k = EKSIK_SUTUNLAR[ds]
        satirlar.append([VERI_ETIKET[ds], len(d.X), len(d.numeric_cols), len(d.categorical_cols),
                         f"%{d.y.mean() * 100:.1f} ({d.pozitif_sinif})",
                         ", ".join(k["sayisal"]), ", ".join(k["kategorik"])])
    return md_tablo(["Veri seti", "Örnek", "Sayısal", "Kategorik", "Pozitif sınıf oranı",
                     "Eksiklik eklenen sayısal sütunlar", "Eksiklik eklenen kategorik sütunlar"], satirlar)


def rapor_md(t: dict, v: dict, o: dict, rehber: pd.DataFrame, cfg: Config, grafikler: list) -> str:
    cumleler = bulgu_cumleleri(t, o, rehber, cfg)
    sira_ozet = ""
    sira = t["ortalama_siralama"]
    if len(sira):
        g = sira.groupby("method")[["sira_f1_kaybi", "sira_dogruluk_kaybi", "sira_sayisal_hata",
                                    "sira_kategorik_dogruluk", "sira_top5"]].mean()
        sira_ozet = md_tablo(["Yöntem", "F1 kaybı", "Doğruluk kaybı", "Sayısal hata", "Kategorik doğruluk", "Önem korunumu"],
                             [[YONTEM_ETIKET[m]] + [_f(g.loc[m, c], 2) for c in g.columns] for m in cfg.methods if m in g.index])
    gorsel = "\n".join(f"![{p.stem}](../grafikler/{p.name})" for p in grafikler)
    kategori_sira = "; ".join(f"{ds}: " + ", ".join(f"{c} ({' < '.join(s)})" for c, s in KATEGORI_SIRASI[ds].items())
                              for ds in cfg.datasets)

    return f"""# Eksik Veri Doldurma Yönteminin Tahmin Başarımına ve Öznitelik Önem Sıralamasına Etkisi

**Proje 8 · Bitirme Projesi 2026–2027**
Hazırlayan: Ulaş Yalçın · Öğrenci No: 23120205008 · Program: Bilgisayar Mühendisliği Bitirme · Danışman: Tamer Uçar · Tarih: {date.today():%d.%m.%Y}

## Özet

Bu çalışmada eksik değer içermeyen iki açık veri setinde (UCI German Credit ve Online Shoppers Purchasing Intention) seçili
sütunlara kontrollü biçimde eksiklik eklenmiş; satır silme, ortalama/mod, ortalama + eksiklik göstergesi, kNN ve yinelemeli
doldurma yöntemlerinin doldurma hatasına, sınıflandırma başarımına ve permütasyon önemi sıralamasına etkisi ölçülmüştür.
Eksiklik, tamamen rastgele ve değere bağlı olmak üzere iki biçimde, %10, %30 ve %50 oranlarında üretilmiş; Lojistik Regresyon ve
Random Forest modelleri {len(cfg.seeds)} farklı tohumla eğitilmiştir. Sonuçlar eksiksiz veriyle eğitilen referans modellerle karşılaştırılmıştır.
Temel bulgular Bölüm 5'te ve tek sayfalık rehberde (rehber.md) verilmiştir.

## 1. Giriş

Gerçek veri setlerinde eksik değerler yaygındır ve uygulamada çoğunlukla sütun ortalaması ya da en sık değerle doldurulur.
Doldurma tercihi yalnızca başarımı değil, modelin hangi özniteliklere dayandığını da değiştirebilir. Eksikliğin oluşma biçimi de
önemlidir: değerler tamamen rastgele eksilebilir (MCAR) ya da eksilme olasılığı değerin kendisine bağlı olabilir; ikinci durumda basit
yöntemler sistematik hata üretebilir (Rubin, 1976; Little ve Rubin, 1986). scikit-learn belgeleri, tahmin amacıyla basit doldurmanın
güçlü bir başlangıç olduğunu, karmaşık yöntemlerin kazancının sınırlı kalabildiğini ve eksiklik göstergesinin yararlı olduğunu
belirtmektedir (Le Morvan ve Varoquaux, 2025).

Projenin sorusu şudur: Doldurma yöntemi değiştiğinde (i) doldurulan değerler gerçeğe ne kadar yakındır, (ii) tahmin başarımı ne kadar
düşer, (iii) modelin en önemli bulduğu öznitelikler değişir mi?

## 2. Veri setleri

{_veri_tablosu(cfg)}
Her iki veri seti de eksik değer içermediğinden özgün değerler gerçek değer olarak saklanmış ve doldurma hatası bu değerlere göre ölçülmüştür.
Online Shoppers'ta 125 yinelenen satır özgün veride bırakılmıştır. Tam sayı kodlu OperatingSystems, Browser, Region ve TrafficType
sütunları sıralı olmadıklarından kategorik kabul edilmiştir. German Credit'te hedef, kötü kredi riskidir (sınıf 2 → 1).

## 3. Yöntem

### 3.1 Deney tasarımı

Her (veri seti, tohum) çifti için veri, sınıf oranı korunarak %{(1 - cfg.test_size) * 100:.0f} eğitim ve %{cfg.test_size * 100:.0f} test kümesine ayrılır.
Eksiklik, eğitim ve test kümelerine ayrı ayrı, aynı mekanizma ve oranla eklenir; böylece doldurucu hem eğitim verisinde öğrenir hem de
eksik içeren test verisine uygulanır. Referans model, aynı bölmede eksiksiz veriyle eğitilir ve aynı test kümesinde değerlendirilir.
Her kurulum {len(cfg.seeds)} tohumla ({", ".join(str(s) for s in cfg.seeds)}) tekrarlanır; tohum bölmeyi, eksiklik desenini, doldurucuyu ve modelleri birlikte etkiler.
Sonuçlar ortalama ± standart sapma (n-1 paydalı) olarak verilir.

### 3.2 Eksiklik mekanizmaları

Eksiklik her veri setinde ikisi sayısal, ikisi kategorik dört sütuna eklenir (tablo: bkz. Bölüm 2); oran her sütun için ayrı uygulanır, dolayısıyla bir satırın
tüm seçili sütunlarda dolu kalma olasılığı oran arttıkça hızla düşer. Silinen hücre sayısı her sütunda oran × n değerine eşittir.

- **Rastgele (MCAR):** Silinecek hücreler yerine koymadan, eşit olasılıkla seçilir.
- **Değere bağlı:** Her hücrenin sütun içindeki yüzdelik sırası u ∈ [0, 1] hesaplanır (eşit değerlerde ortalama sıra). Hücrenin silinme olasılığı
  exp(β·u) ile orantılıdır (β = {cfg.mnar_beta:g}); silinecek k hücre bu olasılıklarla yerine koymadan çekilir. Büyük değerler daha sık kaybolur.
  Kategorik sütunlarda sıralama şöyle tanımlanmıştır: {kategori_sira}.

### 3.3 Doldurma yöntemleri

1. **Satır silme:** Seçili sütunlardan en az birinde eksik olan eğitim satırları atılır. Test satırları atılamayacağı için (aynı test kümesi
   tüm yöntemlerde kullanılmalıdır) test verisi, tam satırlardan öğrenilen ortalama/mod ile doldurulur.
2. **Ortalama / mod:** `SimpleImputer` (sayısalda ortalama, kategorikte en sık değer).
3. **Ortalama + gösterge:** Yukarıdakine ek olarak, eğitimde eksik görülen her sütun için 0/1 değerli '<sütun>__eksik' sütunu eklenir.
4. **kNN:** `KNNImputer`, {cfg.knn_neighbors} komşu, düzgün ağırlık.
5. **Yinelemeli:** `IterativeImputer`, varsayılan BayesianRidge, en çok {cfg.iter_max_iter} tur.

kNN ve yinelemeli yöntemler sayısal girdi gerektirdiğinden sayısal sütunlar standartlaştırılır, kategorik sütunlar one-hot kodlanır (eksik hücrenin tüm kukla
sütunları NaN bırakılır) ve doldurma sonrası en büyük kukla değerli kategori seçilir. Doldurucular `MixedTypeImputer` sınıfında toplanmıştır; tüm öğrenme yalnızca
eğitim verisinde yapılır. Doldurucudan sonra sayısal sütunlar ölçeklenir, kategorikler one-hot kodlanır ve model uygulanır; bunların hepsi scikit-learn `Pipeline`
yapısındadır. Verimlilik için doldurucu bir kez fit edilip iki modelde de kullanılır; `--tam-pipeline` seçeneği her model için tüm Pipeline'ı baştan eğitir
ve testler iki yolun aynı tahminleri verdiğini doğrular.

### 3.4 Modeller ve ölçütler

Lojistik Regresyon (L2, C = 1, max_iter = {cfg.lr_max_iter}) ve Random Forest ({cfg.rf_trees} ağaç) her kurulumda aynı ayarlarla eğitilir. Pozitif sınıf, German Credit'te kötü kredi
riski, Online Shoppers'ta satın almadır.

- **Doldurma hatası:** Yalnızca silinen test hücreleri üzerinde. Sayısal sütunlarda normalleştirilmiş MAE (ortalama mutlak fark / özgün sütunun standart sapması);
  kategorik sütunlarda doğru doldurulan hücre oranı. Sütun bazlı değerlerin ortalaması alınır. Tüm yöntemler aynı hücreler üzerinde karşılaştırılır.
- **Başarım kaybı:** Referans modelin doğruluk ve F1 değerinden kurulumun değerinin çıkarılmasıyla bulunur (pozitif değer kayıp demektir). Yardımcı olarak ROC-AUC de saklanır.
- **Önem sıralaması değişimi:** Doldurulmuş test kümesinde `permutation_importance` ({cfg.perm_scoring}, {cfg.perm_repeats} tekrar) ile özgün öznitelik bazında önem hesaplanır;
  referans modelin ilk {cfg.top_k} özniteliği ile kurulumun ilk {cfg.top_k} özniteliğinin kesişim sayısı raporlanır. Gösterge sütunları sıralamaya katılmaz.
  Yardımcı ölçüt olarak Spearman sıra korelasyonu ve en önemli özniteliğin aynı kalıp kalmadığı saklanır.
- **Çalışma süresi:** Doldurucunun eğitim kümesinde uyarlanması ve eğitim ile test kümelerinin dönüştürülmesi için geçen süre.

### 3.5 Sınırlılıklar

Eksiklik her veri setinde dört sütunla sınırlıdır; sonuçlar bu seçime duyarlı olabilir. Beş tohum küçük bir örneklemdir ve standart sapmalar bunu yansıtır. Değere bağlı
eksiklik tek bir üstel biçimle ve tek β değeriyle üretilmiştir. Hiperparametreler (komşu sayısı, tur sayısı, ağaç sayısı) ayarlanmamış, sabit tutulmuştur.
Satır silmede test verisinin doldurulması bir tasarım zorunluluğudur ve bu yöntemin doğrudan "silme" olarak uygulanabildiği durumdan farklıdır.

## 4. Uygulama

Kodun tamamı bu klasördeki Python paketindedir (README.md'de çalıştırma adımları vardır). Her blok sonucu diske yazıldığından kesilen bir çalıştırma
kaldığı yerden sürdürülebilir. Bir yöntem hata verirse deney durmaz; hata ve olası nedeni kayda geçer.

## 5. Bulgular

### 5.1 Genel görünüm

Aşağıdaki tablo, her koşulda yöntemlerin sıralanıp (1 = en iyi) veri setleri ve koşullar üzerinden ortalaması alınmasıyla elde edilmiştir.

{sira_ozet}
Otomatik üretilen bulgu özeti:

{chr(10).join("- " + x for x in cumleler)}

### 5.2 Ayrıntılı tablolar

{tablolar_md(t, cfg)}
### 5.3 Grafikler

{gorsel}

### 5.4 Doldurma tercihinin sonucu değiştirdiği örnekler

{ornekler_md(o, cfg)}

## 6. Tartışma

Bulgular Bölüm 5'teki tablolarla birlikte okunmalıdır. Yorumlarken şu noktalar göz önünde tutulmalıdır:

- Doldurma hatasındaki iyileşme tahmin başarımına aynı oranda yansımayabilir; bu ayrım scikit-learn belgelerinin de vurguladığı noktadır. Tablolardaki sütunlar
  bu iki sonucun ayrı ayrı incelenmesine imkân verir.
- Değere bağlı eksiklikte eksiklik göstergesinin etkisi, eksikliğin kendisinin hedef hakkında bilgi taşıyıp taşımadığına bağlıdır. İki veri seti arasındaki farklar bu
  açıdan değerlendirilmelidir.
- Önem sıralaması, başarım kaybı küçükken bile değişebilir. Bu nedenle model yorumlaması yapılacaksa yalnızca doğruluk veya F1 ile yetinilmemelidir.
- Satır silme yönteminin başarısızlık veya yetersiz veri durumları, bulgular özetinde ve tablo_basarisiz.csv dosyasında listelenmiştir.

## 7. Sonuç ve rehber

Bulguların tek sayfalık özeti `rehber.md` / `rehber.html` dosyalarındadır. Rehberdeki öneriler yalnızca bu çalışmanın koşullarında ölçülen sonuçlara dayanır.

## Kaynakça

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository.
- Le Morvan, M. ve Varoquaux, G. (2025). Imputation for prediction: beware of diminishing returns. *International Conference on Learning Representations (ICLR)*.
- Little, R. J. A. ve Rubin, D. B. (1986). *Statistical Analysis with Missing Data*. John Wiley & Sons.
- Pedregosa, F. ve ark. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581–592.
- Sakar, C. O., Polat, S. O., Katircioglu, M. ve Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM
  recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908.
- Troyanskaya, O. ve ark. (2001). Missing value estimation methods for DNA microarrays. *Bioinformatics*, 17(6), 520–525.
- van Buuren, S. ve Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software*, 45(3), 1–67.
- scikit-learn geliştiricileri. 8.4 Imputation of missing values, scikit-learn 1.10.0 belgeleri.
"""


def tumunu_yaz(t: dict, v: dict, cfg: Config, grafikler: list) -> list:
    """Örnek, rehber ve rapor dosyalarını yazar."""
    o = ornekler(v, t, cfg)
    rehber = an.rehber_tablosu(t, cfg)
    yazilan = []
    with korumali("rapor dosyalarının yazımı", RaporHatasi, cozum="sonuclar/rapor klasörüne yazma iznini kontrol edin."):
        cfg.rapor_dizin.mkdir(parents=True, exist_ok=True)
        cfg.tablo_dizin.mkdir(parents=True, exist_ok=True)
        o["top1"].to_csv(cfg.tablo_dizin / "ornek_top1_degisimleri.csv", index=False, encoding="utf-8-sig")
        o["ters"].assign(kosul_1=o["ters"].get("kosul_1", "").astype(str),
                         kosul_2=o["ters"].get("kosul_2", "").astype(str)).to_csv(
            cfg.tablo_dizin / "ornek_siralama_tersinmeleri.csv", index=False, encoding="utf-8-sig")
        rehber.to_csv(cfg.tablo_dizin / "rehber_tablosu.csv", index=False, encoding="utf-8-sig")

        (cfg.rapor_dizin / "ornekler.md").write_text(ornekler_md(o, cfg, 25), encoding="utf-8")
        rmd = rehber_md(t, rehber, cfg)
        (cfg.rapor_dizin / "rehber.md").write_text(rmd, encoding="utf-8")
        (cfg.rapor_dizin / "rehber.html").write_text(md_to_html(rmd, "Eksik Veri Doldurma Rehberi"), encoding="utf-8")
        (cfg.rapor_dizin / "rapor.md").write_text(rapor_md(t, v, o, rehber, cfg, grafikler), encoding="utf-8")
        yazilan += [cfg.rapor_dizin / n for n in ("rapor.md", "rehber.md", "rehber.html", "ornekler.md")]
    return yazilan
