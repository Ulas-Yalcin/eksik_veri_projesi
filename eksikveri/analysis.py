"""Ham sonuçların toplanması, özet tabloları, örnek vakalar ve rehber kuralları."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .config import (MEKANIZMA_KISA, MEKANIZMALAR, MODELLER, YONTEM_ETIKET, YONTEMLER, Config)
from .errors import AnalizHatasi, korumali

BASIT = ("mean", "mean_indicator")
GELISMIS = ("knn", "iterative")


# --------------------------------------------------------------------- toplama
def topla(cfg: Config) -> dict:
    """Blok dosyalarını okuyup dört tabloya birleştirir."""
    with korumali("ham sonuç klasörünü tarama", AnalizHatasi):
        dosyalar = sorted(cfg.ham_dizin.glob("*.pkl")) if cfg.ham_dizin.exists() else []
    if not dosyalar:
        raise AnalizHatasi(
            f"Ham sonuç bulunamadı: {cfg.ham_dizin}",
            asama="sonuçları toplama",
            olasi_nedenler=["Deney henüz çalıştırılmamış.",
                            "Farklı ayarlarla (örn. --hizli) çalıştırılmış; ayar parmak izi klasör adını belirler."],
            cozum="Önce 'python main.py calistir' komutunu, analizde de aynı bayrakları kullanın.",
        )
    imp, mod, uzun, ref = [], [], [], []
    for d in dosyalar:
        try:
            blok = pd.read_pickle(d)
        except Exception as exc:
            raise AnalizHatasi(
                f"{d.name} okunamadı: {exc}", asama="sonuçları toplama",
                olasi_nedenler=["Çalıştırma dosya yazılırken kesilmiş olabilir."],
                cozum=f"{d} dosyasını silip 'calistir' komutunu yeniden çalıştırın (kalan bloklar atlanır).",
            ) from exc
        if d.name.endswith("_ref.pkl"):
            ref += blok["kayitlar"]
        else:
            imp += blok["imp"]
            mod += blok["model"]
        uzun += blok["uzun"]
    if not imp or not mod or not ref:
        raise AnalizHatasi("Ham sonuçlar eksik: referans veya blok kayıtları boş.", asama="sonuçları toplama")
    return {"imp": pd.DataFrame(imp), "model": pd.DataFrame(mod), "ref": pd.DataFrame(ref),
            "uzun": pd.DataFrame(uzun)}


def _sirala(df: pd.DataFrame) -> pd.DataFrame:
    anahtar = []
    if "dataset" in df:
        anahtar.append(df["dataset"])
    if "model" in df:
        anahtar.append(df["model"].map({m: i for i, m in enumerate(MODELLER)}))
    if "mechanism" in df:
        anahtar.append(df["mechanism"].map({m: i for i, m in enumerate(MEKANIZMALAR)}))
    if "rate" in df:
        anahtar.append(df["rate"])
    if "method" in df:
        anahtar.append(df["method"].map({m: i for i, m in enumerate(YONTEMLER)}))
    if not anahtar:
        return df
    s = df.assign(**{f"_k{i}": a for i, a in enumerate(anahtar)})
    s = s.sort_values([f"_k{i}" for i in range(len(anahtar))], kind="mergesort")
    return s.drop(columns=[f"_k{i}" for i in range(len(anahtar))]).reset_index(drop=True)


def ozetle(df: pd.DataFrame, grup: list, degerler: list) -> pd.DataFrame:
    """Geçerli (durum=ok) kayıtlarda grup bazında ortalama, std ve geçerli tohum sayısı."""
    ok = df[df["durum"] == "ok"]
    degerler = [d for d in degerler if d in ok.columns]
    g = ok.groupby(grup, sort=False)
    ort = g[degerler].mean().add_suffix("_ort")
    std = g[degerler].std(ddof=1).add_suffix("_std")
    n = g.size().rename("n_gecerli")
    cikti = pd.concat([ort, std, n], axis=1).reset_index()
    return _sirala(cikti)


def ozet_tablolari(v: dict) -> dict:
    imp, mod, ref = v["imp"], v["model"], v["ref"].assign(durum="ok")
    t = {}
    t["doldurma_hatasi"] = ozetle(imp, ["dataset", "mechanism", "rate", "method"],
                                  ["nmae_test", "cat_acc_test", "nmae_egitim", "cat_acc_egitim"])
    t["basarim_kaybi"] = ozetle(mod, ["dataset", "model", "mechanism", "rate", "method"],
                                ["acc_loss", "f1_loss", "auc_loss", "accuracy", "f1", "roc_auc"])
    t["onem_degisimi"] = ozetle(mod.assign(top1_ayni=(mod["top1"] == mod["ref_top1"]).astype(float)),
                                ["dataset", "model", "mechanism", "rate", "method"],
                                ["top5_overlap", "top1_ayni", "spearman"])
    t["sure"] = ozetle(imp, ["dataset", "mechanism", "rate", "method"], ["imp_suresi"]).merge(
        ozetle(mod, ["dataset", "mechanism", "rate", "method"], ["fit_suresi"]),
        on=["dataset", "mechanism", "rate", "method"], suffixes=("", "_model"))
    t["referans"] = ozetle(ref, ["dataset", "model"], ["accuracy", "f1", "roc_auc"])

    basarisiz = imp[imp["durum"] != "ok"]
    if len(basarisiz):
        t["basarisiz"] = (basarisiz.groupby(["dataset", "mechanism", "rate", "method", "durum"])
                          .agg(adet=("seed", "size"), ilk_neden=("hata", "first")).reset_index())
    else:
        t["basarisiz"] = pd.DataFrame(columns=["dataset", "mechanism", "rate", "method", "durum", "adet", "ilk_neden"])
    t["ortalama_siralama"] = ortalama_siralama(t["basarim_kaybi"], t["doldurma_hatasi"], t["onem_degisimi"])
    return t


def ortalama_siralama(basarim: pd.DataFrame, doldurma: pd.DataFrame, onem: pd.DataFrame) -> pd.DataFrame:
    """Her koşulda yöntemleri sıralayıp (1 = en iyi) veri seti bazında ortalama sıra verir."""
    parcalar = []

    def _sirala_kosul(df, kosul_kolonlari, deger, kucuk_iyi, ad):
        d = df.dropna(subset=[deger]).copy()
        d["sira"] = d.groupby(kosul_kolonlari)[deger].rank(ascending=kucuk_iyi, method="average")
        o = d.groupby(["dataset", "method"])["sira"].mean().rename(ad).reset_index()
        parcalar.append(o.set_index(["dataset", "method"]))

    kosul_m = ["dataset", "model", "mechanism", "rate"]
    kosul_i = ["dataset", "mechanism", "rate"]
    _sirala_kosul(basarim, kosul_m, "f1_loss_ort", True, "sira_f1_kaybi")
    _sirala_kosul(basarim, kosul_m, "acc_loss_ort", True, "sira_dogruluk_kaybi")
    _sirala_kosul(doldurma, kosul_i, "nmae_test_ort", True, "sira_sayisal_hata")
    _sirala_kosul(doldurma, kosul_i, "cat_acc_test_ort", False, "sira_kategorik_dogruluk")
    _sirala_kosul(onem, kosul_m, "top5_overlap_ort", False, "sira_top5")
    return pd.concat(parcalar, axis=1).reset_index()


# --------------------------------------------------------- örnek vaka çıkarımı
def top1_degisimleri(mod: pd.DataFrame) -> pd.DataFrame:
    """En önemli özniteliğin referanstan farklı çıktığı kurulumlar (tohum oranıyla)."""
    ok = mod[mod["durum"] == "ok"]
    satirlar = []
    for anahtar, g in ok.groupby(["dataset", "model", "mechanism", "rate", "method"], sort=False):
        degisen = g["top1"] != g["ref_top1"]
        if not degisen.any():
            continue
        satirlar.append({
            "dataset": anahtar[0], "model": anahtar[1], "mechanism": anahtar[2], "rate": anahtar[3],
            "method": anahtar[4], "degisen_tohum": int(degisen.sum()), "toplam_tohum": int(len(g)),
            "referans_top1": g["ref_top1"].mode().iloc[0],
            "yontem_top1": g.loc[degisen, "top1"].mode().iloc[0],
        })
    if not satirlar:
        return pd.DataFrame(columns=["dataset", "model", "mechanism", "rate", "method", "degisen_tohum",
                                     "toplam_tohum", "referans_top1", "yontem_top1"])
    d = pd.DataFrame(satirlar)
    d["oran_degisen"] = d["degisen_tohum"] / d["toplam_tohum"]
    return d.sort_values(["oran_degisen", "rate"], ascending=[False, False], kind="mergesort").reset_index(drop=True)


def siralama_tersinmeleri(mod: pd.DataFrame, metrik: str, tol: float, ust: int = 12) -> pd.DataFrame:
    """İki yöntemin başarım sırasının, tek bir faktör (oran, eksiklik türü ya da model) değişince
    tersine döndüğü durumlar. Fark, tohum bazında eşleştirilmiş ortalama farktır; hem tolerans
    hem standart hata eşiğini aşanlar alınır.
    """
    ok = mod[mod["durum"] == "ok"]
    satirlar = []
    for ds, g in ok.groupby("dataset"):
        p = g.pivot_table(index=["model", "mechanism", "rate", "seed"], columns="method", values=metrik)
        kosullar = sorted({i[:3] for i in p.index})
        for a, b in itertools.combinations([m for m in YONTEMLER if m in p.columns], 2):
            fark = {}
            for c in kosullar:
                alt = p.xs(c, level=("model", "mechanism", "rate"))
                d = (alt[b] - alt[a]).dropna()   # pozitif: a daha az kayıpla yani daha iyi
                if len(d) < 2:
                    continue
                fark[c] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))))
            for c1, c2 in itertools.combinations(fark, 2):
                farkli = [i for i in range(3) if c1[i] != c2[i]]
                if len(farkli) != 1:
                    continue
                (m1, s1), (m2, s2) = fark[c1], fark[c2]
                if m1 * m2 >= 0:
                    continue
                if min(abs(m1), abs(m2)) < tol or abs(m1) < s1 or abs(m2) < s2:
                    continue
                faktor = ("model", "eksiklik türü", "oran")[farkli[0]]
                satirlar.append({
                    "dataset": ds, "metrik": metrik, "yontem_a": a, "yontem_b": b, "faktor": faktor,
                    "kosul_1": c1, "fark_1": m1, "kosul_2": c2, "fark_2": m2,
                    "skor": min(abs(m1), abs(m2)),
                })
    if not satirlar:
        return pd.DataFrame(columns=["dataset", "metrik", "yontem_a", "yontem_b", "faktor", "kosul_1",
                                     "fark_1", "kosul_2", "fark_2", "skor"])
    d = pd.DataFrame(satirlar).sort_values("skor", ascending=False, kind="mergesort")
    return d.groupby("dataset", group_keys=False).head(ust).reset_index(drop=True)


# ------------------------------------------------------------------ rehber
def rehber_tablosu(t: dict, cfg: Config) -> pd.DataFrame:
    """Her (veri seti, eksiklik türü, oran) için önerilen yöntem.

    Ölçüt: modeller ve tohumlar üzerinden ortalama F1 kaybı (satır silme aday değildir, yalnızca kıyas
    için raporlanır). En iyi yöntemle fark,
    en iyi basit yöntemin farkı max(tolerans, en iyinin standart hatası) içinde ise
    'basit yeterli' sayılır ve basit yöntem önerilir.
    """
    b = t["basarim_kaybi"]
    satirlar = []
    for (ds, mek, oran), g in b.groupby(["dataset", "mechanism", "rate"], sort=False):
        ort = g.groupby("method").agg(f1=("f1_loss_ort", "mean"), acc=("acc_loss_ort", "mean"),
                                      std=("f1_loss_std", "mean"), n=("n_gecerli", "min"))
        ort = ort.dropna(subset=["f1"])
        listwise_kaybi = ort["f1"].get("listwise", np.nan)
        ort = ort.drop(index="listwise", errors="ignore")   # satır silme öneri adayı değil, yalnızca kıyas
        if ort.empty:
            continue
        en_iyi = ort["f1"].idxmin()
        basitler = ort.loc[[m for m in BASIT if m in ort.index]]
        en_iyi_basit = basitler["f1"].idxmin() if len(basitler) else None
        se = float(ort.loc[en_iyi, "std"] / np.sqrt(max(ort.loc[en_iyi, "n"], 1))) if pd.notna(ort.loc[en_iyi, "std"]) else 0.0
        esik = max(cfg.rehber_tolerans, se)
        fark = float(ort.loc[en_iyi_basit, "f1"] - ort.loc[en_iyi, "f1"]) if en_iyi_basit else np.nan
        yeterli = bool(en_iyi_basit is not None and fark <= esik)
        oneri = en_iyi_basit if yeterli else en_iyi
        satirlar.append({
            "dataset": ds, "mechanism": mek, "rate": oran, "en_iyi": en_iyi, "en_iyi_f1_kaybi": ort.loc[en_iyi, "f1"],
            "en_iyi_basit": en_iyi_basit, "basit_fark": fark, "esik": esik, "basit_yeterli": yeterli,
            "oneri": oneri, "listwise_f1_kaybi": listwise_kaybi,
        })
    return _sirala(pd.DataFrame(satirlar))
