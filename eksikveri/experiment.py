"""Deney döngüsü.

Görev birimi (veri seti, tohum) çiftidir. Her görevde:
    1. katmanlı eğitim/test ayrımı yapılır,
    2. eksiksiz veriyle referans modeller eğitilir,
    3. her (eksiklik türü, oran) bloğunda eksiklik üretilip beş yöntem uygulanır,
    4. blok sonuçları diske yazılır (kesinti olursa kaldığı yerden devam edilir).

Bir yöntem hata verirse deney durmaz; hata ve nedeni kayda geçer, diğer
yöntemlere devam edilir (cfg.strict açıksa hata yeniden fırlatılır).
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from . import datasets as veri
from .config import EKSIK_SUTUNLAR, KATEGORI_SIRASI, Config, dogrula
from .errors import (ModelHatasi, ProjeHatasi, VeriHatasi, YetersizVeriHatasi, ipucu_uret, korumali)
from .imputers import GOSTERGE_EKI, doldurucu_olustur
from .metrics import (doldurma_hatasi, en_onemli_k, sayisal_olcekler, siniflandirma_skorlari,
                      sira_korelasyonu, ust_k_kesisim)
from .missingness import eksiklik_olustur
from .models import alt_boru_hatti, permutasyon_onemi, tam_boru_hatti
from .utils import Kronometre, logger_al, logging_kur, oran_etiketi, turet_rng


@dataclass
class Bolme:
    X_tr: pd.DataFrame
    X_te: pd.DataFrame
    y_tr: pd.Series
    y_te: pd.Series


def _bolme(cfg: Config, ds, seed: int) -> Bolme:
    with korumali("eğitim/test ayrımı", VeriHatasi):
        X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y, test_size=cfg.test_size,
                                                  stratify=ds.y, random_state=seed)
    return Bolme(X_tr, X_te, y_tr, y_te)


def _gosterge_mi(ad: str) -> bool:
    return str(ad).endswith(GOSTERGE_EKI)


def _model_calistir(cfg, ds, model_ad, seed, y_fit, y_te, Xtr_dolu, Xte_dolu, tam=None) -> dict:
    """Bir modeli eğitir, test üzerinde skorlar ve permütasyon önemini hesaplar.

    tam = (X_fit_ham, X_te_ham, doldurucu): verilirse doldurucu dahil tüm Pipeline fit edilir.
    """
    with korumali(f"{model_ad} modelinin eğitimi ve değerlendirmesi", ModelHatasi):
        alt = alt_boru_hatti(model_ad, ds.numeric_cols, ds.categorical_cols, cfg, seed)
        if tam is None:
            with Kronometre() as k:
                alt.fit(Xtr_dolu, y_fit)
            tahmin = alt.predict(Xte_dolu)
            olasilik = alt.predict_proba(Xte_dolu)[:, 1]
            onem_boru, onem_girdi = alt, Xte_dolu
        else:
            X_fit_ham, X_te_ham, doldurucu = tam
            boru = tam_boru_hatti(clone(doldurucu), alt)
            with Kronometre() as k:
                boru.fit(X_fit_ham, y_fit)
            tahmin = boru.predict(X_te_ham)
            olasilik = boru.predict_proba(X_te_ham)[:, 1]
            onem_girdi = boru.named_steps["doldur"].transform(X_te_ham)
            onem_boru = boru[1:]

        skorlar = siniflandirma_skorlari(y_te, tahmin, olasilik)
        onem = permutasyon_onemi(onem_boru, onem_girdi, y_te, cfg, seed)
    return {"skorlar": skorlar, "fit_suresi": k.sure, "onem": onem}


def _uzun_kayitlar(onem: pd.Series, **kimlik) -> list:
    return [dict(kimlik, ozellik=ad, onem=float(v), gosterge=_gosterge_mi(ad)) for ad, v in onem.items()]


# ---------------------------------------------------------------------- referans
def _referans(cfg, ds, bolme, seed, yol: Path, log) -> dict:
    if cfg.resume and yol.exists():
        try:
            return pd.read_pickle(yol)
        except Exception as exc:
            log.warning("Referans dosyası okunamadı (%s); yeniden hesaplanacak: %s", yol.name, exc)

    imp = doldurucu_olustur("mean", ds.numeric_cols, ds.categorical_cols, cfg, seed)  # eksiksiz veride etkisiz
    Xtr = imp.fit(bolme.X_tr).transform(bolme.X_tr)
    Xte = imp.transform(bolme.X_te)

    kayitlar, uzun, onemler = [], [], {}
    for model_ad in cfg.models:
        r = _model_calistir(cfg, ds, model_ad, seed, bolme.y_tr, bolme.y_te, Xtr, Xte)
        onem = r["onem"][ds.ozellikler]
        onemler[model_ad] = onem
        kayitlar.append(dict(dataset=ds.ad, seed=seed, model=model_ad, **r["skorlar"],
                             top1=en_onemli_k(onem, 1)[0], fit_suresi=r["fit_suresi"]))
        uzun += _uzun_kayitlar(r["onem"], dataset=ds.ad, seed=seed, mechanism="referans", rate=0.0,
                               method="referans", model=model_ad)
    sonuc = {"kayitlar": kayitlar, "uzun": uzun, "onem": onemler}
    pd.to_pickle(sonuc, yol)
    return sonuc


# ------------------------------------------------------------------------ yöntem
def _yeterlilik(cfg, y_fit) -> None:
    sayim = y_fit.value_counts()
    if len(y_fit) < cfg.min_train_rows or len(sayim) < 2 or int(sayim.min()) < cfg.min_rows_per_class:
        raise YetersizVeriHatasi(
            f"Satır silme sonrası eğitim kümesi yetersiz: {len(y_fit)} satır, sınıf dağılımı {sayim.to_dict()}.",
            asama="satır silme",
            olasi_nedenler=["Eksiklik oranı yüksek olduğu için eksik içermeyen satır neredeyse kalmadı."],
            cozum="Bu durum bir bulgudur: satır silme bu oranda uygulanamaz. Tablolarda 'yetersiz veri' olarak sayılır.",
        )


def _yontem(cfg, ds, bolme, ref, mek, oran, yontem, seed, X_tr_m, mask_tr, X_te_m, mask_te, olcek):
    sayisal, kategorik = ds.numeric_cols, ds.categorical_cols
    doldurucu = doldurucu_olustur(yontem, sayisal, kategorik, cfg, seed)

    X_fit, y_fit = X_tr_m, bolme.y_tr
    if yontem == "listwise":
        tam_satir = ~X_tr_m[list(mask_tr.columns)].isna().any(axis=1)
        X_fit, y_fit = X_tr_m.loc[tam_satir], bolme.y_tr.loc[tam_satir]
        _yeterlilik(cfg, y_fit)

    with Kronometre() as k_fit:
        doldurucu.fit(X_fit)
        Xtr_dolu = doldurucu.transform(X_fit)
    with Kronometre() as k_te:
        Xte_dolu = doldurucu.transform(X_te_m)
    imp_suresi = k_fit.sure + k_te.sure

    imp_kayit = {"imp_suresi": imp_suresi, "n_egitim": int(len(X_fit))}
    h_te = doldurma_hatasi(bolme.X_te, Xte_dolu, mask_te, sayisal, kategorik, olcek)
    imp_kayit.update({"nmae_test": h_te["nmae"], "cat_acc_test": h_te["cat_acc"]})
    imp_kayit.update({f"{k}_test": v for k, v in h_te.items() if "__" in k})
    if yontem != "listwise":  # satır silmede eğitim hücreleri doldurulmaz
        h_tr = doldurma_hatasi(bolme.X_tr, Xtr_dolu, mask_tr, sayisal, kategorik, olcek)
        imp_kayit.update({"nmae_egitim": h_tr["nmae"], "cat_acc_egitim": h_tr["cat_acc"]})

    model_kayitlari, uzun = [], []
    for model_ad in cfg.models:
        tam = (X_fit, X_te_m, doldurucu) if cfg.tam_pipeline else None
        r = _model_calistir(cfg, ds, model_ad, seed, y_fit, bolme.y_te, Xtr_dolu, Xte_dolu, tam)
        ref_skor = next(x for x in ref["kayitlar"] if x["model"] == model_ad)
        ref_onem = ref["onem"][model_ad]
        onem = r["onem"][ds.ozellikler]
        s = r["skorlar"]
        model_kayitlari.append({
            "model": model_ad, "durum": "ok", **s,
            "acc_loss": ref_skor["accuracy"] - s["accuracy"],
            "f1_loss": ref_skor["f1"] - s["f1"],
            "auc_loss": ref_skor["roc_auc"] - s["roc_auc"],
            "top5_overlap": ust_k_kesisim(ref_onem, onem, cfg.top_k),
            "spearman": sira_korelasyonu(ref_onem, onem),
            "top1": en_onemli_k(onem, 1)[0], "ref_top1": ref_skor["top1"],
            "fit_suresi": r["fit_suresi"], "imp_suresi": imp_suresi,
        })
        uzun += _uzun_kayitlar(r["onem"], dataset=ds.ad, seed=seed, mechanism=mek, rate=oran,
                               method=yontem, model=model_ad)
    return imp_kayit, model_kayitlari, uzun


def _blok(cfg, ds, bolme, ref, mek, oran, seed, log) -> dict:
    kolonlar = EKSIK_SUTUNLAR[ds.ad]
    sirala = KATEGORI_SIRASI[ds.ad]
    olcek = sayisal_olcekler(ds.X, ds.numeric_cols)

    with korumali(f"eksiklik üretimi ({mek}, %{oran_etiketi(oran)})", ProjeHatasi):
        X_tr_m, mask_tr = eksiklik_olustur(bolme.X_tr, kolonlar["sayisal"], kolonlar["kategorik"], oran, mek,
                                           turet_rng(seed, ds.ad, mek, oran, "egitim"), cfg.mnar_beta, sirala)
        X_te_m, mask_te = eksiklik_olustur(bolme.X_te, kolonlar["sayisal"], kolonlar["kategorik"], oran, mek,
                                           turet_rng(seed, ds.ad, mek, oran, "test"), cfg.mnar_beta, sirala)

    imp_k, mod_k, uzun = [], [], []
    for yontem in cfg.methods:
        taban = {"dataset": ds.ad, "seed": seed, "mechanism": mek, "rate": oran, "method": yontem}
        try:
            ik, mk, uk = _yontem(cfg, ds, bolme, ref, mek, oran, yontem, seed,
                                 X_tr_m, mask_tr, X_te_m, mask_te, olcek)
            imp_k.append({**taban, "durum": "ok", "hata": "", **ik})
            mod_k += [{**taban, "hata": "", **m} for m in mk]
            uzun += uk
        except YetersizVeriHatasi as exc:
            log.warning("[%s s=%s %s %%%s %s] atlandı: %s", ds.ad, seed, mek, oran_etiketi(oran), yontem, exc)
            imp_k.append({**taban, "durum": "yetersiz_veri", "hata": str(exc)})
            mod_k += [{**taban, "model": m, "durum": "yetersiz_veri", "hata": str(exc)} for m in cfg.models]
        except Exception as exc:
            if cfg.strict:
                raise
            nedenler = "; ".join(exc.olasi_nedenler if isinstance(exc, ProjeHatasi) else ipucu_uret(exc))
            log.error("[%s s=%s %s %%%s %s] HATA: %s | olası nedenler: %s\n%s", ds.ad, seed, mek,
                      oran_etiketi(oran), yontem, exc, nedenler, traceback.format_exc())
            metin = f"{type(exc).__name__}: {exc} | olası nedenler: {nedenler}"
            imp_k.append({**taban, "durum": "hata", "hata": metin})
            mod_k += [{**taban, "model": m, "durum": "hata", "hata": metin} for m in cfg.models]
    return {"imp": imp_k, "model": mod_k, "uzun": uzun}


# -------------------------------------------------------------------------- görev
def _gorev(cfg: Config, ds_ad: str, seed: int, log_yolu: str) -> dict:
    logging_kur(Path(log_yolu).parent, dosya=Path(log_yolu), konsol=True)
    log = logger_al()
    t0 = time.perf_counter()
    ozet = {"dataset": ds_ad, "seed": seed, "yeni_blok": 0, "atlanan_blok": 0, "hata": ""}
    try:
        ham = cfg.ham_dizin
        ham.mkdir(parents=True, exist_ok=True)
        ds = veri.yukle(ds_ad, cfg)
        bolme = _bolme(cfg, ds, seed)
        ref = _referans(cfg, ds, bolme, seed, ham / f"{ds_ad}_s{seed}_ref.pkl", log)
        log.info("[%s s=%s] referans hazır", ds_ad, seed)

        for mek in cfg.mechanisms:
            for oran in cfg.rates:
                yol = ham / f"{ds_ad}_s{seed}_{mek}_{oran_etiketi(oran)}.pkl"
                if cfg.resume and yol.exists():
                    ozet["atlanan_blok"] += 1
                    continue
                t1 = time.perf_counter()
                blok = _blok(cfg, ds, bolme, ref, mek, oran, seed, log)
                pd.to_pickle(blok, yol)
                ozet["yeni_blok"] += 1
                log.info("[%s s=%s %s %%%s] tamamlandı (%.1f sn)", ds_ad, seed, mek, oran_etiketi(oran),
                         time.perf_counter() - t1)
    except Exception as exc:
        log.error("[%s s=%s] görev durdu: %s\n%s", ds_ad, seed, exc, traceback.format_exc())
        if cfg.strict:
            raise
        ozet["hata"] = f"{type(exc).__name__}: {exc}"
    ozet["sure"] = time.perf_counter() - t0
    return ozet


def calistir(cfg: Config, log_yolu: Path) -> list:
    """Tüm görevleri çalıştırır; görev özetlerini döndürür."""
    dogrula(cfg)
    log = logger_al()
    with korumali("sonuç klasörünün hazırlanması", ProjeHatasi,
                  cozum="Sonuç klasörüne yazma izni olduğundan emin olun."):
        cfg.ham_dizin.mkdir(parents=True, exist_ok=True)

    gorevler = [(d, s) for d in cfg.datasets for s in cfg.seeds]
    log.info("Parmak izi %s | %d görev | n_jobs=%s | hızlı=%s", cfg.parmak_izi(), len(gorevler), cfg.n_jobs,
             bool(cfg.max_rows))
    if cfg.n_jobs == 1:
        sonuc = [_gorev(cfg, d, s, str(log_yolu)) for d, s in gorevler]
    else:
        sonuc = Parallel(n_jobs=cfg.n_jobs)(delayed(_gorev)(cfg, d, s, str(log_yolu)) for d, s in gorevler)

    hatali = [s for s in sonuc if s["hata"]]
    if hatali:
        log.error("%d görev hatayla bitti: %s", len(hatali),
                  "; ".join(f"{h['dataset']}/s{h['seed']}: {h['hata']}" for h in hatali))
    return sonuc
