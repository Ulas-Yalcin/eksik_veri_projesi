"""Temel doğruluk testleri (küçük sentetik veriyle, saniyeler içinde biter)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eksikveri import analysis as an  # noqa: E402
from eksikveri.config import Config, dogrula  # noqa: E402
from eksikveri.errors import (DoldurmaHatasi, EksiklikHatasi, ProjeHatasi, YapilandirmaHatasi,  # noqa: E402
                              hata_raporu, korumali)
from eksikveri.imputers import GOSTERGE_EKI, MixedTypeImputer, doldurucu_olustur  # noqa: E402
from eksikveri.metrics import doldurma_hatasi, en_onemli_k, ust_k_kesisim  # noqa: E402
from eksikveri.missingness import eksiklik_olustur  # noqa: E402
from eksikveri.models import alt_boru_hatti, tam_boru_hatti  # noqa: E402
from eksikveri.utils import turet_rng  # noqa: E402

SAYISAL = ["a", "b"]
KATEGORIK = ["c", "d"]
SIRA = {"c": ["x", "y", "z"], "d": ["p", "q"]}


@pytest.fixture
def veri():
    rng = np.random.default_rng(0)
    n = 400
    a = rng.normal(size=n)
    b = 2 * a + rng.normal(scale=0.3, size=n)
    c = rng.choice(["x", "y", "z"], size=n, p=[0.5, 0.3, 0.2]).astype(object)
    d = np.where(a > 0, "p", "q").astype(object)
    y = ((a + (c == "z") + rng.normal(scale=0.5, size=n)) > 0.6).astype(int)
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d}), pd.Series(y)


def _cfg(**kw):
    return Config(**{"rf_trees": 20, "perm_repeats": 2, **kw})


# ---------------------------------------------------------------- eksiklik
@pytest.mark.parametrize("mek", ["mcar", "mnar"])
@pytest.mark.parametrize("oran", [0.1, 0.3, 0.5])
def test_eksiklik_orani_tam(veri, mek, oran):
    X, _ = veri
    Xm, maske = eksiklik_olustur(X, SAYISAL, KATEGORIK, oran, mek, turet_rng(1, "t"), 4.0, SIRA)
    k = int(round(oran * len(X)))
    assert (maske.sum() == k).all()
    assert Xm[SAYISAL + KATEGORIK].isna().sum().tolist() == [k] * 4
    assert X.isna().sum().sum() == 0, "özgün veri değişmemeli"


def test_mnar_buyuk_degerleri_daha_cok_siler(veri):
    X, _ = veri
    _, maske = eksiklik_olustur(X, SAYISAL, KATEGORIK, 0.3, "mnar", turet_rng(2, "t"), 4.0, SIRA)
    ust = X["a"] > X["a"].median()
    assert maske.loc[ust, "a"].mean() > maske.loc[~ust, "a"].mean() + 0.15
    _, mcar = eksiklik_olustur(X, SAYISAL, KATEGORIK, 0.3, "mcar", turet_rng(2, "t"), 4.0, SIRA)
    assert abs(mcar.loc[ust, "a"].mean() - mcar.loc[~ust, "a"].mean()) < 0.15


def test_ayni_tohum_ayni_desen(veri):
    X, _ = veri
    _, m1 = eksiklik_olustur(X, SAYISAL, KATEGORIK, 0.3, "mnar", turet_rng(5, "t"), 4.0, SIRA)
    _, m2 = eksiklik_olustur(X, SAYISAL, KATEGORIK, 0.3, "mnar", turet_rng(5, "t"), 4.0, SIRA)
    assert m1.equals(m2)


def test_gecersiz_girdiler_aciklayici_hata(veri):
    X, _ = veri
    with pytest.raises(EksiklikHatasi):
        eksiklik_olustur(X, SAYISAL, KATEGORIK, 1.2, "mcar", turet_rng(1))
    with pytest.raises(EksiklikHatasi):
        eksiklik_olustur(X, ["yok"], KATEGORIK, 0.3, "mcar", turet_rng(1))
    with pytest.raises(EksiklikHatasi) as e:
        eksiklik_olustur(X, SAYISAL, KATEGORIK, 0.3, "mnar", turet_rng(1), 4.0, {"c": ["x"]})
    assert "KATEGORI_SIRASI" in e.value.cozum


# ---------------------------------------------------------------- doldurucular
@pytest.mark.parametrize("yontem", ["mean", "mean_indicator", "knn", "iterative"])
def test_doldurucu_nan_birakmaz_ve_gozlenenleri_korur(veri, yontem):
    X, _ = veri
    Xm, maske = eksiklik_olustur(X, SAYISAL, KATEGORIK, 0.3, "mcar", turet_rng(3), 4.0, SIRA)
    imp = doldurucu_olustur(yontem, SAYISAL, KATEGORIK, _cfg(), 0)
    dolu = imp.fit(Xm).transform(Xm)
    ozellikler = [c for c in dolu.columns if not c.endswith(GOSTERGE_EKI)]
    assert not dolu[ozellikler].isna().any().any()
    assert dolu.index.equals(Xm.index)
    for c in SAYISAL:
        gozlenen = ~maske[c]
        assert np.allclose(dolu.loc[gozlenen, c], X.loc[gozlenen, c])
    for c in KATEGORIK:
        assert set(dolu[c].unique()) <= set(X[c].unique())
    if yontem == "mean_indicator":
        assert [c for c in dolu.columns if c.endswith(GOSTERGE_EKI)] == [c + GOSTERGE_EKI for c in SAYISAL + KATEGORIK]
        assert np.array_equal(dolu["a" + GOSTERGE_EKI].to_numpy(), maske["a"].astype(float).to_numpy())


def test_coklu_degiskenli_yontemler_korelasyonu_kullanir(veri):
    X, _ = veri
    Xm, maske = eksiklik_olustur(X, SAYISAL, KATEGORIK, 0.3, "mcar", turet_rng(4), 4.0, SIRA)
    olcek = X[SAYISAL].std(ddof=0)
    hata = {}
    for y in ("mean", "knn", "iterative"):
        d = doldurucu_olustur(y, SAYISAL, KATEGORIK, _cfg(), 0).fit(Xm).transform(Xm)
        hata[y] = doldurma_hatasi(X, d, maske, SAYISAL, KATEGORIK, olcek)["nmae"]
    assert hata["iterative"] < hata["mean"] and hata["knn"] < hata["mean"]


def test_dolduruculu_ogrenme_yalniz_egitimden(veri):
    X, _ = veri
    egitim, test = X.iloc[:300].copy(), X.iloc[300:].copy()
    egitim.loc[egitim.index[:60], "a"] = np.nan
    test.loc[test.index[:10], "a"] = np.nan
    imp = doldurucu_olustur("mean", SAYISAL, KATEGORIK, _cfg(), 0).fit(egitim)
    beklenen = egitim["a"].mean()
    assert np.allclose(imp.transform(test).loc[test.index[:10], "a"], beklenen)


def test_doldurucu_hatalari_aciklayici(veri):
    X, _ = veri
    with pytest.raises(DoldurmaHatasi):
        MixedTypeImputer(SAYISAL, KATEGORIK, strategy="yanlis").fit(X)
    with pytest.raises(DoldurmaHatasi):
        MixedTypeImputer(SAYISAL, KATEGORIK).fit(X.drop(columns=["a"]))
    bos = X.copy()
    bos["a"] = np.nan
    with pytest.raises(DoldurmaHatasi) as e:
        MixedTypeImputer(SAYISAL, KATEGORIK).fit(bos)
    assert "tamamen boş" in str(e.value)
    with pytest.raises(DoldurmaHatasi):
        MixedTypeImputer(SAYISAL, KATEGORIK).fit(X.to_numpy())


# --------------------------------------------------------------- pipeline
@pytest.mark.parametrize("model", ["logreg", "random_forest"])
def test_iki_asamali_ve_tam_pipeline_ayni_tahmin(veri, model):
    X, y = veri
    Xm, _ = eksiklik_olustur(X, SAYISAL, KATEGORIK, 0.3, "mcar", turet_rng(6), 4.0, SIRA)
    tr, te = Xm.iloc[:300], Xm.iloc[300:]
    cfg = _cfg()
    imp = doldurucu_olustur("mean_indicator", SAYISAL, KATEGORIK, cfg, 0)
    imp.fit(tr)
    alt = alt_boru_hatti(model, SAYISAL, KATEGORIK, cfg, 0).fit(imp.transform(tr), y.iloc[:300])
    iki_asama = alt.predict_proba(imp.transform(te))[:, 1]

    tam = tam_boru_hatti(doldurucu_olustur("mean_indicator", SAYISAL, KATEGORIK, cfg, 0),
                         alt_boru_hatti(model, SAYISAL, KATEGORIK, cfg, 0))
    tam.fit(tr, y.iloc[:300])
    assert np.allclose(iki_asama, tam.predict_proba(te)[:, 1])


# ------------------------------------------------------------------ metrik
def test_doldurma_hatasi_elle_hesapla():
    gercek = pd.DataFrame({"s": [1.0, 2.0, 3.0, 4.0], "k": ["a", "b", "a", "b"]})
    dolu = pd.DataFrame({"s": [1.0, 3.0, 3.0, 2.0], "k": ["a", "a", "a", "b"]})
    maske = pd.DataFrame({"s": [False, True, False, True], "k": [False, True, False, False]})
    sonuc = doldurma_hatasi(gercek, dolu, maske, ["s"], ["k"], pd.Series({"s": 2.0}))
    assert sonuc["nmae"] == pytest.approx((1 + 2) / 2 / 2.0)
    assert sonuc["cat_acc"] == 0.0


def test_ust_k_ve_esitlik_kurali():
    a = pd.Series({"f1": 0.5, "f2": 0.4, "f3": 0.3, "f4": 0.2})
    b = pd.Series({"f1": 0.1, "f2": 0.5, "f3": 0.4, "f4": 0.0})
    assert en_onemli_k(a, 2) == ["f1", "f2"]
    assert ust_k_kesisim(a, b, 2) == 1
    assert ust_k_kesisim(a, a, 3) == 3
    esit = pd.Series({"b": 0.1, "a": 0.1, "c": 0.0})
    assert en_onemli_k(esit, 1) == ["a"]


# --------------------------------------------------------------- hata yönetimi
def test_korumali_zincir_ve_rapor():
    with pytest.raises(ProjeHatasi) as e:
        with korumali("deneme aşaması", ProjeHatasi):
            {}["yok"]
    assert e.value.asama == "deneme aşaması" and isinstance(e.value.__cause__, KeyError)
    rapor = hata_raporu(e.value, "log.txt")
    assert "deneme aşaması" in rapor and "Olası nedenler" in rapor and "log.txt" in rapor


def test_yapilandirma_dogrulama():
    dogrula(Config())
    for kotu in (Config(rates=(0.0,)), Config(methods=("yok",)), Config(seeds=(1, 1)), Config(test_size=1.5)):
        with pytest.raises(YapilandirmaHatasi):
            dogrula(kotu)


def test_parmak_izi_yalniz_deney_ayarlarina_baglidir():
    assert Config().parmak_izi() == Config(n_jobs=4, resume=False).parmak_izi()
    assert Config().parmak_izi() != Config(rf_trees=5).parmak_izi()


def test_ozetle_basarisizlari_dislar():
    df = pd.DataFrame({"g": ["a"] * 3, "v": [1.0, 3.0, 99.0], "durum": ["ok", "ok", "hata"]})
    o = an.ozetle(df, ["g"], ["v"])
    assert o["v_ort"].iloc[0] == 2.0 and o["n_gecerli"].iloc[0] == 2
