"""Ölçüm fonksiyonları: doldurma hatası, sınıflandırma skorları, önem karşılaştırması."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .errors import ModelHatasi, korumali


def sayisal_olcekler(X: pd.DataFrame, sayisal: list) -> pd.Series:
    """Hata normalizasyonu için özgün (eksiksiz) verideki standart sapmalar."""
    s = X[sayisal].std(ddof=0)
    return s.where(s > 0, 1.0)


def doldurma_hatasi(gercek: pd.DataFrame, dolu: pd.DataFrame, maske: pd.DataFrame,
                    sayisal: list, kategorik: list, olcek: pd.Series) -> dict:
    """Silinen hücreler üzerinde doldurma hatası.

    Sayısal sütun : normalleştirilmiş MAE = ortalama |doldurulan - gerçek| / sütun std.
    Kategorik     : doğru doldurulan hücre oranı.
    Genel değerler sütun bazlı sonuçların ortalamasıdır (her sütun eşit ağırlıkta).
    """
    with korumali("doldurma hatasının hesaplanması", ModelHatasi):
        if not gercek.index.equals(dolu.index):
            dolu = dolu.reindex(gercek.index)
        sonuc: dict = {}
        nmae, accs = [], []
        n_num = n_kat = 0
        for c in maske.columns:
            m = maske[c].to_numpy()
            if not m.any():
                continue
            if c in sayisal:
                fark = np.abs(dolu[c].to_numpy(dtype=float)[m] - gercek[c].to_numpy(dtype=float)[m])
                v = float(np.mean(fark) / olcek[c])
                sonuc[f"nmae__{c}"] = v
                nmae.append(v)
                n_num += int(m.sum())
            elif c in kategorik:
                dogru = dolu[c].astype(str).to_numpy()[m] == gercek[c].astype(str).to_numpy()[m]
                v = float(np.mean(dogru))
                sonuc[f"acc__{c}"] = v
                accs.append(v)
                n_kat += int(m.sum())
        sonuc["nmae"] = float(np.mean(nmae)) if nmae else np.nan
        sonuc["cat_acc"] = float(np.mean(accs)) if accs else np.nan
        sonuc["n_hucre_sayisal"] = n_num
        sonuc["n_hucre_kategorik"] = n_kat
    return sonuc


def siniflandirma_skorlari(y_gercek, y_tahmin, y_olasilik) -> dict:
    """Doğruluk ve F1 (pozitif sınıf = 1) ile yardımcı olarak ROC-AUC."""
    with korumali("sınıflandırma skorlarının hesaplanması", ModelHatasi):
        return {
            "accuracy": float(accuracy_score(y_gercek, y_tahmin)),
            "f1": float(f1_score(y_gercek, y_tahmin, pos_label=1, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_gercek, y_olasilik)),
        }


def en_onemli_k(onem: pd.Series, k: int) -> list:
    """Önem değerine göre azalan sırada ilk k öznitelik (eşitlikte ad sırası)."""
    d = pd.DataFrame({"ad": onem.index.astype(str), "deger": onem.to_numpy(dtype=float)})
    d = d.sort_values(["deger", "ad"], ascending=[False, True], kind="mergesort")
    return list(d["ad"].head(k))


def ust_k_kesisim(onem_a: pd.Series, onem_b: pd.Series, k: int) -> int:
    return len(set(en_onemli_k(onem_a, k)) & set(en_onemli_k(onem_b, k)))


def sira_korelasyonu(onem_a: pd.Series, onem_b: pd.Series) -> float:
    """Spearman sıra korelasyonu (bir taraf sabitse NaN)."""
    b = onem_b.reindex(onem_a.index)
    if onem_a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    r = spearmanr(onem_a.to_numpy(dtype=float), b.to_numpy(dtype=float)).statistic
    return float(r)
