"""Kontrollü eksiklik üretimi.

mcar : her sütunda değerler eşit olasılıkla, tamamen rastgele silinir.
mnar : bir değerin silinme olasılığı, değerin sütun içindeki yüzdelik sırasına
       bağlı olarak üstel biçimde artar:  p_i  ~  exp(beta * u_i),  u_i in [0, 1].
       Böylece büyük değerler (ör. yüksek kredi tutarı) daha sık kaybolur.

Her iki durumda da silinen hücre sayısı oran * n değerine eşittir; mekanizmalar
yalnızca hangi hücrelerin seçildiğinde ayrılır, oranlar birebir karşılaştırılabilir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .config import MEKANIZMALAR
from .errors import EksiklikHatasi, korumali


def _yuzdelik_skor(seri: pd.Series, sayisal: bool, sira: list | None) -> np.ndarray:
    """Değerleri [0, 1] aralığında yüzdelik sıraya çevirir (eşitlikte ortalama sıra)."""
    n = len(seri)
    if sayisal:
        degerler = seri.to_numpy(dtype=float)
    else:
        if sira is None:
            sira = list(seri.value_counts().sort_values(kind="stable").index)
        konum = {k: i for i, k in enumerate(sira)}
        bilinmeyen = sorted(set(seri.unique()) - set(konum))
        if bilinmeyen:
            raise EksiklikHatasi(
                f"'{seri.name}' sütununda sıralamada tanımlı olmayan kategoriler var: {bilinmeyen}",
                asama="değere bağlı eksiklik üretimi",
                cozum="config.py içindeki KATEGORI_SIRASI listesine bu kategorileri ekleyin.",
            )
        degerler = seri.map(konum).to_numpy(dtype=float)
    if n < 2:
        return np.full(n, 0.5)
    return (rankdata(degerler, method="average") - 1.0) / (n - 1.0)


def eksiklik_olustur(X: pd.DataFrame, sayisal_kolonlar: list, kategorik_kolonlar: list,
                     oran: float, mekanizma: str, rng: np.random.Generator,
                     beta: float = 4.0, kategori_sirasi: dict | None = None):
    """Seçili sütunlara eksiklik ekler.

    Dönen değerler: (eksik içeren kopya, hücre maskesi). Maske yalnızca eksiklik
    eklenen sütunları içerir; True, o hücrenin silindiği anlamına gelir.
    """
    if mekanizma not in MEKANIZMALAR:
        raise EksiklikHatasi(f"Bilinmeyen eksiklik türü: {mekanizma!r}", asama="eksiklik üretimi")
    if not (0.0 < oran < 1.0):
        raise EksiklikHatasi(f"Eksiklik oranı (0,1) aralığında olmalı, verilen: {oran}", asama="eksiklik üretimi")
    kategori_sirasi = kategori_sirasi or {}
    hedefler = list(sayisal_kolonlar) + list(kategorik_kolonlar)
    yok = [c for c in hedefler if c not in X.columns]
    if yok:
        raise EksiklikHatasi(f"Eksiklik eklenecek sütunlar veride yok: {yok}", asama="eksiklik üretimi",
                             olasi_nedenler=["config.py'deki EKSIK_SUTUNLAR listesinde yazım hatası olabilir."])

    n = len(X)
    k = int(round(oran * n))
    if k < 1 or k >= n:
        raise EksiklikHatasi(f"{n} satırda %{oran * 100:.0f} oranı geçerli bir silme sayısı vermiyor (k={k}).",
                             asama="eksiklik üretimi")

    cikti = X.copy()
    maske = pd.DataFrame(False, index=X.index, columns=hedefler)

    for c in hedefler:
        sayisal = c in sayisal_kolonlar
        with korumali(f"'{c}' sütununda {mekanizma} eksiklik üretimi", EksiklikHatasi):
            if mekanizma == "mcar":
                secilen = rng.choice(n, size=k, replace=False)
            else:
                u = _yuzdelik_skor(X[c], sayisal, kategori_sirasi.get(c))
                w = np.exp(beta * u)
                secilen = rng.choice(n, size=k, replace=False, p=w / w.sum())

            if sayisal:
                dizi = X[c].to_numpy(dtype=float, copy=True)
            else:
                dizi = X[c].astype(object).to_numpy(copy=True)
            dizi[secilen] = np.nan
            cikti[c] = dizi
            maske.iloc[secilen, maske.columns.get_loc(c)] = True

        gerceklesen = float(maske[c].mean())
        if abs(gerceklesen - oran) > 0.5 / n + 1e-9:
            raise EksiklikHatasi(
                f"'{c}' için gerçekleşen eksiklik oranı {gerceklesen:.4f}, hedef {oran:.4f}.",
                asama="eksiklik doğrulama",
            )
    return cikti, maske
