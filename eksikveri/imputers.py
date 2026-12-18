"""Sayısal ve kategorik sütunları birlikte dolduran, scikit-learn uyumlu dönüştürücü.

Kullanılan yöntemler (hepsi scikit-learn'deki hazır sınıflara dayanır):
    mean       SimpleImputer: sayısalda ortalama, kategorikte en sık değer
    knn        KNNImputer
    iterative  IterativeImputer (varsayılan BayesianRidge)

knn ve iterative yöntemleri sayısal girdi gerektirdiğinden kategorik sütunlar
önce one-hot kodlanır; eksik hücrenin tüm kukla sütunları NaN bırakılır. Doldurma
sonrası her kategorik sütun için en büyük kukla değerin kategorisi seçilir.
Sayısal sütunlar uzaklık ve regresyon adımlarında ölçek etkisi oluşmasın diye
standartlaştırılır, çıktıda özgün ölçeğe döndürülür.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 10):
    try:  # eski sürümlerde IterativeImputer deneysel bayrak ister
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    except ImportError:
        pass
from sklearn.impute import IterativeImputer

from .config import Config
from .errors import DoldurmaHatasi, korumali

GOSTERGE_EKI = "__eksik"
_STRATEJILER = ("mean", "knn", "iterative")

# yöntem adı -> (strateji, gösterge sütunu eklensin mi)
YONTEM_AYARLARI = {
    "listwise": ("mean", False),   # eğitimde satırlar silinir; test için ortalama/mod yedeği kullanılır
    "mean": ("mean", False),
    "mean_indicator": ("mean", True),
    "knn": ("knn", False),
    "iterative": ("iterative", False),
}


class MixedTypeImputer(BaseEstimator, TransformerMixin):
    """DataFrame alır, aynı sütunları dolu olarak DataFrame döndürür.

    Gösterge eklenirse, eğitim verisinde en az bir eksik içeren her sütun için
    '<sütun>__eksik' adlı 0/1 sütunu çıktıya eklenir.
    """

    def __init__(self, numeric_cols, categorical_cols, strategy="mean", add_indicator=False,
                 n_neighbors=5, weights="uniform", max_iter=10, random_state=None):
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.strategy = strategy
        self.add_indicator = add_indicator
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.max_iter = max_iter
        self.random_state = random_state

    # ---------------------------------------------------------------- yardımcılar
    def _sutunlar(self):
        return list(self.numeric_cols) + list(self.categorical_cols)

    def _girdiyi_dogrula(self, X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise DoldurmaHatasi(f"Girdi DataFrame olmalı, gelen tür: {type(X).__name__}",
                                 asama="doldurma girdi doğrulama")
        yok = [c for c in self._sutunlar() if c not in X.columns]
        if yok:
            raise DoldurmaHatasi(f"Doldurucunun beklediği sütunlar girdide yok: {yok}",
                                 asama="doldurma girdi doğrulama",
                                 olasi_nedenler=["Eğitim ve test verisi farklı sütunlarla hazırlanmış olabilir."])
        return X[self._sutunlar()]

    def _bloklar(self, X: pd.DataFrame):
        p, q = len(self.numeric_cols), len(self.categorical_cols)
        num = X[list(self.numeric_cols)].to_numpy(dtype=float, copy=True) if p else np.empty((len(X), 0))
        if q:
            ham = X[list(self.categorical_cols)].astype(object)
            cat = ham.where(ham.notna(), np.nan).to_numpy(copy=True)
        else:
            cat = np.empty((len(X), 0), dtype=object)
        return num, cat

    def _tasarim(self, num: np.ndarray, cat: np.ndarray) -> np.ndarray:
        """Standartlaştırılmış sayısallar + kategorik kukla sütunlar (NaN korunur)."""
        parcalar = []
        if num.shape[1]:
            parcalar.append(self.scaler_.transform(num))
        for j, c in enumerate(self.categorical_cols):
            kategoriler = self.categories_[c]
            sutun = pd.Series(cat[:, j], dtype=object)
            eksik = sutun.isna().to_numpy()
            metin = sutun.map(lambda v: v if pd.isna(v) else str(v))
            konum = pd.Index(kategoriler).get_indexer(metin)
            kukla = np.zeros((len(sutun), len(kategoriler)))
            gecerli = konum >= 0
            kukla[np.arange(len(sutun))[gecerli], konum[gecerli]] = 1.0
            kukla[eksik, :] = np.nan
            parcalar.append(kukla)
        return np.hstack(parcalar) if parcalar else np.empty((len(num), 0))

    # --------------------------------------------------------------------- fit
    def fit(self, X, y=None):
        if self.strategy not in _STRATEJILER:
            raise DoldurmaHatasi(f"Geçersiz strateji: {self.strategy!r} (geçerli: {_STRATEJILER})",
                                 asama="doldurucu kurulumu")
        with korumali(f"doldurucu fit ({self.strategy})", DoldurmaHatasi):
            Xs = self._girdiyi_dogrula(X)
            num, cat = self._bloklar(Xs)

            tamamen_bos = [c for c in self._sutunlar() if Xs[c].isna().all()]
            if tamamen_bos:
                raise DoldurmaHatasi(f"Şu sütunlar eğitim verisinde tamamen boş: {tamamen_bos}",
                                     asama="doldurucu fit",
                                     olasi_nedenler=["Eksiklik oranı çok yüksek ya da eğitim kümesi çok küçük."])

            self.num_min_ = np.nanmin(num, axis=0) if num.shape[1] else np.array([])
            self.num_max_ = np.nanmax(num, axis=0) if num.shape[1] else np.array([])
            self.categories_ = {}
            for j, c in enumerate(self.categorical_cols):
                degerler = pd.Series(cat[:, j], dtype=object).dropna().astype(str).unique()
                self.categories_[c] = np.array(sorted(degerler), dtype=object)

            self.indicator_cols_ = [c for c in self._sutunlar() if Xs[c].isna().any()] if self.add_indicator else []

            if self.strategy == "mean":
                self.num_imputer_ = SimpleImputer(strategy="mean").fit(num) if num.shape[1] else None
                self.cat_imputer_ = (SimpleImputer(strategy="most_frequent", missing_values=np.nan).fit(cat)
                                     if cat.shape[1] else None)
            else:
                self.scaler_ = StandardScaler().fit(num) if num.shape[1] else None
                Z = self._tasarim(num, cat)
                if self.strategy == "knn":
                    self.mv_imputer_ = KNNImputer(n_neighbors=self.n_neighbors, weights=self.weights,
                                                  keep_empty_features=True)
                else:
                    self.mv_imputer_ = IterativeImputer(max_iter=self.max_iter, random_state=self.random_state,
                                                        initial_strategy="mean", keep_empty_features=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    self.mv_imputer_.fit(Z)
        return self

    # --------------------------------------------------------------- transform
    def transform(self, X):
        check_is_fitted(self, "categories_")
        with korumali(f"doldurucu transform ({self.strategy})", DoldurmaHatasi):
            Xs = self._girdiyi_dogrula(X)
            num, cat = self._bloklar(Xs)
            p = num.shape[1]

            if self.strategy == "mean":
                num_dolu = self.num_imputer_.transform(num) if p else num
                cat_dolu = self.cat_imputer_.transform(cat) if cat.shape[1] else cat
            else:
                Z = self._tasarim(num, cat)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    Zi = self.mv_imputer_.transform(Z)
                if p:
                    num_dolu = self.scaler_.inverse_transform(Zi[:, :p])
                    num_dolu = np.clip(num_dolu, self.num_min_, self.num_max_)
                else:
                    num_dolu = num
                cat_dolu = cat.copy()
                konum = p
                for j, c in enumerate(self.categorical_cols):
                    kategoriler = self.categories_[c]
                    blok = Zi[:, konum:konum + len(kategoriler)]
                    konum += len(kategoriler)
                    secilen = kategoriler[np.argmax(blok, axis=1)]
                    bos = pd.isna(cat[:, j])
                    cat_dolu[bos, j] = secilen[bos]

            if p:
                num_dolu = np.where(np.isnan(num), num_dolu, num)  # gözlenen değerler aynen korunur

            parcalar = []
            if p:
                parcalar.append(pd.DataFrame(num_dolu, columns=list(self.numeric_cols), index=Xs.index))
            if cat.shape[1]:
                parcalar.append(pd.DataFrame(cat_dolu, columns=list(self.categorical_cols),
                                             index=Xs.index).astype(object))
            for c in self.indicator_cols_:
                parcalar.append(pd.DataFrame({c + GOSTERGE_EKI: Xs[c].isna().astype(float).to_numpy()},
                                             index=Xs.index))
            sonuc = pd.concat(parcalar, axis=1)

            if sonuc.drop(columns=[c for c in sonuc.columns if c.endswith(GOSTERGE_EKI)]).isna().any().any():
                raise DoldurmaHatasi("Doldurma sonrası hâlâ NaN kalan hücreler var.",
                                     asama="doldurma çıktı doğrulama",
                                     olasi_nedenler=["Yöntem bazı hücreleri dolduramadı (ör. tüm komşular eksik)."])
        return sonuc

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "categories_")
        return np.array(self._sutunlar() + [c + GOSTERGE_EKI for c in self.indicator_cols_], dtype=object)


def doldurucu_olustur(yontem: str, sayisal: list, kategorik: list, cfg: Config, seed: int) -> MixedTypeImputer:
    if yontem not in YONTEM_AYARLARI:
        raise DoldurmaHatasi(f"Bilinmeyen doldurma yöntemi: {yontem!r}", asama="doldurucu oluşturma",
                             cozum=f"Geçerli yöntemler: {sorted(YONTEM_AYARLARI)}")
    strateji, gosterge = YONTEM_AYARLARI[yontem]
    return MixedTypeImputer(
        numeric_cols=list(sayisal), categorical_cols=list(kategorik),
        strategy=strateji, add_indicator=gosterge,
        n_neighbors=cfg.knn_neighbors, max_iter=cfg.iter_max_iter, random_state=seed,
    )
