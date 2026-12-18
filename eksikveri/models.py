"""Modeller, ön işleme boru hatları ve permütasyon önemi.

İki aşamalı yapı:
    doldurucu  ->  [ColumnTransformer (ölçekleme + one-hot)  ->  sınıflandırıcı]

Tam boru hattı (Pipeline) bu iki parçanın birleşimidir. Deneylerde doldurucu bir
kez fit edilip iki modelde de kullanılır; cfg.tam_pipeline açıksa her model için
doldurucu dahil tüm Pipeline baştan fit edilir. İkisinin aynı sonucu verdiği
testlerle doğrulanır.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import MODELLER, Config
from .errors import ModelHatasi, korumali
from .imputers import GOSTERGE_EKI


def model_olustur(ad: str, cfg: Config, seed: int):
    """Her kurulumda aynı ayarlarla model üretir."""
    if ad == "logreg":
        return LogisticRegression(max_iter=cfg.lr_max_iter, random_state=seed)
    if ad == "random_forest":
        return RandomForestClassifier(n_estimators=cfg.rf_trees, random_state=seed, n_jobs=1)
    raise ModelHatasi(f"Bilinmeyen model: {ad!r}", asama="model oluşturma", cozum=f"Geçerli modeller: {MODELLER}")


def alt_boru_hatti(model_ad: str, sayisal: list, kategorik: list, cfg: Config, seed: int) -> Pipeline:
    """Doldurulmuş veriyi kodlayıp modele veren boru hattı."""
    kodlayici = ColumnTransformer(
        transformers=[
            ("sayisal", StandardScaler(), list(sayisal)),
            ("kategorik", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(kategorik)),
            ("gosterge", "passthrough", make_column_selector(pattern=GOSTERGE_EKI + "$")),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("kodla", kodlayici), ("model", model_olustur(model_ad, cfg, seed))])


def tam_boru_hatti(doldurucu, alt: Pipeline) -> Pipeline:
    """Doldurucu + kodlama + model: tek bir Pipeline."""
    return Pipeline([("doldur", doldurucu), ("kodla", alt.named_steps["kodla"]), ("model", alt.named_steps["model"])])


def permutasyon_onemi(boru: Pipeline, X_dolu: pd.DataFrame, y, cfg: Config, seed: int) -> pd.Series:
    """Doldurulmuş test verisinde, özgün sütun bazında permütasyon önemi (ortalama azalma)."""
    with korumali("permütasyon önemi hesabı", ModelHatasi):
        sonuc = permutation_importance(boru, X_dolu, y, scoring=cfg.perm_scoring,
                                       n_repeats=cfg.perm_repeats, random_state=seed, n_jobs=1)
    return pd.Series(sonuc.importances_mean, index=X_dolu.columns)
