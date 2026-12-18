"""İki açık veri setinin okunması ve doğrulanması.

German Credit : 1000 örnek, 7 sayısal + 13 kategorik öznitelik; hedef kötü kredi riski (1).
Online Shoppers: 12330 oturum, 10 sayısal + 7 kategorik öznitelik; hedef satın alma (Revenue).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import GERMAN_DOSYA, SHOPPERS_DOSYA, VERI_ETIKET, Config
from .errors import VeriHatasi, korumali

GERMAN_SUTUNLAR = [
    ("checking_status", "k"), ("duration", "s"), ("credit_history", "k"), ("purpose", "k"),
    ("credit_amount", "s"), ("savings", "k"), ("employment_since", "k"), ("installment_rate", "s"),
    ("personal_status_sex", "k"), ("other_debtors", "k"), ("residence_since", "s"), ("property", "k"),
    ("age", "s"), ("other_installment_plans", "k"), ("housing", "k"), ("existing_credits", "s"),
    ("job", "k"), ("liable_people", "s"), ("telephone", "k"), ("foreign_worker", "k"),
]

SHOPPERS_SAYISAL = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
SHOPPERS_KATEGORIK = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]


@dataclass
class Dataset:
    ad: str
    etiket: str
    X: pd.DataFrame
    y: pd.Series
    numeric_cols: list
    categorical_cols: list
    pozitif_sinif: str

    @property
    def ozellikler(self) -> list:
        return list(self.numeric_cols) + list(self.categorical_cols)


def _dosya_var_mi(yol: Path, ad: str) -> None:
    if not Path(yol).exists():
        raise VeriHatasi(
            f"{ad} veri dosyası bulunamadı: {yol}",
            asama=f"{ad} dosyasını arama",
            olasi_nedenler=[
                "Komut proje kök klasörü dışından çalıştırılmış olabilir.",
                "veri/ klasörü taşınmış ya da dosya adı değişmiş olabilir.",
            ],
            cozum="Dosyayı veri/ altındaki beklenen konuma koyun ya da config.py içindeki yolu güncelleyin.",
        )


def _kategorikleri_hazirla(X: pd.DataFrame, kolonlar: list) -> pd.DataFrame:
    for c in kolonlar:
        X[c] = X[c].astype(str).astype(object)
    return X


def yukle_german(yol: Path = GERMAN_DOSYA) -> Dataset:
    _dosya_var_mi(yol, "German Credit")
    adlar = [a for a, _ in GERMAN_SUTUNLAR]
    with korumali("German Credit dosyasını okuma", VeriHatasi,
                  cozum="german.data dosyasının orijinal UCI sürümü olduğunu (boşlukla ayrılmış, 21 sütun) kontrol edin."):
        df = pd.read_csv(yol, sep=r"\s+", header=None, names=adlar + ["class"], engine="python")

    if df.shape[1] != 21 or len(df) == 0:
        raise VeriHatasi(f"German Credit beklenmeyen boyutta: {df.shape} (beklenen: 1000 x 21)",
                         asama="German Credit doğrulama")
    if df.isna().any().any():
        raise VeriHatasi("German Credit içinde eksik değer bulundu; proje eksiksiz özgün veri varsayar.",
                         asama="German Credit doğrulama",
                         cozum="Veri dosyasını UCI'den yeniden indirin.")
    if set(df["class"].unique()) != {1, 2}:
        raise VeriHatasi(f"Hedef sınıf değerleri beklenmedik: {sorted(df['class'].unique())}",
                         asama="German Credit doğrulama")

    sayisal = [a for a, t in GERMAN_SUTUNLAR if t == "s"]
    kategorik = [a for a, t in GERMAN_SUTUNLAR if t == "k"]
    X = df[adlar].copy()
    X[sayisal] = X[sayisal].astype(float)
    X = _kategorikleri_hazirla(X, kategorik)
    y = (df["class"] == 2).astype(int)
    return Dataset("german", VERI_ETIKET["german"], X, y, sayisal, kategorik, "kötü kredi riski")


def yukle_shoppers(yol: Path = SHOPPERS_DOSYA) -> Dataset:
    _dosya_var_mi(yol, "Online Shoppers")
    with korumali("Online Shoppers dosyasını okuma", VeriHatasi,
                  cozum="CSV'nin UCI'deki orijinal sürüm olduğunu kontrol edin."):
        df = pd.read_csv(yol)

    gerekli = SHOPPERS_SAYISAL + SHOPPERS_KATEGORIK + ["Revenue"]
    yok = [c for c in gerekli if c not in df.columns]
    if yok:
        raise VeriHatasi(f"Online Shoppers dosyasında şu sütunlar yok: {yok}",
                         asama="Online Shoppers doğrulama",
                         olasi_nedenler=["Dosya farklı bir sürüm olabilir.", "Başlık satırı bozulmuş olabilir."])
    if df[gerekli].isna().any().any():
        raise VeriHatasi("Online Shoppers içinde eksik değer bulundu; proje eksiksiz özgün veri varsayar.",
                         asama="Online Shoppers doğrulama")

    X = df[SHOPPERS_SAYISAL + SHOPPERS_KATEGORIK].copy()
    X[SHOPPERS_SAYISAL] = X[SHOPPERS_SAYISAL].astype(float)
    X = _kategorikleri_hazirla(X, SHOPPERS_KATEGORIK)
    y = df["Revenue"].astype(int)
    if y.nunique() != 2:
        raise VeriHatasi("Revenue sütunu ikili değil.", asama="Online Shoppers doğrulama")
    return Dataset("shoppers", VERI_ETIKET["shoppers"], X, y, list(SHOPPERS_SAYISAL),
                   list(SHOPPERS_KATEGORIK), "satın alma gerçekleşti")


def yukle(ad: str, cfg: Config | None = None) -> Dataset:
    """Ada göre veri setini yükler; cfg.max_rows verilmişse sınıf oranını koruyarak küçültür."""
    if ad == "german":
        ds = yukle_german()
    elif ad == "shoppers":
        ds = yukle_shoppers()
    else:
        raise VeriHatasi(f"Bilinmeyen veri seti: {ad!r}", asama="veri yükleme")

    if cfg is not None and cfg.max_rows and len(ds.X) > cfg.max_rows:
        with korumali("veri setini alt örnekleme", VeriHatasi):
            X, _, y, _ = train_test_split(ds.X, ds.y, train_size=cfg.max_rows,
                                          stratify=ds.y, random_state=0)
        ds.X = X.sort_index().reset_index(drop=True)
        ds.y = y.sort_index().reset_index(drop=True)
    return ds
