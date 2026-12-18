"""Deney yapılandırması ve sabitler.

Deneyi etkileyen tüm ayarlar burada toplanmıştır. Ayarların özeti bir
parmak izine dönüştürülür; ara sonuçlar bu parmak izine göre saklandığından
ayar değiştiğinde eski sonuçlar yanlışlıkla yeniden kullanılmaz.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .errors import YapilandirmaHatasi

KOK = Path(__file__).resolve().parent.parent
VERI_DIZINI = KOK / "veri"

GERMAN_DOSYA = VERI_DIZINI / "german" / "german.data"
SHOPPERS_DOSYA = VERI_DIZINI / "online_shoppers" / "online_shoppers_intention.csv"

# Eksiklik oluşturulacak sütunlar (her veri setinde 2 sayısal + 2 kategorik).
EKSIK_SUTUNLAR = {
    "german": {
        "sayisal": ["credit_amount", "age"],
        "kategorik": ["savings", "employment_since"],
    },
    "shoppers": {
        "sayisal": ["PageValues", "ProductRelated_Duration"],
        "kategorik": ["Month", "VisitorType"],
    },
}

# Değere bağlı eksiklikte kategorik sütunların küçükten büyüğe sıralaması.
# German: tasarruf düzeyi ve istihdam süresi doğal olarak sıralıdır.
# Shoppers: aylar takvim sırasıyla; ziyaretçi türü gözlenme sıklığına göre (artan).
KATEGORI_SIRASI = {
    "german": {
        "savings": ["A65", "A61", "A62", "A63", "A64"],
        "employment_since": ["A71", "A72", "A73", "A74", "A75"],
    },
    "shoppers": {
        "Month": ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "VisitorType": ["Other", "New_Visitor", "Returning_Visitor"],
    },
}

VERI_SETLERI = ("german", "shoppers")
MEKANIZMALAR = ("mcar", "mnar")
YONTEMLER = ("listwise", "mean", "mean_indicator", "knn", "iterative")
MODELLER = ("logreg", "random_forest")

VERI_ETIKET = {"german": "German Credit", "shoppers": "Online Shoppers"}
MEKANIZMA_ETIKET = {"mcar": "Rastgele (MCAR)", "mnar": "Değere bağlı"}
MEKANIZMA_KISA = {"mcar": "MCAR", "mnar": "Değere bağlı"}
YONTEM_ETIKET = {
    "listwise": "Satır silme",
    "mean": "Ortalama / mod",
    "mean_indicator": "Ortalama + gösterge",
    "knn": "kNN",
    "iterative": "Yinelemeli",
}
MODEL_ETIKET = {"logreg": "Lojistik Regresyon", "random_forest": "Random Forest"}

_HASH_DISI = {"n_jobs", "resume", "strict", "cikti_dizini", "tam_pipeline"}


@dataclass(frozen=True)
class Config:
    datasets: tuple = VERI_SETLERI
    seeds: tuple = (11, 23, 42, 57, 91)
    rates: tuple = (0.10, 0.30, 0.50)
    mechanisms: tuple = MEKANIZMALAR
    methods: tuple = YONTEMLER
    models: tuple = MODELLER

    test_size: float = 0.25
    mnar_beta: float = 4.0          # değere bağlı eksiklikte eğim: büyük değer, güçlü bağımlılık
    knn_neighbors: int = 5
    iter_max_iter: int = 10
    rf_trees: int = 200
    lr_max_iter: int = 2000
    perm_repeats: int = 5
    perm_scoring: str = "roc_auc"
    top_k: int = 5

    min_train_rows: int = 30        # satır silme sonrası en az eğitim örneği
    min_rows_per_class: int = 3
    max_rows: int | None = None     # yalnızca hızlı deneme için alt örnekleme

    rehber_tolerans: float = 0.01   # "basit yöntem yeterli" kararında F1 kaybı toleransı
    siralama_tolerans: float = 0.005

    n_jobs: int = 1
    resume: bool = True
    strict: bool = False
    tam_pipeline: bool = False      # True ise her model için doldurucu dahil tam Pipeline yeniden fit edilir
    cikti_dizini: Path = KOK / "sonuclar"

    # --- türetilmiş yollar -------------------------------------------------
    def parmak_izi(self) -> str:
        d = {k: v for k, v in asdict(self).items() if k not in _HASH_DISI}
        return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]

    @property
    def ham_dizin(self) -> Path:
        return Path(self.cikti_dizini) / "ham" / self.parmak_izi()

    @property
    def tablo_dizin(self) -> Path:
        return Path(self.cikti_dizini) / "tablolar"

    @property
    def grafik_dizin(self) -> Path:
        return Path(self.cikti_dizini) / "grafikler"

    @property
    def rapor_dizin(self) -> Path:
        return Path(self.cikti_dizini) / "rapor"

    @property
    def log_dizin(self) -> Path:
        return Path(self.cikti_dizini) / "loglar"

    def hizli(self) -> "Config":
        """Kodun uçtan uca çalıştığını görmek için küçültülmüş ayarlar."""
        return replace(
            self,
            seeds=(11, 23),
            rates=(0.30,),
            rf_trees=40,
            perm_repeats=2,
            max_rows=1500,
            cikti_dizini=Path(self.cikti_dizini) / "hizli_deneme",
        )


def dogrula(cfg: Config) -> None:
    """Ayarların tutarlılığını denetler; sorun varsa nedenini açıklayan hata verir."""
    sorunlar = []
    for ad in cfg.datasets:
        if ad not in VERI_SETLERI:
            sorunlar.append(f"Bilinmeyen veri seti: {ad!r} (geçerli: {VERI_SETLERI})")
    for m in cfg.methods:
        if m not in YONTEMLER:
            sorunlar.append(f"Bilinmeyen doldurma yöntemi: {m!r} (geçerli: {YONTEMLER})")
    for m in cfg.mechanisms:
        if m not in MEKANIZMALAR:
            sorunlar.append(f"Bilinmeyen eksiklik türü: {m!r} (geçerli: {MEKANIZMALAR})")
    for m in cfg.models:
        if m not in MODELLER:
            sorunlar.append(f"Bilinmeyen model: {m!r} (geçerli: {MODELLER})")
    if not cfg.seeds or len(set(cfg.seeds)) != len(cfg.seeds):
        sorunlar.append("Tohum listesi boş olamaz ve tekrar içermemelidir.")
    if not cfg.rates or any(not (0.0 < r < 1.0) for r in cfg.rates):
        sorunlar.append("Eksiklik oranları 0 ile 1 arasında (uçlar hariç) olmalıdır.")
    if not (0.0 < cfg.test_size < 1.0):
        sorunlar.append("test_size 0 ile 1 arasında olmalıdır.")
    if cfg.top_k < 1:
        sorunlar.append("top_k en az 1 olmalıdır.")
    if cfg.knn_neighbors < 1 or cfg.iter_max_iter < 1 or cfg.rf_trees < 1 or cfg.perm_repeats < 1:
        sorunlar.append("knn_neighbors, iter_max_iter, rf_trees ve perm_repeats pozitif olmalıdır.")
    if cfg.n_jobs == 0:
        sorunlar.append("n_jobs 0 olamaz (1 ya da -1 gibi bir değer verin).")
    if sorunlar:
        raise YapilandirmaHatasi(
            "Yapılandırma geçersiz:\n  - " + "\n  - ".join(sorunlar),
            asama="yapılandırma doğrulama",
            cozum="eksikveri/config.py dosyasındaki Config alanlarını veya komut satırı argümanlarını düzeltin.",
        )
