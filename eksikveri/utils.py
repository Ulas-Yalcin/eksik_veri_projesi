"""Küçük yardımcılar: rastgelelik üretimi, zaman ölçümü, loglama."""

from __future__ import annotations

import logging
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

from .errors import OrtamHatasi, korumali


def turet_rng(seed: int, *anahtar) -> np.random.Generator:
    """Tohum ve bir anahtar dizisinden tekrarlanabilir bir üreteç türetir.

    Python'un hash() fonksiyonu süreçler arasında değiştiği için crc32 kullanılır;
    böylece aynı tohum her çalıştırmada aynı eksiklik desenini üretir.
    """
    metin = "|".join(str(a) for a in anahtar).encode("utf-8")
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(metin)]))


class Kronometre:
    """with bloğunun süresini saniye olarak .sure alanına yazar."""

    def __init__(self):
        self.sure = float("nan")
        self._t0 = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.sure = time.perf_counter() - self._t0
        return False


def oran_etiketi(oran: float) -> str:
    return str(int(round(oran * 100)))


def logging_kur(log_dizini: Path, *, ad: str = "eksikveri", dosya: Path | None = None,
                konsol: bool = True) -> Path:
    """Konsol ve dosyaya yazan logger kurar; log dosyasının yolunu döndürür."""
    with korumali("log dizinini hazırlama", OrtamHatasi,
                  cozum="Sonuç klasörüne yazma izniniz olduğundan emin olun."):
        log_dizini = Path(log_dizini)
        log_dizini.mkdir(parents=True, exist_ok=True)
        if dosya is None:
            dosya = log_dizini / f"calisma_{datetime.now():%Y%m%d_%H%M%S}.log"
        dosya = Path(dosya)

    logger = logging.getLogger(ad)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    hedef = str(dosya.resolve())
    var_mi = any(
        isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == hedef
        for h in logger.handlers
    )
    if not var_mi:
        fh = logging.FileHandler(dosya, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s | %(processName)s | %(levelname)s | %(message)s"))
        logger.addHandler(fh)
    if konsol and not any(type(h) is logging.StreamHandler for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(logging.INFO)
        sh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(sh)
    return dosya


def logger_al(ad: str = "eksikveri") -> logging.Logger:
    return logging.getLogger(ad)
