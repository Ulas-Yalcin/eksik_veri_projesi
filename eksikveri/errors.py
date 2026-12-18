"""Projeye özgü hata sınıfları ve hata açıklama yardımcıları.

Amaç, bir şey ters gittiğinde yalnızca ham istisna metnini değil;
hangi aşamada, hangi olası nedenle ve nasıl düzeltilebileceğini de göstermektir.
"""

from __future__ import annotations

from contextlib import contextmanager


class ProjeHatasi(Exception):
    """Projedeki tüm özel hataların tabanı."""

    def __init__(self, mesaj, *, asama=None, olasi_nedenler=None, cozum=None):
        super().__init__(mesaj)
        self.mesaj = mesaj
        self.asama = asama
        self.olasi_nedenler = list(olasi_nedenler or [])
        self.cozum = cozum

    def __str__(self):
        return self.mesaj


class YapilandirmaHatasi(ProjeHatasi):
    """Ayarlar tutarsız ya da geçersiz."""


class OrtamHatasi(ProjeHatasi):
    """Python sürümü, paket eksikliği veya sürüm uyumsuzluğu."""


class VeriHatasi(ProjeHatasi):
    """Veri dosyası okunamadı ya da beklenen biçimde değil."""


class EksiklikHatasi(ProjeHatasi):
    """Eksiklik üretimi sırasında bir tutarsızlık oluştu."""


class DoldurmaHatasi(ProjeHatasi):
    """Doldurma yöntemi çalışmadı ya da çıktısı geçersiz."""


class ModelHatasi(ProjeHatasi):
    """Model eğitimi, tahmin veya önem hesabı başarısız oldu."""


class YetersizVeriHatasi(ProjeHatasi):
    """Satır silme sonrası eğitim için yeterli örnek kalmadı."""


class AnalizHatasi(ProjeHatasi):
    """Sonuçların toplanması ve tablolanması sırasında sorun çıktı."""


class RaporHatasi(ProjeHatasi):
    """Grafik veya rapor dosyaları yazılamadı."""


def ipucu_uret(exc: BaseException) -> list[str]:
    """Bir istisna için olası nedenleri listeler (tür ve mesaj metnine göre)."""
    tur = type(exc).__name__
    mesaj = str(exc)
    kucuk = mesaj.lower()
    ipuclari: list[str] = []

    if isinstance(exc, FileNotFoundError):
        ipuclari.append("Dosya yolu yanlış olabilir ya da dosya proje klasörüne kopyalanmamış olabilir.")
        ipuclari.append("Komutu proje kök klasöründen (main.py'nin bulunduğu yer) çalıştırdığınızdan emin olun.")
    elif isinstance(exc, PermissionError):
        ipuclari.append("Dosya başka bir programda (ör. Excel) açık olabilir veya yazma izni yoktur.")
    elif isinstance(exc, (ModuleNotFoundError, ImportError)):
        ipuclari.append("Gerekli paket kurulu değil ya da sürümü uyumsuz: pip install -r requirements.txt")
        ipuclari.append("VS Code'da sağ alttan doğru Python yorumlayıcısının (sanal ortam) seçili olduğunu kontrol edin.")
    elif isinstance(exc, MemoryError) or "unable to allocate" in kucuk:
        ipuclari.append("Bellek yetersiz. n_jobs değerini düşürün veya --hizli ile küçük bir deneme yapın.")
    elif isinstance(exc, KeyError):
        ipuclari.append("İstenen sütun/anahtar mevcut değil; yazımı ve büyük-küçük harf farkını kontrol edin.")
    elif isinstance(exc, UnicodeDecodeError):
        ipuclari.append("Dosya kodlaması beklenenden farklı olabilir (UTF-8 yerine başka bir kodlama).")
    elif tur in {"ParserError", "EmptyDataError"}:
        ipuclari.append("CSV/veri dosyası bozuk, boş ya da ayraç beklenenden farklı.")
    elif tur == "NotFittedError":
        ipuclari.append("Bir dönüştürücü ya da model fit edilmeden kullanılmış.")
    elif tur in {"TerminatedWorkerError", "BrokenProcessPool"}:
        ipuclari.append("Paralel çalışan süreç ani şekilde kapandı (genellikle bellek yetersizliği).")
        ipuclari.append("n_jobs=1 ile yeniden deneyip asıl hatayı görebilirsiniz.")
    elif isinstance(exc, OSError):
        ipuclari.append("Disk dolu olabilir veya klasör/dosya erişiminde bir sorun var.")
    elif isinstance(exc, ZeroDivisionError):
        ipuclari.append("Bir oran ya da standart sapma sıfır bölenle hesaplanmış; sütun sabit değerli olabilir.")

    if "contains nan" in kucuk or "contains infinity" in kucuk:
        ipuclari.append("Bir adıma doldurulmamış NaN ulaşmış: doldurma adımı atlanmış ya da çıktısı eksik kalmış olabilir.")
    if "could not convert string to float" in kucuk:
        ipuclari.append("Kategorik bir sütun sayısal bekleyen bir adıma gitmiş; sütun listelerini kontrol edin.")
    if "only one class" in kucuk or "number of classes has to be greater than one" in kucuk:
        ipuclari.append("Eğitim kümesinde tek sınıf kalmış (satır silme sonrası olabilir).")
    if "0 sample" in kucuk or "n_samples=0" in kucuk or "empty" in kucuk:
        ipuclari.append("Eğitim kümesi boş kalmış olabilir; eksiklik oranı çok yüksek ve satır silme uygulanıyor olabilir.")
    if "feature names" in kucuk:
        ipuclari.append("Eğitim ve test verisinde sütun adları ya da sırası farklı.")
    if "shape" in kucuk and "mismatch" in kucuk:
        ipuclari.append("Dizi boyutları uyuşmuyor; indeks hizalamasını kontrol edin.")
    if isinstance(exc, (TypeError, AttributeError)) and not ipuclari:
        ipuclari.append("Kütüphane sürümü kodun beklediğinden farklı olabilir (pandas/scikit-learn).")
        ipuclari.append("pip list ile sürümleri requirements.txt ile karşılaştırın.")

    if not ipuclari:
        ipuclari.append("Beklenmeyen bir durum. Log dosyasındaki tam iz (traceback) bölümüne bakın.")
    return ipuclari


@contextmanager
def korumali(asama: str, hata_sinifi=ProjeHatasi, *, cozum: str | None = None):
    """Bloktaki hatayı aşama bilgisiyle sarmalar.

    Zaten ProjeHatasi olan istisnalar değiştirilmeden geçirilir; diğerleri
    verilen sınıfa dönüştürülür ve orijinal hata zincirde korunur.
    """
    try:
        yield
    except ProjeHatasi as exc:
        if exc.asama is None:
            exc.asama = asama
        raise
    except Exception as exc:
        raise hata_sinifi(
            f"{asama} sırasında {type(exc).__name__}: {exc}",
            asama=asama,
            olasi_nedenler=ipucu_uret(exc),
            cozum=cozum,
        ) from exc


def hata_raporu(exc: BaseException, log_yolu=None) -> str:
    """Kullanıcıya gösterilecek okunaklı hata özeti üretir."""
    satirlar = ["", "=" * 72, "HATA RAPORU", "=" * 72]
    if isinstance(exc, ProjeHatasi):
        satirlar.append(f"Aşama      : {exc.asama or 'belirtilmemiş'}")
        satirlar.append(f"Hata türü  : {type(exc).__name__}")
        satirlar.append(f"Açıklama   : {exc.mesaj}")
        nedenler = exc.olasi_nedenler
        cozum = exc.cozum
    else:
        satirlar.append("Aşama      : belirtilmemiş (beklenmeyen hata)")
        satirlar.append(f"Hata türü  : {type(exc).__name__}")
        satirlar.append(f"Açıklama   : {exc}")
        nedenler = ipucu_uret(exc)
        cozum = None

    if nedenler:
        satirlar.append("Olası nedenler:")
        satirlar.extend(f"  - {n}" for n in nedenler)
    if cozum:
        satirlar.append(f"Önerilen çözüm: {cozum}")

    zincir = []
    neden = exc.__cause__
    while neden is not None:
        zincir.append(f"{type(neden).__name__}: {neden}")
        neden = neden.__cause__
    if zincir:
        satirlar.append("Asıl neden (iç hata):")
        satirlar.extend(f"  > {z}" for z in zincir)

    if log_yolu:
        satirlar.append(f"Tam iz (traceback) için log: {log_yolu}")
    satirlar.append("=" * 72)
    return "\n".join(satirlar)
