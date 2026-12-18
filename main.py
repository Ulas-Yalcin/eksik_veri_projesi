"""Komut satırı girişi.

Kullanım (proje kök klasöründen):
    python main.py kontrol              ortam ve veri dosyalarını denetler (deney çalıştırmaz)
    python main.py calistir [--hizli]   deneyleri çalıştırır, ara sonuçları kaydeder
    python main.py analiz   [--hizli]   tablo, grafik, örnek, rehber ve raporu üretir
    python main.py hepsi    [--hizli]   calistir + analiz
"""

from __future__ import annotations

import argparse
import platform
import sys
from dataclasses import replace
from pathlib import Path

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))

from eksikveri.errors import OrtamHatasi, ProjeHatasi, hata_raporu, korumali  # noqa: E402


def ortam_kontrolu() -> dict:
    """Python sürümünü ve gerekli paketleri denetler; sürümleri döndürür."""
    if sys.version_info < (3, 10):
        raise OrtamHatasi(f"Python {platform.python_version()} çok eski; en az 3.10 gerekir.",
                          asama="ortam denetimi", cozum="Python 3.10 veya üstünü kurun.")
    asgari = {"numpy": (1, 24), "pandas": (2, 0), "scipy": (1, 10), "sklearn": (1, 4),
              "matplotlib": (3, 7), "joblib": (1, 2)}
    surumler = {}
    eksik, eski = [], []
    for ad, kucuk in asgari.items():
        try:
            modul = __import__(ad)
        except ImportError:
            eksik.append("scikit-learn" if ad == "sklearn" else ad)
            continue
        s = getattr(modul, "__version__", "0")
        surumler[ad] = s
        try:
            ana = tuple(int(p) for p in s.split(".")[:2])
        except ValueError:
            ana = kucuk
        if ana < kucuk:
            eski.append(f"{ad} {s} (en az {'.'.join(map(str, kucuk))})")
    if eksik or eski:
        raise OrtamHatasi(
            "Paket sorunu: " + "; ".join(([f"eksik: {', '.join(eksik)}"] if eksik else []) +
                                         ([f"eski: {', '.join(eski)}"] if eski else [])),
            asama="ortam denetimi",
            olasi_nedenler=["Sanal ortam etkin değil ya da VS Code farklı bir yorumlayıcı kullanıyor."],
            cozum="pip install -r requirements.txt")
    return surumler


def veri_kontrolu(cfg) -> None:
    from eksikveri import datasets as veri
    from eksikveri.config import EKSIK_SUTUNLAR, KATEGORI_SIRASI

    for ad in cfg.datasets:
        ds = veri.yukle(ad)
        sutunlar = EKSIK_SUTUNLAR[ad]
        yok = [c for c in sutunlar["sayisal"] + sutunlar["kategorik"] if c not in ds.X.columns]
        if yok:
            raise ProjeHatasi(f"{ad}: eksiklik sütunları veride yok: {yok}", asama="veri denetimi")
        for c, sira in KATEGORI_SIRASI[ad].items():
            gercek = set(ds.X[c].unique())
            if gercek != set(sira):
                raise ProjeHatasi(f"{ad}.{c}: sıralama listesi veriyle uyuşmuyor. Veride olup listede olmayan: "
                                  f"{sorted(gercek - set(sira))}; listede olup veride olmayan: {sorted(set(sira) - gercek)}",
                                  asama="veri denetimi", cozum="config.py → KATEGORI_SIRASI")
        print(f"  {ad}: {ds.X.shape[0]} satır, {len(ds.numeric_cols)} sayısal + {len(ds.categorical_cols)} kategorik, "
              f"pozitif sınıf %{ds.y.mean() * 100:.1f}")


def argumanlar(argv=None):
    p = argparse.ArgumentParser(description="Eksik veri doldurma deneyleri (Proje 8)")
    p.add_argument("komut", choices=["kontrol", "calistir", "analiz", "hepsi"])
    p.add_argument("--hizli", action="store_true", help="küçük ayarlarla çabuk deneme (sonuçlar ayrı klasöre yazılır)")
    p.add_argument("--n-jobs", type=int, default=1, help="paralel görev sayısı (-1: tüm çekirdekler)")
    p.add_argument("--veri-setleri", nargs="+", help="örn: german shoppers")
    p.add_argument("--tohumlar", nargs="+", type=int, help="örn: 11 23 42 57 91")
    p.add_argument("--sifirdan", action="store_true", help="kayıtlı ara sonuçları yok say, baştan çalıştır")
    p.add_argument("--siki", action="store_true", help="ilk hatada dur (hata ayıklama için)")
    p.add_argument("--tam-pipeline", action="store_true", help="her model için doldurucu dahil tüm Pipeline'ı yeniden fit et")
    p.add_argument("--cikti", type=Path, help="sonuç klasörü")
    return p.parse_args(argv)


def yapilandirma(a):
    from eksikveri.config import Config

    cfg = Config()
    if a.cikti:
        cfg = replace(cfg, cikti_dizini=a.cikti)
    if a.hizli:
        cfg = cfg.hizli()
    degisim = {"n_jobs": a.n_jobs, "resume": not a.sifirdan, "strict": a.siki, "tam_pipeline": a.tam_pipeline}
    if a.veri_setleri:
        degisim["datasets"] = tuple(a.veri_setleri)
    if a.tohumlar:
        degisim["seeds"] = tuple(a.tohumlar)
    return replace(cfg, **degisim)


def main(argv=None) -> int:
    a = argumanlar(argv)
    log_yolu = None
    try:
        surumler = ortam_kontrolu()
        from eksikveri import analysis, experiment, plots, report
        from eksikveri.config import dogrula
        from eksikveri.utils import logging_kur, logger_al

        cfg = yapilandirma(a)
        dogrula(cfg)
        log_yolu = logging_kur(cfg.log_dizin)
        log = logger_al()
        log.info("Sürümler: %s", ", ".join(f"{k} {v}" for k, v in surumler.items()))

        if a.komut == "kontrol":
            print("Ortam: tamam\n  " + ", ".join(f"{k} {v}" for k, v in surumler.items()))
            print("Veri dosyaları:")
            veri_kontrolu(cfg)
            print(f"Ayar parmak izi: {cfg.parmak_izi()}")
            return 0

        if a.komut in ("calistir", "hepsi"):
            ozet = experiment.calistir(cfg, log_yolu)
            hatali = [s for s in ozet if s["hata"]]
            log.info("Çalıştırma bitti: %d görev, %d hatalı", len(ozet), len(hatali))
            if hatali:
                raise ProjeHatasi(f"{len(hatali)} görev tamamlanamadı: " +
                                  "; ".join(f"{h['dataset']}/s{h['seed']}: {h['hata']}" for h in hatali),
                                  asama="deney çalıştırma", cozum=f"Ayrıntı için log dosyasına bakın: {log_yolu}")

        if a.komut in ("analiz", "hepsi"):
            v = analysis.topla(cfg)
            t = analysis.ozet_tablolari(v)
            report.tablolari_yaz(t, v, cfg)
            grafikler = plots.tum_grafikler(t, v, cfg)
            dosyalar = report.tumunu_yaz(t, v, cfg, grafikler)
            log.info("Tablolar: %s", cfg.tablo_dizin)
            log.info("Grafikler: %s (%d dosya)", cfg.grafik_dizin, len(grafikler))
            log.info("Rapor: %s", ", ".join(str(d) for d in dosyalar))
        return 0

    except KeyboardInterrupt:
        print("\nKullanıcı tarafından durduruldu. Kayıtlı bloklar korunur; aynı komutu yeniden çalıştırarak devam edebilirsiniz.")
        return 130
    except ProjeHatasi as exc:
        _logla(exc)
        print(hata_raporu(exc, log_yolu))
        return 1
    except Exception as exc:  # beklenmeyen hata
        _logla(exc)
        print(hata_raporu(exc, log_yolu))
        return 2


def _logla(exc):
    import logging
    import traceback

    logging.getLogger("eksikveri").error("Yakalanmamış hata:\n%s", "".join(traceback.format_exception(exc)))


if __name__ == "__main__":
    sys.exit(main())
