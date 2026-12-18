"""Grafikler (matplotlib)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (MEKANIZMA_KISA, MEKANIZMALAR, MODEL_ETIKET, MODELLER, VERI_ETIKET, YONTEM_ETIKET,
                     YONTEMLER, Config)
from .errors import RaporHatasi, korumali

RENK = {"listwise": "#6b6b6b", "mean": "#1f77b4", "mean_indicator": "#2a9d4b", "knn": "#e08a1e",
        "iterative": "#c9302c"}
ISARET = {"listwise": "s", "mean": "o", "mean_indicator": "D", "knn": "^", "iterative": "v"}


def _kaydet(fig, yol):
    with korumali(f"grafik kaydı ({yol.name})", RaporHatasi, cozum="Grafik klasörüne yazma iznini kontrol edin."):
        yol.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(yol, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return yol


def _cizgi(ozet, dataset, deger, ylabel, baslik, model_bazli, referans_cizgisi=None):
    d = ozet[ozet["dataset"] == dataset]
    modeller = [m for m in MODELLER if m in set(d.get("model", []))] if model_bazli else [None]
    if not modeller:
        return None
    fig, eksenler = plt.subplots(len(modeller), len(MEKANIZMALAR), figsize=(10.5, 3.6 * len(modeller)),
                                 sharey="row", squeeze=False)
    for i, model in enumerate(modeller):
        for j, mek in enumerate(MEKANIZMALAR):
            ax = eksenler[i][j]
            alt = d[d["mechanism"] == mek]
            if model is not None:
                alt = alt[alt["model"] == model]
            for yontem in YONTEMLER:
                s = alt[alt["method"] == yontem].sort_values("rate")
                if s.empty or s[deger + "_ort"].isna().all():
                    continue
                x = s["rate"].to_numpy() * 100
                y = s[deger + "_ort"].to_numpy()
                e = np.nan_to_num(s[deger + "_std"].to_numpy())
                ax.errorbar(x, y, yerr=e, color=RENK[yontem], marker=ISARET[yontem], capsize=3, lw=1.6,
                            ms=5, label=YONTEM_ETIKET[yontem])
            if referans_cizgisi is not None:
                ax.axhline(referans_cizgisi, color="black", lw=0.8, ls=":")
            etiket = MEKANIZMA_KISA[mek] + (f" · {MODEL_ETIKET[model]}" if model else "")
            ax.set_title(etiket, fontsize=10)
            ax.set_xticks(sorted({r * 100 for r in alt["rate"]}))
            ax.set_xlabel("Eksiklik oranı (%)")
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
    h, l = eksenler[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{VERI_ETIKET[dataset]}: {baslik}", fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    return fig


def tum_grafikler(t: dict, v: dict, cfg: Config) -> list:
    """Tüm grafikleri üretir, yazılan dosya yollarını döndürür."""
    klasor = cfg.grafik_dizin
    yazilan = []

    def ekle(fig, ad):
        if fig is not None:
            yazilan.append(_kaydet(fig, klasor / ad))

    for ds in cfg.datasets:
        ekle(_cizgi(t["doldurma_hatasi"], ds, "nmae_test", "Normalleştirilmiş MAE (düşük iyi)",
                    "sayısal sütunlarda doldurma hatası", False), f"doldurma_hatasi_sayisal_{ds}.png")
        ekle(_cizgi(t["doldurma_hatasi"], ds, "cat_acc_test", "Doğru doldurma oranı (yüksek iyi)",
                    "kategorik sütunlarda doldurma doğruluğu", False), f"doldurma_dogrulugu_kategorik_{ds}.png")
        ekle(_cizgi(t["basarim_kaybi"], ds, "acc_loss", "Doğruluk kaybı (referansa göre)",
                    "doğruluk kaybı", True, 0.0), f"dogruluk_kaybi_{ds}.png")
        ekle(_cizgi(t["basarim_kaybi"], ds, "f1_loss", "F1 kaybı (referansa göre)",
                    "F1 kaybı", True, 0.0), f"f1_kaybi_{ds}.png")
        ekle(_cizgi(t["onem_degisimi"], ds, "top5_overlap", f"İlk {cfg.top_k} ortak öznitelik sayısı",
                    "önem sıralaması korunumu", True, float(cfg.top_k)), f"onem_ortak5_{ds}.png")
    ekle(_sure_grafigi(t["sure"], cfg), "calisma_suresi.png")
    for ds in cfg.datasets:
        for model in cfg.models:
            ekle(_onem_isi_haritasi(v["uzun"], ds, model, cfg), f"onem_haritasi_{ds}_{model}.png")
    return yazilan


def _sure_grafigi(sure: pd.DataFrame, cfg: Config):
    fig, eksenler = plt.subplots(1, len(cfg.datasets), figsize=(5.6 * len(cfg.datasets), 3.8), squeeze=False)
    for ax, ds in zip(eksenler[0], cfg.datasets):
        d = sure[sure["dataset"] == ds].groupby(["method", "rate"], sort=False)["imp_suresi_ort"].mean().reset_index()
        for yontem in YONTEMLER:
            s = d[d["method"] == yontem].sort_values("rate")
            if s.empty:
                continue
            ax.plot(s["rate"] * 100, np.maximum(s["imp_suresi_ort"], 1e-4), color=RENK[yontem],
                    marker=ISARET[yontem], lw=1.6, label=YONTEM_ETIKET[yontem])
        ax.set_yscale("log")
        ax.set_title(VERI_ETIKET[ds], fontsize=10)
        ax.set_xlabel("Eksiklik oranı (%)")
        ax.set_ylabel("Doldurma süresi (sn, log ölçek)")
        ax.grid(alpha=0.25, which="both")
    h, l = eksenler[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Doldurma yöntemlerinin çalışma süresi (eğitim uyarlama + dönüştürme)", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig


def _onem_isi_haritasi(uzun: pd.DataFrame, dataset: str, model: str, cfg: Config):
    """En yüksek eksiklik oranında, yönteme göre permütasyon önemi (ilk 10 öznitelik)."""
    en_yuksek = max(cfg.rates)
    d = uzun[(uzun["dataset"] == dataset) & (uzun["model"] == model) & (~uzun["gosterge"])]
    ref = d[d["method"] == "referans"].groupby("ozellik")["onem"].mean().sort_values(ascending=False)
    if ref.empty:
        return None
    ozellikler = list(ref.index[:10])
    fig, eksenler = plt.subplots(1, len(cfg.mechanisms), figsize=(5.4 * len(cfg.mechanisms), 4.4), squeeze=False)
    for ax, mek in zip(eksenler[0], cfg.mechanisms):
        sutunlar = {"Referans": ref.reindex(ozellikler)}
        for yontem in cfg.methods:
            s = d[(d["method"] == yontem) & (d["mechanism"] == mek) & (np.isclose(d["rate"], en_yuksek))]
            if s.empty:
                continue
            sutunlar[YONTEM_ETIKET[yontem]] = s.groupby("ozellik")["onem"].mean().reindex(ozellikler)
        m = pd.DataFrame(sutunlar)
        im = ax.imshow(m.to_numpy(dtype=float), cmap="viridis", aspect="auto")
        ax.set_xticks(range(m.shape[1]))
        ax.set_xticklabels(m.columns, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(m.shape[0]))
        ax.set_yticklabels(m.index, fontsize=8)
        for (i, j), val in np.ndenumerate(m.to_numpy(dtype=float)):
            if np.isfinite(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6.5, color="white")
        ax.set_title(f"{MEKANIZMA_KISA[mek]} · %{int(round(en_yuksek * 100))}", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.suptitle(f"{VERI_ETIKET[dataset]} · {MODEL_ETIKET[model]}: permütasyon önemi ({cfg.perm_scoring})",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig
