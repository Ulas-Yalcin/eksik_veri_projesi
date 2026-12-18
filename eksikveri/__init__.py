"""Eksik veri doldurma yönteminin tahmin başarımına ve öznitelik önemine etkisi.

Paket yapısı:
    config       deney ayarları ve sabitler
    errors       hata sınıfları, hata açıklama yardımcıları
    datasets     German Credit ve Online Shoppers veri setlerinin okunması
    missingness  kontrollü eksiklik üretimi (MCAR ve değere bağlı)
    imputers     karma tipli veri için doldurma yöntemleri
    models       model ve ön işleme boru hatları, permütasyon önemi
    metrics      doldurma hatası, sınıflandırma skorları, önem karşılaştırması
    experiment   deney döngüsü ve ara sonuç kaydı
    analysis     tablolar, örnek vakalar, rehber kuralları
    plots        grafikler
    report       rapor ve rehber dosyalarının yazımı
"""

__version__ = "1.0.0"
