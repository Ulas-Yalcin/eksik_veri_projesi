# Eksik Veri Doldurma Yönteminin Tahmin Başarımına ve Öznitelik Önem Sıralamasına Etkisi

Proje 8 için kaynak kod. Eksik değer içermeyen iki veri setinde (UCI German Credit, UCI Online Shoppers Purchasing Intention)
kontrollü eksiklik oluşturulur; beş doldurma yöntemi iki modelle karşılaştırılır; doldurma hatası, başarım kaybı ve
permütasyon önemi sıralaması değişimi ölçülür.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

VS Code'da klasörü açın, sağ alttan `.venv` yorumlayıcısını seçin. Çalıştırma ayarları `.vscode/launch.json` içindedir (F5).

## Çalıştırma

```bash
python main.py kontrol                 # ortam ve veri denetimi, deney çalıştırmaz
python main.py hepsi --hizli --siki    # küçük deneme: kodun uçtan uca çalıştığını gösterir
python main.py hepsi --n-jobs -1       # tam deney + tablolar + grafikler + rapor
python main.py calistir                # yalnızca deneyler (kaldığı yerden sürer)
python main.py analiz                  # yalnızca tablo/grafik/rapor üretimi
python -m pytest testler               # birim testleri
```

Seçenekler: `--veri-setleri german shoppers`, `--tohumlar 11 23`, `--sifirdan`, `--siki` (ilk hatada dur),
`--tam-pipeline` (her model için doldurucu dahil Pipeline'ı yeniden fit et), `--cikti klasor`.

Tam deney 2 veri seti × 2 eksiklik türü × 3 oran × 5 yöntem × 2 model × 5 tohum kurulumunu kapsar. Süre makineye bağlıdır;
Online Shoppers'taki kNN ve yinelemeli doldurma tek çağrıda yaklaşık on saniye sürer, bu yüzden `--n-jobs -1` önerilir.
Her blok bitince diske yazıldığı için işlem kesilirse aynı komutla devam edilir. Ayarlar değişirse sonuçlar yeni bir klasörde (ayar
parmak izine göre) tutulur, eski sonuçlar karışmaz.

## Çıktılar (`sonuclar/`)

| Klasör | İçerik |
|---|---|
| `tablolar/` | Özet tablolar (`tablo_*.csv`), ham kayıtlar (`ham_*.csv`), örnek vakalar, rehber tablosu |
| `grafikler/` | Doldurma hatası, doğruluk/F1 kaybı, önem korunumu, çalışma süresi, önem ısı haritaları |
| `rapor/` | `rapor.md` (proje raporu), `rehber.md` ve `rehber.html` (tek sayfalık rehber), `ornekler.md` |
| `loglar/` | Her çalıştırmanın ayrıntılı logu (tam hata izleri burada) |

Rapordaki ve rehberdeki sayısal ifadeler tablolardan otomatik üretilir. Rapor başlığındaki kimlik bilgilerini değiştirmek için `eksikveri/report.py` içindeki rapor şablonunu güncelleyin.

## Hata durumunda

Hatalar aşama, olası neden ve önerilen çözümle birlikte ekrana yazılır; tam iz `sonuclar/loglar/` altındadır. Tek bir yöntem
başarısız olursa deney durmaz, o hücre "hata" ya da "yetersiz_veri" olarak kaydedilir ve nedeni `tablo_basarisiz.csv` içinde görünür.
Kökeni bulmak için `--siki --n-jobs 1` ile çalıştırıp VS Code'da hata ayıklayıcıyı kullanabilirsiniz.

## Yapı

```
main.py                 komut satırı girişi
eksikveri/
  config.py             tüm ayarlar (oranlar, tohumlar, eksiklik sütunları, kategori sıraları)
  datasets.py           veri okuma ve doğrulama
  missingness.py        MCAR ve değere bağlı eksiklik
  imputers.py           MixedTypeImputer (SimpleImputer, KNNImputer, IterativeImputer)
  models.py             Pipeline, Lojistik Regresyon, Random Forest, permütasyon önemi
  metrics.py            doldurma hatası, skorlar, önem karşılaştırması
  experiment.py         deney döngüsü, ara kayıt, hata yalıtımı
  analysis.py           özet tablolar, örnek vakalar, rehber kuralı
  plots.py, report.py   grafikler, rapor ve rehber
testler/                birim testleri
veri/                   özgün veri dosyaları
```

## Tasarım kararları

- Eksiklik her veri setinde 2 sayısal + 2 kategorik sütuna, eğitim ve test kümelerine ayrı eklenir. Doldurucu yalnızca eğitimden öğrenir.
- Değere bağlı eksiklikte silinme olasılığı, değerin yüzdelik sırasına göre `exp(β·u)` ile artar (β = 4, `config.py`). Kategorik sütunlarda sıra `KATEGORI_SIRASI` ile tanımlıdır.
- Satır silmede test satırları atılamayacağından test, tam satırlardan öğrenilen ortalama/mod ile doldurulur. Eğitimde kalan örnek sayısı yetersizse kurulum "yetersiz_veri" olarak işaretlenir.
- Doldurma hatası yalnızca silinen test hücrelerinde ölçülür; böylece tüm yöntemler aynı hücreler üzerinde karşılaştırılır.
- Permütasyon önemi doldurulmuş test verisinde, özgün öznitelik bazında hesaplanır (varsayılan ölçüt ROC-AUC); eksiklik gösterge sütunları sıralamaya katılmaz.
- Referans modeller aynı bölmede, eksiksiz veriyle ve aynı ayarlarla eğitilir.
