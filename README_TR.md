# H-BED — çalıştırma ve yayın arşivi

Bu paket, H-BED makalesinin **ayrı ve bütüncül hesaplama pipeline'ıdır**. Kodun ve yayıma esas sonuçların değiştirilmemesi için çekirdek kaynak dosyalar özgün hash değerleriyle korunmuştur. Geliştirme sürümü isimleri kullanıcıya görünen proje/komut düzeyinde kullanılmaz; imza doğrulaması için çekirdek arşivdeki orijinal adlar ve manifestler bilerek korunmuştur.

## İlk kez çalıştırma (Spyder veya terminal)

1. ZIP'i yerel bir klasöre çıkarın (senkronize OneDrive/Desktop yerine bağımsız yerel klasör önerilir).
2. Python ortamında `python -m pip install -r requirements.txt` çalıştırın.
3. `python run_pipeline.py verify` — mevcut kaynak, saatlik girdiler, 6 temel mimari, sayısal denge ve 10 LaTeX tablo satırının doğrulaması.
4. `python run_pipeline.py reproduce` — optimizasyon yapmadan 10 tablo ve 6 sonuç grafiğini yeniden üretir.
5. `python run_pipeline.py plan` — araştırma planını listeler.
6. `python run_pipeline.py run --mode smoke --baseline-only --run-id trial` — 6 temel mimaride küçük bütçeli test.

Spyder'da `scripts/run_experiments.py` dosyasını açın. İlk aşamada ACTION = "verify" olarak kalsın. Daha sonra ACTION = "run", MODE = "smoke", BASELINE_ONLY = True. Tam analiz için MODE = "research", BASELINE_ONLY = False, ENGINE = "numba" ve yeni RUN_ID kullanın.

Tam araştırma:
```bash
python run_pipeline.py run --mode research --run-id research-001 --engine numba
```

Kodun kesilmesi durumunda aynı komutla devam edin. `--max-initial-cases 30` veya `--max-refinement-runs 20` ile yeni tamamlanacak iş sayısı sınırlandırılabilir. Farklı girdi veya hızlandırıcı için yeni RUN_ID gerekir. Windows erişim engeli oluşursa açık CSV/NPZ dosyalarını kapatın, senkronizasyon dışında deneyin ve aynı komutu tekrarlayın; eski tamamlanan sonuçları silmeyin.

## Yayın arşivi

`results/published/` makalenizdeki değişmez sonuçlar, `results/generated/` yeni çıktılardır. GitHub'a ikincisi yüklenmez. Yeni sonuçlar otomatik olarak eski makaleyi değiştirmez. Tam ham sonuç arşivi ayrı **HBED_Full_Research_Results.zip** dosyası olarak Zenodo'da paylaşılacak şekilde hazırlanmıştır. Bu arşivi incelemek için `python run_pipeline.py verify --full-archive <dosya yolu>` kullanın.

338 vakanın 314'ü fizibil, 24'ü tanısaldır. Bütün 338 saatlik iz fiziksel dengeyi sağlar; bunun her mimarinin tüm ekonomik/çevresel/güvenilirlik sınırlarını sağladığı anlamına gelmediğine dikkat edin. 384 başlangıç vakası, 180 iyileştirme koşusu, 564 aday kütüphanesi ve 642 senaryo eşleştirmesi korunmuştur.

GitHub/Zenodo yayımlama talimatı `docs/release.md`; veri kaynağı ve teknik sınırlar `docs/provenance.md`; lisans `LICENSE` ve `DATA_LICENSE.md`. Lisans seçimi ve üçüncü taraf verilerinin paylaşımı yayımlanmadan önce yazarlar tarafından onaylanmalıdır. DOI henüz üretilmemiştir. Kamuya açık yayın işlemi yapılmamıştır.
