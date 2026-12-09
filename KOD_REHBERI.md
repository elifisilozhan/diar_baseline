# diar_baseline: Kod Rehberi

Repo: `github.com/elifisilozhan/diar_baseline` (son commit `b70a88d`, 9 Aralık 2026)

Bu rehber reponun bütün kodunu okuyarak hazırlandı. Her dosya için ne yaptığını, girdisini, çıktısını, okurken nelere bakman gerektiğini ve ürettiği sonucu yazdım. Dosyalar, çalıştırıldıkları ve okunmaları gereken sırayla dizili.

---

## 0. Büyük resim

```
                    ┌─────────────────────── VERİ ───────────────────────┐
 HF kopyası (wav+rttm) ── prepare_val.py (val) ── leak/leak_check.py (sızıntı)
          │                                     compare_argmax.py (etiket kontrolü)
          ▼
 align_offsets.py ◄── prep_offsets*.sh ──► offsets.tsv / offsets_val.tsv
          │
          ▼
 dl_films.sh + run_cut.sh ──► ~/LR-ASD/clips/<klip>.mp4   (54 test klibi)

                    ┌──────────────── SES SİSTEMLERİ ─────────────────┐
 diarize.py ──► out/<model>_all/*.rttm ──► eval_der.py ──► DER
   ├─ --oracle_ref_dir     → out/*_oracle       (gerçek kişi sayısı)
   └─ --oracle_clustering  → out/*_oracleclust (kusursuz kümeleme)
 oracle_vad.py  → out/*_oraclevad   (yaklaşık oracle VAD, sonradan düzeltme)
 analyze_errors.py, missed.py, count_limits.py  (hata analizi)

                    ┌──────────── KÜMELEME DENEYLERİ ─────────────────┐
 cache_features.py ──► cache/3.1/{val,test}/*.npz  (bir kez, GPU)
   ├─ sweep.py      → analysis/sweep_3.1/*.csv     (validation'da arama)
   ├─ recluster.py  → out/reclust/*, out/recl_*    (test'te tekrar, CPU)
   └─ bootstrap_der.py                              (farklar anlamlı mı)
 trace_clustering.py → analysis/trace_*/           (konuşmacı hunisi)

                    ┌──────────────── GÖRÜNTÜ ────────────────────────┐
 lrasd/run_asd_all.sh ──► ~/LR-ASD/results/<klip>/{tracks,scores}.pckl
   ├─ lrasd/asd_vs_ref.py, asd_summary.py   (pilot analizleri)
   └─ lrasd/asd_baseline.py → kapsam + çoğunluk oyu + üst sınır DER
```

---

## 1. Veri hazırlama

### `prepare_val.py` (28 satır)
- **Ne yapıyor:** `argmaxinc/ava-avd` veri setinin validation parquet dosyalarından WAV ve RTTM üretiyor.
- **Kontrol ettiği:** Üretilen klip listesi resmî `val.list` ile birebir aynı mı, ve validation filmleriyle test filmleri arasında ortak film var mı.
- **Neden önemli:** Bütün ayar aramaları (sweep) bu validation verisinde yapıldı. Test setine bakmadan parametre seçebilmemizi sağlayan dosya bu.

### `leak/leak_check.py` (17 satır)
- **Ne yapıyor:** AVA-AVD'nin train/val/test film listelerini ve AVA ActiveSpeaker'ın train/val listelerini karşılaştırıyor.
- **Sonuç (README'de):** AVA-AVD'nin üç bölümü ortak film içermiyor. 18 test filminin hiçbiri ActiveSpeaker **train**'de yok, hepsi ActiveSpeaker **val**'de. LR-ASD için "model seçiminde val kullanılmış olabilir" sınırlamasının kaynağı bu.

### `compare_argmax.py` (42 satır)
- **Ne yapıyor:** Kullandığımız HF kopyasındaki test etiketlerini bağımsız bir kopyayla (Argmax) karşılaştırıyor; birini referans, diğerini sistem çıktısı gibi DER'e sokuyor.
- **Sonuç:** 54/54 klip eşleşiyor, 52'si birebir aynı, toplam fark %0.01. Etiketlerimizin doğru olduğunun kanıtı.

### `align_offsets.py` (90 satır): "ses hizalaması"
- **Sorunun cevabı:** Daha önce "klip sesi nereden geldi?" diye sormuştun. Cevap: **HF kopyasındaki klip WAV dosyaları.**
- **Nasıl çalışıyor:**
  1. Filmin ilk 1900 saniyesinin sesini ffmpeg ile mono 16 kHz'e çeviriyor; resmî ön işleme ile aynı.
  2. Klibin **ilk 30 saniyesini** filmin beklenen yerinin çevresinde arıyor. AVA klipleri filmin 15., 20. ve 25. dakikasından alındığı için arama 900, 1200 ve 1500 saniye civarında; aralık 10 s öncesinden 60 s sonrasına.
  3. Arama çapraz korelasyonla yapılıyor (`scipy.signal.correlate`, FFT ile hızlı). Sonuç yerel enerjiye bölünüp normalize ediliyor (NCC): 1.0 = birebir aynı ses.
  4. Aynısını **son 30 saniye** için yapıyor. İki sonuç arasındaki fark (`drift_ms`) klip boyunca kayma olup olmadığını gösteriyor.
- **Okurken bak:** `locate()` fonksiyonundaki normalize etme satırları; `cs` kümülatif enerji hilesi, her konum için enerjiyi tek tek toplamadan hesaplamayı sağlıyor.
- **Sonuç:** NCC 1.0000, kayma 0 ms. HF klipleri filmden örnek örnek kesilmiş.

### `prep_offsets.sh`, `prep_offsets_val.sh`, `fix_val_offsets.sh`
- Her film için: indir → `align_offsets.py` → videoyu sil.
- `fix_val_offsets.sh`: AVA listesinde olmayan 4 validation filmini farklı uzantılarla tekrar deniyor (`curl -I` ile var mı kontrolü) ve bir klip için arama aralığını 400 saniyeye genişletiyor.

### `dl_films.sh` + `run_cut.sh` (ve eski `cut_test_clips.sh`)
- **`dl_films.sh N`:** Klibi eksik olan en fazla N filmi indiriyor. Login node'da çalışıyor (indirme hafif).
- **`run_cut.sh`:** SLURM CPU işi. `offsets.tsv`'deki başlangıç (2. sütun) ve süre (7. sütun) ile ffmpeg kesiyor (`-ss off -t dur`, libx264 + aac), sonra filmi siliyor.
- **`cut_test_clips.sh`:** İkisinin birleşik hâli. Login node'da çalıştırıldığı için yönetici tarafından durdurulmuştu; artık kullanılmıyor.

---

## 2. Ses sistemleri ve değerlendirme

### `diarize.py` (62 satır): bütün ses sonuçlarının kaynağı
- **Ne yapıyor:** Bir pyannote pipeline'ını yükleyip klasördeki bütün WAV'larda çalıştırıyor. Her klip için RTTM, ayrıca `timing.tsv` (süre ölçümü) yazıyor.
- **İki oracle seçeneği:**
  - `--oracle_ref_dir`: referanstaki kişi sayısını `num_speakers` olarak veriyor.
  - `--oracle_clustering`: pyannote'un kendi `OracleClustering` sınıfını takıyor. Her yerel konuşmacı, en çok örtüştüğü gerçek kişiye atanıyor; embedding kullanılmıyor.
- **Okurken bak:**
  - `getattr(result, "speaker_diarization", result)`: community-1 (pyannote 4.x) farklı bir nesne döndürüyor, 3.1 doğrudan Annotation döndürüyor.
  - `torch.cuda.synchronize()`: GPU süresini doğru ölçmek için.

### `eval_der.py` (21 satır): bütün DER sayılarının kaynağı
- **Kritik nokta:** Tek bir `DiarizationErrorRate(collar, skip_overlap=False)` nesnesi bütün kliplerde biriktiriliyor. Toplam DER = toplam hata / toplam konuşma; klip DER'lerinin ortalaması değil.
- `metric.report()` FA / missed / confusion tablosunu basıyor. Sunumdaki bütün dağılımlar bu satırdan geliyor.

### `run_one.sh`, `run_all.sh`, `run_oracle*.sh`
- SLURM sarmalayıcıları. Hepsinde `set -e` var (README'deki "yanıltıcı %0 DER" hatasından sonra eklendi) ve `HF_HUB_OFFLINE=1` (hesaplama node'larında internet yok).

### `oracle_vad.py` (125 satır): dikkat, yaklaşık bir oracle
- Bu **gerçek bir oracle VAD değil**, pyannote'un çıktısını sonradan düzelten bir yaklaşım:
  1. Referansta konuşma olmayan yerlerdeki sistem etiketleri siliniyor (FA → ~0).
  2. Her sistem konuşmacısı için, tek başına konuştuğu yerlerden bir ses merkezi (centroid) hesaplanıyor.
  3. pyannote'un kaçırdığı referans konuşma parçaları dolduruluyor: 0.5 s'den uzunsa embedding benzerliğine göre en yakın konuşmacıya, kısaysa zamanda en yakın konuşmacıya veriliyor.
- **Sonuç:** 3.1 için 32.91, community-1 için 28.13. Literatürdeki oracle VAD (sistem konuşma bölgelerini baştan hazır alıyor) ile birebir aynı şey değil; README de bunu "approximation" diye yazıyor. Sunumda "oracle VAD (yaklaşık)" demek doğru olur.

### `analyze_errors.py` (88 satır)
- Klip başına DER, hata türleri, baskın hata, kişi sayısı hatası ve overlap oranı; `per_clip.csv`'ye yazıyor.
- En kötü 4 klip için referans ve sistem zaman çizelgesi grafikleri çiziyor. Sistem etiketleri en iyi eşleşmeye göre yeniden adlandırıldığı için aynı kişi iki satırda aynı renkte.
- **Sonuçlar (README):** 54 klibin 41'inde kişi sayısı eksik tahmin ediliyor. Missed ile overlap arasında korelasyon 0.68.

### `missed.py`, `count_limits.py`
- **`missed.py <klip>`:** Kaçırılan referans parçalarını film zamanında listeliyor; sahneyi açıp izleyebilmek için.
- **`count_limits.py`:** Yalnızca referansa bakarak pyannote'un sınırlarının ne sıklıkta aşıldığını sayıyor. "Konuşmanın %0.2'sinde 3+ kişi aynı anda, pencerelerin %4'ünde 4+ kişi" sayıları buradan.

---

## 3. Kümeleme deneyleri (en önemli bölüm)

### `cache_features.py` (56 satır): deneyleri hızlandıran fikir
- **Fikir:** Segmentasyon ve embedding pahalı (GPU) ama kümeleme ayarlarından bağımsız. Bir kez hesaplayıp diske yazarsan, kümeleme deneylerini CPU'da saniyeler içinde tekrarlayabilirsin.
- **Nasıl:** pyannote'un `hook` mekanizması kullanılıyor. Pipeline her ara ürünü (`segmentation`, `speaker_counting`, `embeddings`) hook'a veriyor; betik bunları kopyalayıp `npz` olarak saklıyor. Sliding window bilgileri (başlangıç, süre, adım) de saklanıyor ki sonra aynen geri kurulabilsin.
- Aynı zamanda normal çıktıyı da yazıyor; bu, önbellekten yapılan tekrarların doğruluğunu kontrol etmek için.

### `recluster.py` (61 satır)
- Önbellekten yalnızca kümeleme + `reconstruct` + `to_annotation` adımlarını pipeline'ın kendi koduyla çalıştırıyor. `--threshold`, `--min_cluster_size`, `--method`, `--constrained` parametrelerini alıyor.
- **Doğruluğu kanıtlandı:** Average linkage ile önbellekten 46.69 çıktı; GPU ile tam çalıştırma da 46.69 vermişti.

### `sweep.py` (93 satır)
- Eşik × en küçük küme boyutu ızgarasında (varsayılan 0.50–1.00, 0.05 adım × 10 boyut + 3.1'in kendi eşiği) **yalnızca validation'da** DER hesaplayıp CSV'ye yazıyor.
- Sütunlar: DER, FA, missed, conf, tahmini ve gerçek kişi sayısı, kişi sayısı mutlak hatası.
- **Çıktılar:** `analysis/sweep_3.1/val_grid.csv` (centroid), `val_grid_average.csv`, `val_grid_constrained.csv`.

### `bootstrap_der.py` (59 satır)
- **Eşleştirilmiş bootstrap:** Klipler yerine koyarak yeniden örnekleniyor. Her örneklemde iki sistemin DER'i **aynı kliplerde** hesaplanıyor, böylece klip zorluğu eşleşmiş oluyor.
- Okurken bak: her klip için hata ve toplam süre bir kez hesaplanıp `E` matrisinde tutuluyor. Bootstrap yalnızca bu sayıları topluyor, DER'i yeniden hesaplamıyor; bu yüzden hızlı.

### `trace_clustering.py` (153 satır): konuşmacı hunisi
- pyannote'un `AgglomerativeClustering` sınıfını alt sınıflayıp (`TracingAgglomerative`) her aşamada hangi gerçek konuşmacının hayatta kaldığını kaydediyor. Pipeline'ın davranışı değişmiyor (DER aynı 49.08).
- **Aşamalar:**
  - `in_seg`: segmentasyon onu bir pencerede bulmuş mu?
  - `in_train`: en az bir embedding'i filtreden geçmiş mi?
  - `own_raw`: eşik kesiminden sonra çoğunluk sahibi olduğu bir küme var mı?
  - `own_large`: o küme küçük küme kuralından sağ çıkmış mı?
  - `own_output`: son çıktıda kendine ait bir etiketi var mı?
- **İnce bir nokta:** `mcs = min(min_cluster_size, max(1, round(0.1 * len(x))))`. pyannote küçük kliplerde küçük küme sınırını embedding sayısının %10'una indiriyor.
- **Sonuç:** Asıl kayıp küçük küme kuralında. 3.1'de 357 → 205, yani 152 kişi büyük bir kümeye yutuluyor.

### `run_cache.sh`, `run_sweep.sh`, `run_avg.sh`, `run_final.sh`, `run_recluster.sh`, `run_avg_test.sh`, `run_trace_avg.sh`
Yukarıdaki betiklerin SLURM sarmalayıcıları. Hangi deneyin hangi parametreyle yapıldığını görmek için faydalılar.

---

## 4. Görüntü tarafı (`lrasd/`)

Bunlar `~/LR-ASD` içindeki orijinallerin kopyaları; orijinalleri değiştirirsen yeniden kopyalaman gerekiyor.

- **`run_asd_all.sh`:** LR-ASD'yi (`Columbia_test.py`) bütün kliplerde, SLURM dizi işiyle 6 paralel parçada çalıştırıyor. Her klipten sonra yalnızca `.pckl` sonuçlarını `results/`'a kopyalayıp büyük ara klasörü siliyor.
  - **Bilinen tuzak:** `< /dev/null`. Olmadan, Columbia_test içindeki ffmpeg döngünün okuduğu klip listesini "yiyordu" ve her parça yalnızca ilk klibini işliyordu.
- **`asd_vs_ref.py`, `asd_summary.py`:** Pilot analizleri (tek klip): konuşmacı başına "konuşurken görülme" süresi, ve yüz izlerinin film zamanı.
- **`asd_baseline.py` (178 satır):** Bütün test seti analizi.
  - Her şey 10 ms'lik bir ızgaraya çevriliyor (`to_grid` / `from_grid`). `grid` satırı bu dönüşümün sonucu bozmadığını kontrol ediyor.
  - Kapsam istatistikleri ve iz saflığı.
  - **Çoğunluk oyu** (`vote`, `vote_fill`): referans kullanmıyor.
  - **Üst sınır** (`oracle`): konuşan yüz görünen karelerde referans konuşmacılar, pyannote'un en iyi eşleşmesiyle aynı etiketlere çevrilerek yerleştiriliyor.
- **`face_embed.py`:** Her yüz izinden en fazla 10 kare seçiyor (önce konuşan kareler), yüz kutusunu %10 payla kırpıyor, FaceNet (VGGFace2) ile 512 boyutlu vektör çıkarıyor. İz vektörü, bu vektörlerin normalize ortalaması.
  - **İnce nokta:** `tracks.pckl`'daki kare numaraları 25 fps'e göre, çünkü LR-ASD videoyu 25 fps'e çeviriyor. Klibin kendi fps'i farklı olabildiği için her kare `round(k / 25 * fps)` ile klipteki kareye çevriliyor.
- **`visual_diar.py`:** Sadece görüntüyle diarization. Konuşan izleri (en az 5 konuşan kare) yüz benzerliğine göre AHC ile kümeliyor (average linkage, kosinüs uzaklığı). Her küme bir kişi; izlerinin konuştuğu anlarda o kişi konuşuyor. Birkaç kümeleme eşiği için DER veriyor. Eşik validation'da seçilmediği için sonuçlar bütün eşikler için birlikte raporlanmalı.

---

## 5. Önceki açıklamalarımda düzeltilmesi gerekenler

Kodu okurken, daha önce sana anlattığım iki şeyin yanlış ya da eksik olduğunu gördüm:

1. **"Ses sayısı hesaplanırken pencere kenarlarından %10 kesiliyor" yanlıştı.** `speaker_count` fonksiyonunun varsayılan değeri %10, ama pipeline onu `warm_up=(0.0, 0.0)` ile çağırıyor; yani kesme yapılmıyor. Hem 3.1.1'in hem 4.x'in kodunda böyle. Bizim `recluster.py` ve `sweep.py` de aynısını yapıyor. Sunumdaki (pptx ve web) ilgili cümleyi düzelttim.
2. **"Oracle VAD" sonuçları yaklaşık.** Yukarıda `oracle_vad.py` bölümünde anlattığım gibi bir sonradan düzeltme yöntemi. Sunumda ve literatürle kıyasta "yaklaşık" diye belirtilmeli.

Ek bilgiler:
- **Kullanılan sürüm:** README'ye göre pyannote.audio **4.0.7** (3.1 pipeline'ı da bu sürümle çalıştı). Benim kodda baktığım 3.1.1 ile bu konulardaki davranış aynı.
- **3.1'in varsayılan ayarları:** `method=centroid`, `threshold=0.7046`, `min_cluster_size=12`, kısıtsız son atama.

---

## 6. Repoda dikkat edilecekler

- **Aynı deneyin iki kopyası:** `out/reclust/` ve `out/recl_*` aynı tür deneyler; ikincisi 9 Aralık gecesi yeniden üretilenler.
- **Repo public:** Yayından önce sonuçların açık olmasını hocan istemeyebilir; gerekirse tekrar private yapabilirsin.
