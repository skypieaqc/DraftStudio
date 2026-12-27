# LoL Draft AI Masaüstü (DraftStudio)

League of Legends draft ekranı için geliştirilen 12 yapay zeka / karar motorunu
tek başına çalışan bir Windows masaüstü uygulamasıyla sunar (`egui`/`eframe`
arayüz). Tüm çıkarım **Rust içinde** yapılır; model ağırlıkları, şampiyon
profilleri ve portre simgeleri ikili dosyanın içine gömülüdür. Çalışma
zamanında Python, Node veya tarayıcı gerekmez.

## İndirme ve çalıştırma

### Hazır sürüm (derlemeye gerek yok)

1. Deponun **Releases** sayfasından `draftstudio-windows-x64.zip` dosyasını indirin.
2. Arşivi bir klasöre çıkarın.
3. `draftstudio.exe` dosyasına çift tıklayın. Başka hiçbir dosyaya ihtiyaç yoktur.

> **Not:** Yapılan her push'ta derleme otomatik yapılır ve **Actions**
> sekmesindeki `draftstudio-windows-x64` artifact'ı olarak yüklenir. `v*` ile
> başlayan bir etiket (ör. `v0.2.0`) push edildiğinde aynı paket otomatik
> olarak bir GitHub Release'e eklenir.

### Kaynaktan derleme

Gereksinimler (yalnızca derleme için):

- Windows 10/11 (x64)
- [Rust araç zinciri](https://rustup.rs) (`stable`)
- MSVC derleyicisi — *Visual Studio Build Tools* içinden "C++ ile masaüstü geliştirme"

```powershell
cargo build --release
.\target\release\draftstudio.exe
```

Geliştirme (hata ayıklama):

```powershell
cargo run                     # arayüz
cargo run -- --lcu-probe 5    # başsız LCU testi (istemci keşfi + akış)
```

## Özellikler

### 1) Pro Arena Draft (custom 5v5 draft simülasyonu)
- Mavi / Kırmızı takım panosu: League istemcisi tarzı **görsel şampiyon
  seçici** — her rol yuvası bir şampiyon portresi (ya da "+" yer tutucu)
  gösterir; tıklanınca 173 şampiyonun 128×128 portrelerinden oluşan ızgara
  açılır (rol filtreleri Tümü/Üst/Orman/Orta/Alt/Destek, arama kutusu, üzerine
  gelince altın çerçeve + ad/unvan ipucu). Draftta başka yuvada seçili ya da
  banlı şampiyonlar soluk gösterilir ve seçilemez; "Seçimi kaldır" ile yuva
  boşaltılır. 5 isteğe bağlı ban da aynı seçiciyle portreli karo olarak seçilir.
- Portre simgeleri Riot Data Dragon'dan indirilip `data/icons.bin` içine
  paketlenir ve ikili dosyaya gömülür (`tools/fetch_icons.py` ile yenilenir);
  PNG'ler arka plan iş parçacığında çözülür, çalışma zamanında ağ gerekmez.
- **Draft'ı Değerlendir**: kazanma olasılığı / draft kalite skoru, alt skorlar
  (eşleşme, sinerji, hasar, meta), hasar dağılımı fişleri, uzman sistem kural
  tablosu / TOPSIS kriter tablosu, model notları ve Türkçe yorum.
- **Takımı Tamamla**: seçilen tarafın boş rollerini doldurur, panoya işler;
  alternatifler ve denge önerisini gösterir.
- **Pick Öner / Ban Öner**: ilk 5 adayı gerekçeleriyle listeler ("Uygula"
  butonuyla panoya eklenir; ban önerisinde şampiyona tıklayınca banlara eklenir).
- **Tüm Modelleri Karşılaştır**: aynı draft için 12 motorun skorları tek tabloda.

### 2) Canlı Maç (Riot/League istemcisi entegrasyonu)
- League istemcisi (`LeagueClientUx.exe`) çalışırken otomatik keşfedilir:
  süreç komut satırından `--app-port` + `--remoting-auth-token` (veya
  `--install-directory` içindeki `lockfile`) okunur, LCU HTTPS API'sine
  bağlanılır (yerel self-signed sertifika kabul edilir).
- Oyun akışı (`/lol-gameflow/v1/gameflow-phase`) ~320 ms'de bir yoklanır.
- **Şampiyon seçimi** (`/lol-champ-select/v1/session`) canlı izlenir:
  - Senin takımının ve **rakibin seçtiği şampiyonlar** anlık gösterilir.
    Rakibin kilitlediği şampiyonlar kırmızı vurgulanır; o an üzerine gelip
    seçmekte olduğu şampiyon "(seçiyor)" etiketiyle önceden yansıtılır.
  - Roller `assignedPosition` alanından çıkarılır; banlar da gösterilir.
  - Kalan süre, aşama ve "sıra sende" bilgisi görünür.
  - **Canlı öneriler**: etkin AI motoru, rakip kompozisyona göre senin boş
    rollerin için en iyi 5 adayı (kazanma olasılığı, Δ ve gerekçe ile) anlık
    hesaplar; rakip pick'i değiştikçe otomatik yenilenir. Senin rolün ilk
    sırada gösterilir. Hesaplama ayrı iş parçacığında yapılır, arayüz donmaz.
- **Otomatik kuyruk kabulü**: Canlı Maç sekmesindeki anahtarla açılır. İstemci
  açıkken oyun akışı `ReadyCheck` olduğunda
  `POST /lol-matchmaking/v1/ready-check/accept` çağrısı otomatik yapılır
  (her hazır onayı için bir kez); kabul sayısı ve olay günlüğü arayüzde görünür.

### 3) Motorlar (öneri AI'sı seçimi)
- Üst bardaki **Motor** açılır listesi veya **Motorlar** sekmesindeki kartlardaki
  "Bu motoru kullan" düğmesiyle 12 motordan biri seçilir. Seçim hem Pro Arena
  Draft hem Canlı Maç önerileri için ortaktır.
- Motor listesi: `fm`, `mlp` (önerilen), `gbdt`, `knn`, `stack`, `ds_greedy`,
  `ds_minimax`, `ds_mcts`, `ds_expert`, `ds_topsis`, `draft_ai`, `draft_v2`.

| Motor | Tür | Kısa açıklama |
|---|---|---|
| `mlp` | AI modeli | Derin gömme ağı — şampiyon-rol gömümü + 38 kompozisyon özelliği |
| `stack` | AI modeli | FM/MLP/GBDT/kNN logit'lerinin lojistik meta-öğrenicisi |
| `fm` | AI modeli | İşaretli alan-tabanlı Factorization Machine |
| `gbdt` | AI modeli | Gradyan artırmalı ağaçlar (HistGBDT) |
| `knn` | AI modeli | Rol-şampiyon benzerliğiyle k-en yakın tarihsel draftlar |
| `ds_greedy` | Karar sistemi | Açgözlü marjinal değer (koordinat tırmanışı) |
| `ds_minimax` | Karar sistemi | Rakip tepkili minimaks (en kötü durum analizi) |
| `ds_mcts` | Karar sistemi | UCB1 bütçeli Monte Carlo ağaç araması |
| `ds_expert` | Karar sistemi | Kural tabanlı uzman sistem + veto |
| `ds_topsis` | Karar sistemi | 6 kriterli TOPSIS + Pareto |
| `draft_ai` | Önceki model | Hiyerarşik lojistik regresyon |
| `draft_v2` | Önceki model | DraftLab v2 çok kriterli kalite skoru + beam drafter |

## Riot istemcisi ayrıntıları

| Amaç | LCU uç noktası |
|---|---|
| Oyun akışı | `GET /lol-gameflow/v1/gameflow-phase` |
| Şampiyon seçimi oturumu | `GET /lol-champ-select/v1/session` |
| Hazır onayı kabulü | `POST /lol-matchmaking/v1/ready-check/accept` |

- Kimlik doğrulama: `Authorization: Basic base64("riot:<token>")`.
- İstemci kapandığında bağlantı kopar ve arka plan iş parçacığı ~1,2 sn'de bir
  yeniden arar; istemci tekrar açıldığında kendiliğinden bağlanır.
- Test için ortam değişkenleri: `LCU_APP_PORT` ve `LCU_TOKEN` verilirse süreç
  araması atlanır (sahte sunucuya bağlanmak için kullanılır).

## Doğrulama ve test araçları (`tools/`)

| Dosya | Açıklama |
|---|---|
| `mock_lcu.py` | Sahte LCU HTTPS sunucusu (ChampSelect → ReadyCheck → InProgress) |
| `fetch_icons.py` | Şampiyon portrelerini Data Dragon'dan indirip `data/icons.bin` olarak paketler (`python tools/fetch_icons.py [--version 16.24.1]`) |
| `reference.json` | 72 sabit isteğin Python referans yanıtları (selftest girdisi) |
| `compare.py` | Rust selftest çıktısını referansla tolerans 1e-3 ile karşılaştırır |

Eşdeğerlik testi (konsol çıktısı için hata ayıklama derlemesi kullanılır;
release ikili dosyası GUI alt sistemiyle bağlandığından çıktıyı dosyaya yazar):

```powershell
cargo run -- --selftest tools\reference.json tools\rust_output.json
python tools\compare.py
```

Sonuç: deterministik motorlar (`fm`, `mlp`, `gbdt`, `ds_greedy`,
`ds_minimax`, `ds_expert`, `ds_topsis`, `draft_ai`, `draft_v2`) 1e-3 tolerans
içinde birebir aynıdır. Beklenen farklar yalnızca:
- `knn` (ve içinde kNN bulunan `stack`): ilk k komşu seçiminde eşit benzerlikli
  satırlar arasında bağ kırma farkı (numpy `argpartition` vs Rust `select_nth`);
- `ds_mcts`: kendi deterministik RNG'sini kullanır (numpy `default_rng` ile
  aynı rollout dizisi üretilmez);
- `draft_v2/complete` yanıtında ek alanlar (`picks_array`, `win_prob`,
  alternatiflerde `champion_id`) ve eşit skorlu alternatiflerin sırası.

Sahte istemciyle uçtan uca LCU testi:

```powershell
# 1. terminal: MOCK_HOLD=champselect ile sahte istemci
$env:MOCK_HOLD="champselect"; python tools\mock_lcu.py 18443 testtoken
# 2. terminal:
$env:LCU_APP_PORT="18443"; $env:LCU_TOKEN="testtoken"; $env:LCU_AUTO_ACCEPT="1"
cargo run -- --lcu-probe 7
```

(Release ikili dosyasında da aynı komut çalışır; çıktı görünmez, yalnızca
süreç sonlanır. Arayüzü sahte istemciyle görmek için `DRAFTSTUDIO_TAB=live`
ortam değişkeniyle `.\target\release\draftstudio.exe` başlatmak yeterlidir.)

Geliştirme ortam değişkenleri (yalnız test): `DRAFTSTUDIO_TAB=live|models`,
`DRAFTSTUDIO_MODEL=<motor id>`, `DRAFTSTUDIO_DEMO=eval|complete|picks|bans|compare`,
`DRAFTSTUDIO_PICKER=top|jungle|middle|bottom|utility|ban|all` (şampiyon seçici
penceresini otomatik açar).

## Dosya yapısı

```
draftstudio/
├─ Cargo.toml
├─ Cargo.lock
├─ .github/workflows/build.yml   # Windows release derlemesi + artifact/Release
├─ data/                         # derleme sırasında binary'ye gömülen varlıklar
│  ├─ meta.json                  # şampiyonlar, kalibrasyon, model konfigürasyonları
│  ├─ models.json                # 12 motor tanımı (ad, tasarım, metrikler)
│  ├─ icons.bin                  # 173 şampiyon portresi (128x128 PNG, paketli)
│  └─ *.bin / gbdt.json          # profiller, eşleşme matrisleri, ağırlıklar, ağaçlar
├─ src/
│  ├─ main.rs                    # giriş + selftest/lcu-probe modları + eframe başlatma
│  ├─ app.rs                     # egui arayüzü: 3 sekme, görsel şampiyon seçici, sonuç çizimi
│  ├─ icons.rs                   # gömülü portre simgeleri: arka planda PNG çözme + doku önbelleği
│  ├─ lcu.rs                     # League istemcisi keşfi, HTTPS istemcisi, canlı oturum, otomatik kabul
│  ├─ assets.rs                  # gömülü varlıklar + 38 sayısal özellik
│  ├─ models.rs                  # FM, MLP, GBDT, kNN, Stack çıkarımı
│  ├─ lab.rs                     # DraftLab v2 kalite değerlendiricisi
│  ├─ commentary.rs              # Türkçe çok kriterli yorum
│  ├─ lab_drafter.rs             # DraftLab v2 beam-search drafter
│  ├─ drafter.rs                 # DraftBase + WinProbEngine
│  ├─ decisions.rs               # Greedy, Minimax, MCTS, Uzman Sistem, TOPSIS
│  ├─ draftai.rs                 # Eski DraftAI modeli + adaptörü
│  └─ registry.rs                # 12 motorlu kayıt defteri + yorum/not zenginleştirme
└─ tools/                        # sahte LCU sunucusu, ikon üretici, selftest karşılaştırıcı
```

## Notlar

- Model ağırlıkları ve veri varlıkları Python tarafında eğitilip `data/`
  altına aktarılmıştır; uygulamanın çalışması için Python gerekmez.
- Canlı maçta senin takımın motor girdisinde `blue`, rakip `red` olarak verilir;
  gösterilen kazanma olasılıkları senin takımının perspektifindedir.
- ARAM gibi rol ataması olmayan modlarda öneri üretilemez; arayüz bunu belirtir.
- Otomatik kuyruk kabulü yalnızca istemci `ReadyCheck` aşamasındayken ve seçenek
  açıkken çalışır; sorumlu kullanım kullanıcıya aittir.
