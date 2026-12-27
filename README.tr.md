# SuperSolver

[English](README.md)

Endüstri, bilgisayar ve elektrik mühendisliğindeki sayısal problemleri gerçek algoritmalarla çözen bir Claude Code eklentisi. Claude sorunuzu bir modele çevirir; motor problemin boyutunu ve yapısını
ölçer, algoritmaları seçer, çözer, sonucu denetler ve cevaptan ne kadar emin olduğunu söyler.

> "12 müşterim, 40'ar kutu alan 4 aracım ve teslimat saatlerim var. Rotaları planla."
>
> Üç araç yetiyor, toplam 250,6 km. Optimalliği kanıtlandı: bu veriyle daha iyi bir plan yok.

## Nasıl karar veriyor?

| Durum | Yaklaşım |
|---|---|
| Bir iki adımlık soru | Claude doğrudan yanıtlar |
| 1. Formülü ya da hızlı kesin algoritması var | Matematik, olasılık, ağ algoritmaları |
| 2. Zor ama modele sığıyor | Matematiksel model, kanıtlı optimum |
| 3. Orta boy, NP-zor | Sezgisel başlangıç + kesin çözücüyle kanıt ya da sınır |
| 4. Çok büyük ya da yapısı bilinmiyor | Metasezgiseller yarışır, süreyi kazanan alır |
| 5. Tahmin ve veri analizi | Yöntemler görmedikleri veri üzerinde yarışır |

Yalnızca boyuta bakmak yanıltır: 100.000 değişkenli bir doğrusal model kolaydır, 15 işlik bir atölye çizelgesi çözülemeyebilir. Bu yüzden motor:

- **Kademeli ilerler.** Önce ucuz yöntemler çalışır, buldukları çözüm pahalı yöntemlere başlangıç olur. Optimallik kanıtlanınca durur.
- **Sınır hesaplar.** Kanıt yoksa en kötü durumu söyler: "olası en iyiden en fazla %0,4 uzakta".
- **Yarıştırır.** CMA-ES, diferansiyel evrim, parçacık sürüsü, genetik algoritma ve tavlama benzetimi yarışır; zayıflar elenir.
- **Geriye dönük sınar.** Karmaşık bir tahmin yöntemi, basit (naive) tahmini geçemezse seçilmez.
- **Kendine güvenmez.** Her çözüm sizin verinizden yeniden hesaplanır.

## Kurulum

Python 3.10+ ve Claude Code gerekir.

```
claude plugin marketplace add arda4kar/supersolver
claude plugin install supersolver@supersolver
```

Sonra sorunuzu sorun ya da `/supersolver:solve` yazıp problemi anlatın. İlk kullanımda Claude, Python paketlerini ayrı bir ortama
(`~/.supersolver/venv`) kurmayı önerir. Kendiniz kurmak isterseniz bu klasörde `python scripts/ss.py setup` çalıştırın.

## Neleri çözer?

90 problem türü. Tam liste: `python scripts/ss.py catalog`, arama: `find KELİMELER` (İngilizce).

| Alan | Örnek sorular | Türler |
|---|---|---|
| Matematik ve olasılık | Bu denklem nasıl çözülür? Olasılık kaç? | `math` `probability` `bayes` |
| Genel modeller | Hangi üründen kaç tane? Kurallı ve mantıksal problemler, simülasyona dayalı amaçlar | `lp` `constraint` `blackbox` |
| Ağ ve rotalama | Kim hangi işe? Hangi depodan kime? Araçlar nasıl dolaşmalı? | `assignment` `transportation` `shortest_path` `max_flow` `spanning_tree` `critical_path` `multicommodity_flow` `tsp` `vrp` |
| Seçim, kesme, paketleme, yerleşim | Hangi projeler? Kaç boy profil kesilmeli? Depo nereye? | `knapsack` `bin_packing` `cutting_stock` `packing_2d` `set_cover` `facility_location` `graph_coloring` `qap` |
| Çizelgeleme ve insan | Atölye, proje, montaj hattı, vardiya | `job_shop` `flow_shop` `parallel_machines` `single_machine` `project_schedule` `line_balancing` `roster` |
| Üretim ve stok | Ne zaman ne kadar üretmeli? MRP, emniyet stoku | `lot_sizing` `mrp` `inventory` `inventory_policy` `safety_stock` `newsvendor` |
| Kuyruk ve simülasyon | Kaç kasa açmalı? Hat nerede tıkanır? | `queue` `queue_network` `simulation` |
| Kalite ve deney | Süreç kontrol altında mı? Cpk kaç? Hangi ayar etkili? | `control_chart` `process_capability` `acceptance_sampling` `gauge_rr` `design_experiment` `analyze_experiment` |
| Güvenilirlik ve bakım | Parça ne zaman değişmeli? Kaç yedek gerekir? | `life_data` `system_reliability` `redundancy` `maintenance` |
| Mühendislik ekonomisi, iş etüdü, ergonomi | Yatırım kârlı mı? Standart süre nedir? Bu yük elle kaldırılır mı? | `cash_flow` `depreciation` `risk_analysis` `work_study` `lifting` |
| BT, bulut, bilgisayar mühendisliği | Hangi sunucudan kaç tane? Ne kadar rezerve etmeli? Görevler yetişir mi? | `placement` `cloud_commitment` `cache` `task_graph` `real_time` `scalability` `logic_minimize` `graph_partition` |
| Elektrik-elektronik, enerji, kontrol | Devre gerilimi, yük akışı, batarya boyutu, PID ayarı, filtre | `circuit` `component_values` `filter_design` `spectrum` `ac_power` `power_flow` `unit_commitment` `battery` `pid_tuning` `control_analysis` |
| Tahminleme | Gelecek ay talep ne olur? | `forecast` |
| Belirsizlik altında karar | Şimdi ne yapmalı, sonra nasıl uyarlamalı? | `decision_table` `decision_tree` `stochastic_program` `robust_lp` `mdp` `reinforcement_learning` `bandit` |
| Çok amaçlı karar | Hangi tedarikçi? Maliyet mi, süre mi? | `pareto` `goal_programming` `ahp` `topsis` |
| Veri analizi | Sınıflama, gruplama, sıra dışı değer, A/B testi, neden-sonuç | `predict` `cluster` `anomaly` `hypothesis_test` `ab_test` `causal_effect` |

Pekiştirmeli öğrenme bir tahmin yöntemi değildir: ne *olacağını* değil, ne *yapılacağını* öğrenir. Bu yüzden talep tahmininde değil, ardışık
kararlarda kullanılır.

## Bilinen problemlerde sonuçlar

Problem başına 20 saniye, 16 iş parçacıklı bir bilgisayar. Tekrarlamak için: `python benchmarks/run.py`.

| Problem | Bilinen en iyi | Bulunan | Durum |
|---|---|---|---|
| berlin52, 52 şehirli TSP | 7542 | 7542 | optimal, kanıtlı |
| a-n32-k5, 31 müşterili araç rotalama | 784 | 784 | optimal, kanıtlı |
| ft10, 10x10 atölye | 930 | 930 | optimal, kanıtlı |
| ta001, 20x5 akış tipi | 1278 | 1278 | optimal, kanıtlı |
| ta031, 50x5 akış tipi | 2724 | 2724 | en fazla %0,44 uzakta |
| nug12, 12 bölümlü yerleşim | 578 | 578 | en fazla %14,7 uzakta (zayıf sınır) |
| Kesme problemi, 219 parça | 73 | 73 | optimal, kanıtlı |
| c1p1, 16 dikdörtgen yerleştirme | 20 | 20 | optimal, kanıtlı |
| uc10, 10 santral, 24 saat | 563.938 | 563.938 | optimal, kanıtlı |
| heft, 3 işlemcide 10 görev | 80 (HEFT kuralı) | 73 | optimal, kanıtlı |
| 1000 rastgele şehirli TSP | - | 23087 | en fazla %0,96 uzakta |

(s, S) stok politikası, Zheng ve Federgruen (1991) Tablo I'deki 24 satırın hepsini aynen verir. Klasik havayolu yolcu serisinin son 24 ayında ortalama
hata %6,4; mevsimsel basit tahminde %15,5.

## Sınırlar

- "Optimal", verdiğiniz model ve veri için optimal demektir. Yanlış model, kesin ama yanlış cevap verir.
- Büyük NP-zor problemlerde iyi çözüm bulunur, kanıt bulunmaz. `blackbox` türünde sınır da yoktur.
- Süre sınırına takılan çözümler bilgisayardan bilgisayara biraz değişebilir.
- `blackbox` ve `reinforcement_learning`, adını verdiğiniz Python dosyalarını çalıştırabilir. Yalnızca güvendiğiniz dosyaları kullanın.
- TimesFM varsayılan olarak kapalıdır. **3.0 ağırlıkları yalnızca ticari olmayan kullanıma açıktır**; 2.5 ağırlıkları Apache-2.0 lisanslıdır.
- Devrelerde ideal op-amp ve basit diyot kullanılır, transistör modeli yoktur. Yük akışı dengeli ve kararlı durum içindir.
- Sonlu elemanlar, akışkanlar dinamiği, çip yerleşimi ve elektromanyetik alan hesabı kapsam dışıdır.
- Güvenliği etkileyen sonuçlar (elle kaldırma, elektrik tesisatı, gerçek tesis kontrolü) hesaptır, onay değildir.

Lisans: MIT.

Yapımcı: [Arda Akar](https://github.com/arda4kar). [MIT lisansı](LICENSE).
