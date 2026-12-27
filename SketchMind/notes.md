# SketchMind | Çizim tanımada görüntü ve kalem hareketi temsillerinin hibrit derin öğrenme ile birleştirilmesi

Arda Buğra Öztürk · Manisa Celal Bayar Üniversitesi · Veri Bilimi ve Analitiği · Derin Öğrenme · Orkun Teke


## Araştırma sorusu
Bir saatin dış çemberi ile güneşin gövdesi benzer görünebilir. İbreleri ya da ışınları oluşturan kısa çizgilerin konumları ve sırası ek ayrım sağlayabilir. Öte yandan aynı nesne pek çok sırayla çizilebilir. Sıraya duyarlılık bu durumda genellemeyi zorlaştırabilir. Birincil ölçüt makro F1, ikincil ölçüt doğruluktur. Birleşik ağın üstünlüğü ön kabul değildir.

## İlgili çalışmalar ve kaynakça

Yıllar bağlantı verilen ön baskıların ilk yayın yılını gösterir. Son sütun bu deney açısından yorumu içerir.

|Kaynak|Problem ve yöntem|Bulgu ve aktarım sınırı|
|---|---|---|
|Qian Yu, Yongxin Yang, Yi-Zhe Song, Tao Xiang, Timothy M. Hospedales (2015). [Sketch-a-Net that Beats Humans](https://arxiv.org/pdf/1501.07873), Tablo 2|Eskiz sınıflandırmasında çizim aşamalarını kanallara ayıran çok ölçekli CNN.|Ablasyonda çok kanal ek katkı sağlamış, birleşik tasarım en iyi sonucu vermiştir. Bizim CNN son görüntüyle sınırlandırıldığı için sıralama bilgisi ayrı bir dalda sınanır.|
|David Ha ve Douglas Eck (2017). [A Neural Representation of Sketch Drawings](https://arxiv.org/pdf/1704.03477), §4|Sketch-RNN göreli hareket ve kalem durumundan koşullu ve koşulsuz çizim üretir.|Öğrenilen gizil uzayda örnekler arasında geçiş yapılabilir. Uzun dizilerde eğitim güçleşir. Burada delta ve sınır bilgisi sınıf kestirimi için kullanılır.|
|Peng Xu, Yongye Huang, Tongtong Yuan, Kaiyue Pang, Yi-Zhe Song, Tao Xiang, Timothy M. Hospedales, Zhanyu Ma ve Jun Guo (2018). [SketchMate: Deep Hashing for Million-Scale Human Sketch Retrieval](https://arxiv.org/pdf/1804.01401)|3,8 milyon eskizde CNN ve RNN ile ikili arama kodu öğrenimi.|Statik görüntü tabanlı karma yöntemlerini aramada geçmiştir. Füzyonun öncülüdür. Arama sıralaması ile 20 sınıflı karar ayrı görevlerdir.|
|Leo Sampaio Ferraz Ribeiro, Tu Bui, John Collomosse ve Moacir Ponti (2020). [Sketchformer: Transformer-based Representation for Sketched Structure](https://arxiv.org/pdf/2002.10381)|Vektör eskizleri sözlükle kodlayan Transformer ile sınıflandırma, yeniden oluşturma ve arama.|Sözlük tabanlı sürüm arama deneylerinde güçlüdür. Biz sürekli koordinat kullanıyoruz. Tek zamansal ağırlık dizisi Transformer öz dikkatinden farklıdır.|
|Peng Xu, Chaitanya K. Joshi ve Xavier Bresson (2019, v3 2021). [Multi-Graph Transformer for Free-Hand Sketch Recognition](https://arxiv.org/pdf/1912.11258)|Birden çok grafla yerel, küresel geometri ve zamansal komşuluk modellenir.|414 bin QuickDraw örneğinde RNN tabanlarını geçmiş ve CNN'e yaklaşmıştır. Burada mekânsal komşuluklar raster evrişimleriyle işlenir. Örneklem ve sınıflar değiştiğinden puanlar taşınamaz.|

## Veri ve örnekleme
Google [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) 345 kategori içerir. Simplified biçiminin nokta dizisini kullanıyoruz. Nokta indeksi süre ölçmez. Sınıflar dairesel, köşeli, elektronik ve doğal nesneler arasında hem yakın hem uzak siluetler sağlıyor. Her dosyanın pilota ayrılmış ilk 20 satırından sonraki ilk 5.000 geçerli kayıt alınır. Bu yöntem ağ maliyetini azaltır ancak kaynak sırası yanlılığı yaratabilir. Oyunun recognized alanıyla eleme yapılmaz. Etiket istenen nesnedir, kusursuz çizim garantisi vermez.

Sayısal olmayan kimlik, yanlış sınıf, boş çizgi, eşleşmeyen eksenler, aralık dışı koordinat ve ikiden az farklı nokta elenir. Kimlik ile raster özeti tüm sınıflarda benzersiz tutulur. İlk karşılaşılan kopya kalır. Yakın kopyalar ve aynı kişinin farklı çizimleri kalabilir. Çizici kimliği üzerinden bağımsızlık iddiası yoktur. 75/25 örnek oran olarak ele alındı. Sınıf başına 4.000 eğitim örneği korunurken doğrulama ve testte ayrı ayrı 500 örnek bulunması her sınıfın duyarlılığını aynı payda üzerinden ölçmeyi sağlar. Tek tohum deneyler arası değişkenliği ölçmeye yetmez.

![Eğitim örnekleri](samples.png)
![Uzunluk ve dağılım](distribution.png)

## Temsiller ve ağlar

128 kare tuvalde kenar payı ile ayrı çizgiler oluşturulur. Lanczos küçültme ince çizgilerin kenarlarını yumuşatır. 32 kare giriş 64 kareye göre dörtte bir piksel kullanır. Piksel değerleri 255'e bölünür. Sıra dalında x, y aynı ölçeğe getirilir. İlk fark sıfır, sonraki fark önceki noktaya göredir. Çizgiler arası sıçrama önceki bitiş bayrağıyla ayırt edilebilir. Son özellik çizgi sonunda 1 olur. Eğitim uzunluklarının üst yüzde birlik kuyruğu maliyeti sınırlamak için kırpılır. Kısa diziler sıfırla tamamlanır ve gerçek uzunlukta paketlenir. Kırpılan örneklerde görüntü son çizgileri koruduğu için bilgi eşitsizliği oluşabilir.

```text
B×1×32×32 → [3×3 Conv + BN + ReLU + 2×2 MaxPool] ×3 → B×128×4×4
           → ortalama havuz 2×2 → B×512 → Linear + ReLU → B×128 ─┐
B×T×5 → BiGRU(64/yön) → B×T×128 → maskeli dikkat → B×128 ────────┘
                       birleştirme → B×256 → dropout → 20 logit
```

CNN (161.364 parametre) 32, 64, 128 kanallı bloklardan sonra görsel vektörü tek başına kullanır. LSTM (71.700) ve GRU (54.420) tek yönlü, tek katmanlı 128 birimli ağların son geçerli gizli durumunu kullanır. Hibrit (199.508) için her durumun skoru 128→64 doğrusal dönüşüm, tanh ve 64→1 izdüşümden gelir. Dolgulara eksi sonsuz atanır. Zaman boyunca softmax ile normalize edilen skorlar gizli durumların ağırlıklı toplamını verir. İki yönlü durumlar komşu noktaları da temsil ettiği için ağırlık grafiği nedensel önem göstermez. Kapasite ve yön sayısı da değiştiğinden fark sadece dikkate atfedilemez.

## Öğrenme ve değerlendirme
Çapraz entropi tek doğru sınıf için logitlerden hesaplanır. Adam'ın uyarlamalı adımları için başlangıç hızı 0,001 seçildi. 256 örneklik yığın GPU kullanımını destekler. Norm 5 ile gradyan taşması riski, başlıkta %25 dropout ile aşırı uyum riski sınırlandırılır. Arama yapılmaz. En çok 25 dönem ve doğrulama kaybında dört dönem iyileşmeme kuralı tüm ağlarda aynıdır. Her dönemde aynı örnek sırası kullanılır. En düşük doğrulama kaybına dönülür. Süre eğitim ve doğrulamayı kapsar.

Eğitim kaybı düşerken doğrulama kaybı kalıcı yükselirse aşırı uyum, iki başarı da düşük kalırsa yetersiz öğrenme olasılığı incelendi. Her sınıf için kesinlik, duyarlılık, harmonik ortalamaları F1 ve sınıfların eşit ağırlıklı ortalaması raporlandı. Hata matrisi satırları gerçek sınıftır. Görseller her sınıftan ilk hatayı, hata yoksa ilk doğru örneği gösterir. Bu seçim hata sıklığını temsil etmez.

## Pilot
CPU üzerinde 320 eğitim ve 40 doğrulama kaydıyla tek dönemlik işlev kontrolü yapıldı. 40 pilot test kaydı değerlendirilmedi. Dört modelin doğrulama doğruluğu %5 oldu. Pilot veri akışını doğrular. Nihai model sıralaması için kullanılamaz.

## Kesin veri denetimi
Pilotun ayrılması sonrasında 100.000 benzersiz kimlik ve raster doğrulandı. Her sınıfta 4.000/500/500 örnek vardır. Pilotla ortak kimlik ve raster sayıları sıfırdır. Eğitim noktası sayısı 2–1.309 arasında değişir. Medyan 33, yüzde 90 ve 95 eşikleri 58 ve 71, yüzde 99 eşiği 111'dir. Bu sınırda tüm veri içinde 999 kayıt kırpıldı. Son manifestin SHA-256 değeri audit.txt içindedir.
