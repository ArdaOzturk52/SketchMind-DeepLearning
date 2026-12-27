# SketchMind · Derin Öğrenme

Arda Buğra Öztürk · 20 sınıfta görüntü ve çizgi sırası ile sınıflandırma.
[15 sayfalık rapor](SketchMind.pdf) · [Deney tablosu](results/comparison.csv) · [Colab](SketchMind.ipynb) · [Kaynaklar](notes.md)

## Test sonuçları

100.000 çizim, 80/10/10 ayrımı, tohum 42, Tesla T4, PyTorch 2.14.1+cu130. Testte her sınıfta 500 örnek.

|Model|Doğruluk|Makro F1|Eğitim ve doğrulama|
|---|---:|---:|---:|
|CNN|%92,32|%92,37|60,18 sn|
|LSTM|%89,12|%89,11|82,83 sn|
|GRU|%89,91|%89,89|78,59 sn|
|CNN + BiGRU + dikkat|%92,90|%92,91|204,24 sn|

Hibrit ağ CNN’e göre 58 ek doğru karar verdi. Güneş ve saatte toplam 73 karar önde, diğer sınıfların toplamında 15 geride. Tek tohumla eğitilen bu modellerden dikkatin tek başına etkisi çıkarılamaz.

## Eğitim yapmadan inceleme

Bağımlılıkları kurduktan sonra `python analysis.py` komutu results klasöründeki tahminleri kontrol eder ve eşleştirilmiş analizi, eğrileri ve hata matrislerini yeniden üretir. Eşleştirme için test satır sırası korunmalıdır. Her matrix.csv dosyasında satırların sırası sütunlarla aynıdır. `python report.py` arşivlenmiş çalışmanın raporunu üretir. Rapor metnindeki sayılar bu deneye özgüdür. DejaVuSans.ttf ve DejaVuSans-Bold.ttf dosyaları için gerekirse FONT_DIR değişkenini ayarlayın.

![Öğrenme eğrileri](results/curves.png)

## Yeni deney ile arşivin ayrımı

Yeni sonuçlar full klasöründe oluşur. `python analysis.py full` bu sonuçları ayrı doğrular. results yayımlanan deneyin sabit kaydıdır. Model dosyaları Colab çalışmasında özel Drive dizininde kalır. Paylaşılmayan ağırlıkları yeniden üretmek için aşağıdaki eğitimi çalıştırın. Aynı tohum farklı cihaz ve sürümlerde bit düzeyinde tekrarı garanti etmez.

## Yerel tekrar

Python 3.12 ile boş sanal ortamda proje dizininden sırasıyla çalıştırın.

```bash
python -m pip install -r requirements.txt
python fetch.py
python prepare.py pilot
python run.py pilot
python prepare.py full
python audit.py
python run.py full
```

Son komut uzun sürer. GPU önerilir. Colab için SketchMind.ipynb bütün Python dosyalarını içerir. Önce CPU ile hazırlık hücrelerini çalıştırın. Ardından GPU oturumunda kurulum ve eğitim hücrelerini çalıştırın. Google Drive izni yalnız Colab üzerinden verilir. Ücretli kaynak veya kota satın alımı yapılmaz. Oturum kapatmadan Drive'da dosyaları ve notebook kopyasını doğrulayın.

fetch.py her resmî dosyayı yaklaşık ilk 6 MB'a kadar satır bütünlüğünü koruyarak okur. Bu sürümde en küçük ön ek bile 10.500 satırı geçer. Kaynak değişir ve kayıt yetersiz kalırsa hazırlama hata verir. raw klasörünü yeni boş çalışma dizininde tekrar üretin. config.py sınıf sırası ve sabitleri içerir. 0 eğitim, 1 doğrulama, 2 test. İlk hazırlamada 41 pilot kimliği aday test bölümüne denk geldi. Tam eğitim başlamadan bu aday manifest terk edildi. İlk 20 satır her sınıfta sadece pilota ayrıldı. audit.py yeni manifestte iki kümenin hem kimlik hem raster bakımından ayrılığını sınar. Eski adayla model eğitilmedi.

full/manifest.csv ve full/data.npz aynı satır düzenini izler. audit.txt özetini karşılaştırın. Her modelin last.pt dosyası eğitim durumunu, best.pt en iyi ağırlıkları saklar. Aynı komut aynı klasörde kesintiden devam eder. Yalnız kendi oluşturduğunuz checkpointleri kullanın. Kod, sürüm veya veri değişirse yeni çalışma klasörü açın. Donanım değişiminde sayısal farklar olabilir. history.json sütunları eğitim kaybı, eğitim doğruluğu, doğrulama kaybı, doğrulama doğruluğu ve saniyedir. metrics.json test metriklerini, predictions.csv sınıf indislerini içerir. comparison.csv modelleri karşılaştırır. attention.png içindeki dikey çizgiler kalem kaldırmayı işaretler.

## Atıf ve yayın

Google Creative Lab [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Seçilmiş, yeniden çizilmiş ve normalleştirilmiş veriler kullanıldı. Kod için açık kaynak lisansı seçimi yazara aittir. Veri lisansı koda uygulanmaz. Yayın öncesinde notebook çıktıları temizlenmeli ve yalnız kaynak dosyaları, rapor, seçilen grafikler ve küçük metrik özetleri eklenmelidir. Tam veri, modeller ve hesap bilgileri hariçtir.

Yazılım kaynakları · [PyTorch](https://pytorch.org/) · [NumPy](https://numpy.org/) · [Pillow](https://python-pillow.org/) · [scikit-learn](https://scikit-learn.org/) · [Matplotlib](https://matplotlib.org/) · [Requests](https://requests.readthedocs.io/)
