# SketchMind | Deep Learning

El çizimlerini tanımak için geliştirilmiş PyTorch tabanlı derin öğrenme projesi.

## Veri Seti

- Google Quick, Draw!
- 20 sınıf, 100.000 çizim
- %80 eğitim, %10 doğrulama, %10 test

## Test Sonuçları

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| CNN + BiGRU + Attention | **92.90%** | **92.91%** |
| CNN | 92.32% | 92.37% |
| GRU | 89.91% | 89.89% |
| LSTM | 89.12% | 89.11% |

![Eğitim ve doğrulama eğrileri](SketchMind/results/curves.png)

## Proje Dosyaları

- [Akademik Rapor (PDF)](SketchMind/SketchMind.pdf)
- [Teknik Dokümantasyon ve Kurulum](SketchMind/README.md)
- [Google Colab Notebook](SketchMind/SketchMind.ipynb)
- [Deney Sonuçları](SketchMind/results/)

## Geliştirici

**Arda Buğra Öztürk**  
Manisa Celal Bayar Üniversitesi | Veri Bilimi ve Analitiği  
Derin Öğrenme Final Projesi
