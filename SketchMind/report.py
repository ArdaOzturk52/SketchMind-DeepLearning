"""Build the Turkish report from verified artefacts. Run after analysis.py."""

from pathlib import Path
import re, json, os
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from PIL import Image
from config import CLASSES

for name, tail in [("D", ""), ("B", "-Bold")]:
    pdfmetrics.registerFont(
        TTFont(
            name,
            os.getenv("FONT_DIR", "/usr/share/fonts/truetype/dejavu")
            + "/DejaVuSans"
            + tail
            + ".ttf",
        )
    )
c = Canvas("SketchMind.pdf", pagesize=(595, 842))
c.setTitle("SketchMind | Çizim tanımada hibrit derin öğrenme")
c.setAuthor("Arda Buğra Öztürk")
ink = "#142D46"
teal = "#006E69"
muted = "#476077"
notes = Path("notes.md").read_text()


def section(key):
    return notes.split("## " + key)[1].split("## ")[0].strip()


def label(x, y, t, size=10, font="D", color=ink):
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    c.drawString(x, y, t)


def box(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, stroke=0, fill=1)


page = 0
y = 800


def start(title, category):
    global page, y
    if page:
        print(page, round(y))
        assert y > 38, (page, y)
        c.showPage()
    page += 1
    c.bookmarkPage(str(page))
    c.addOutlineEntry(title, str(page))
    box(43, 795, 24, 5, teal)
    label(
        77,
        794,
        "SKETCHMIND    /    " + category.replace("i", "İ").upper(),
        9,
        "B",
        teal,
    )
    label(43, 751, title, 19, "B")
    box(43, 43, 509, 1, "#DCE5E7")
    label(43, 24, "Arda Buğra Öztürk    ·    MCBÜ    /    Derin Öğrenme", 8, "D", muted)
    label(514, 24, f"{page:02} / 15", 8, "B", teal)
    y = 729


def para(t, size=10.5, color=ink, bold=False, gap=10):
    global y
    t = re.sub(
        r"\[([^]]+)\]\(([^)]+)\)", r'<link href="\2" color="#006E69">\1</link>', t
    )
    p = Paragraph(
        t,
        ParagraphStyle(
            "body",
            fontName="B" if bold else "D",
            fontSize=size,
            leading=size * 1.43,
            textColor=HexColor(color),
        ),
    )
    h = p.wrap(509, 780)[1]
    y -= h
    p.drawOn(c, 43, y)
    y -= gap


def head(t):
    para(t, 12, teal, True, 6)


def fig(file, w, cap):
    global y
    a, b = Image.open(file).size
    h = w * b / a
    y -= h
    c.drawImage(file, (595 - w) / 2, y, w, h, mask="auto")
    y -= 7
    para(cap, 8.8, muted)


def table(rows, widths, height=24, size=9):
    global y
    for i, row in enumerate(rows):
        y -= height
        box(43, y, 509, height, ink if i == 0 else ["#E8F3F2", "#F4F7FA"][i % 2])
        x = 43
        for j, (t, w) in enumerate(zip(row, widths)):
            font = "B" if not i or not j else "D"
            assert pdfmetrics.stringWidth(str(t), font, size) < w - 5, (t, w)
            label(
                x + 4,
                y + (height - size) / 2 + 1,
                str(t),
                size,
                font,
                "#ffffff" if not i else ink,
            )
            x += w
    y -= 13


start("SketchMind", "Araştırma raporu  •  2026–2027")
para(
    "Çizim tanımada görüntü ve kalem hareketi temsillerinin hibrit derin öğrenme ile birleştirilmesi",
    16,
    ink,
    True,
    16,
)
para(
    "Arda Buğra Öztürk   /   Manisa Celal Bayar Üniversitesi<br/>Veri Bilimi ve Analitiği   ·   Derin Öğrenme final projesi   ·   Orkun Teke",
    10,
    muted,
    False,
    18,
)
head("Öz")
para(
    "Bir nesnenin son görüntüsü ile çizgilerinin oluşturulma sırası aynı çizimden türetilen iki bilgi kaynağıdır. Bu çalışmada Quick, Draw! koleksiyonundan dengeli seçilen 100.000 çizim üzerinde CNN, LSTM, GRU ve maskeli zamansal dikkat kullanan CNN–BiGRU karşılaştırıldı. Her ağ aynı 80.000 örnekle eğitildi. Doğrulama ve test için ayrı ayrı 10.000 çizim ayrıldı."
)
para(
    "Hibrit ağ %92,91 makro F1 ve %92,90 doğruluk elde etti. CNN’in doğruluğu %92,32 oldu. Güneş ve saat sınıflarındaki net 73 ek doğru karar, kalan sınıflardaki toplam 15 kararlık kaybı karşıladı. Bu farklılık, temsil seçiminin sınıfın geometrisiyle birlikte incelenmesi gerektiğini gösteriyor."
)
table(
    [
        ["Ölçüt", "CNN", "Hibrit", "Fark"],
        ["Doğru karar", "9.232", "9.290", "+58"],
        ["Parametre", "161.364", "199.508", "+38.144"],
        ["Eğitim ve doğrulama", "60,18 sn", "204,24 sn", "+144,06 sn"],
    ],
    [180, 105, 105, 119],
)
head("Araştırma sorusu")
para(section("Araştırma sorusu"))
para(
    "Anahtar sözcükler   /   eskiz tanıma, PyTorch, çift yönlü GRU, dikkat, çoklu temsil",
    9,
    teal,
    True,
)
start("Önceki çalışmaların karşılaştırılması", "01   Literatür")
para(
    "Beş çalışmanın problemleri farklıdır. Aşağıdaki karşılaştırma tasarım kararlarına odaklanır. Bağlantılar tam metinlere gider. Yıllar ilk ön baskıya aittir.",
    10,
)
for i, line in enumerate([s for s in notes.splitlines() if s.startswith("|")][2:]):
    ref, method, result = line.split("|")[1:4]
    para(f"[{i+1}]  " + ref, 9.4, teal, True, 3)
    para(method + " " + result, 10, ink, False, 11)
table(
    [
        ["Çalışma", "Temsil", "Hedef"],
        ["Sketch-a-Net", "Çok kanallı görüntü", "Tanıma"],
        ["Sketch-RNN", "Sıralı hareket", "Üretim"],
        ["SketchMate", "CNN + RNN", "Arama"],
        ["Sketchformer", "Transformer", "Tanıma ve arama"],
        ["MGT", "Çoklu graf", "Tanıma"],
    ],
    [140, 192, 177],
    19,
    8.7,
)
head("Bu çalışmanın katkısı")
para(
    "SketchMate iki dalın birleştirilmesi için önemli bir öncüldür. Buradaki katkı, aynı çizimin iki temsilini maskeli bir sıra özetiyle eşleştirip sınıflandırma başarısını aynı test örneklerinde ve maliyetle birlikte ölçmektir. Dikkatin bağımsız etkisini ayırmak için ayrıca dikkatsiz bir hibrit kontrolü gerekir.",
    10,
)
start("Örneklem ve veri bütünlüğü", "02   Veri")
for t in section("Veri ve örnekleme").split("![")[0].split("\n\n"):
    if t.strip():
        para(t, 10)
fig(
    "distribution.png",
    480,
    "Şekil 1. Solda eğitim dizilerinin uzunluğu ve kırmızı eşik, sağda sınıf başına bölüm sayıları.",
)
head("Denetim sonucu")
para(section("Kesin veri denetimi"), 10)
para(
    "İlk aday bölümde pilotla 41 test kimliği ortaktı. Hiçbir tam model eğitilmeden bu bölüm bırakıldı. Yeni manifest, Drive’daki eğitim manifestiyle aynı SHA-256 özetini verdi. Pilot ağırlıkları aktarılmadı.",
    10,
)
start("Aynı çizimden iki temsil", "03   Ön işleme")
fig(
    "samples.png",
    390,
    "Şekil 2. Her sınıfın ilk eğitim örneği. Kenar ayrıntıları 32 × 32 raster üzerinde görülebilir.",
)
head("Görüntü ve hareket özellikleri")
para(section("Temsiller ve ağlar").split(chr(96) * 3)[0], 10)
para(
    "Sıra vektörü [x, y, Δx, Δy, bitiş] olarak tanımlanır. Eğitim medyanı 33 noktayken uç değer 1.309’a ulaşır. 111 adımlık sınır uzun kuyruk için gereksiz dolgu maliyetini azaltır. Son nokta gerçek çizgi bitişi değilse yapay bitiş eklenmez.",
    10,
)
start("Model akışı ve eğitim protokolü", "04   Yöntem")
table(
    [
        ["Ağ", "Giriş", "Özet", "Parametre"],
        ["CNN", "B × 1 × 32 × 32", "128", "161.364"],
        ["LSTM", "B × 111 × 5", "128", "71.700"],
        ["GRU", "B × 111 × 5", "128", "54.420"],
        ["Hibrit", "İki giriş", "128 + 128", "199.508"],
    ],
    [98, 161, 125, 125],
    20,
)
head("Hibrit ağın hesaplama akışı")
for x, lines in [
    (
        43,
        [
            "Görüntü",
            "3 × 3 evrişim → BN → ReLU → havuz",
            "32 → 64 → 128 kanal, son harita 4 × 4",
            "2 × 2 uyarlamalı ortalama → 512 → 128",
        ],
    ),
    (
        302,
        [
            "Kalem dizisi",
            "Paketleme → BiGRU (64 + 64)",
            "B × 111 × 128 → skor → maske",
            "Softmax → ağırlıklı toplam → 128",
        ],
    ),
]:
    box(x, y - 76, 250, 76, "#E8F3F2")
    for j, t in enumerate(lines):
        label(x + 9, y - 16 - j * 16, t, 9, "D" if j else "B")
y -= 94
para(
    "                 ↘                         Birleştirme  →  B × 256                         ↙<br/>                         Dropout (0,25)  →  doğrusal katman  →  B × 20",
    10,
    teal,
    True,
)
para(section("Temsiller ve ağlar").split(chr(96) * 3)[-1], 9.6)
head("Sabit ortak ayarlar")
para(section("Öğrenme ve değerlendirme").split("\n\n")[0], 9.6)
para(
    "B yığın boyutudur. Tohum 42, karıştırma her dönemde 42 + dönem indisiyle yapılır. Pilot grubundaki 400 çizim ana örneklemden ayrıdır. CPU pilotu 320 eğitim ve 40 doğrulama kaydıyla gradyanları, maske toplamını ve ağırlıkların yeniden yüklenmesini sınadı. 40 pilot test çizimi kullanılmadı.",
    9.6,
)
start("Öğrenme eğrileri ve erken durdurma", "05   Doğrulama")
fig(
    "results/curves.png",
    451,
    "Şekil 3. Kesikli çizgiler en düşük doğrulama kaybını gösterir. Eksen ölçekleri panellere göre değişir.",
)
para(
    "CNN’de 9. dönemden 13. döneme eğitim kaybı 0,231’den 0,187’ye inerken doğrulama kaybı 0,293’ten 0,315’e çıktı. Doğruluk hafif artsa da kayıp kötüleşti. Bu durum hatalı kararlarda artan güvenle uyumludur. Hibritte 11–15 arasında eğitim kaybı 0,189’dan 0,148’e düştü, doğrulama kaybı 0,260’tan 0,344’e çıktı. Her iki ağda da erken durdurma devreye girdi.",
    9.6,
)
para(
    "GRU ve LSTM en düşük doğrulama kaybına 25. dönemde ulaştı. Eğitim ve doğrulama doğruluğu farkları sırasıyla 1,41 ve 1,38 yüzde puandır. Küçük fark, ağır aşırı uyum izlenimi vermiyor. Son dönemdeki iyileşme nedeniyle yetersiz öğrenme ile bütçe sınırını ayırmak güçtür.",
    9.6,
)
models = ["CNN", "LSTM", "GRU", "Hybrid"]
r = {m: json.loads(Path("results", m, "metrics.json").read_text()) for m in models}


def fmt(f):
    return f"{f:.2f}".replace(".", ",")


start("Bağımsız test bölümünde performans", "06   Bulgular")
para(
    "Test örnekleri doğrulama kaybı ile belirlenen ağırlıklara bir kez verildi. Kaydedilmiş tahminlerden yeniden hesaplanan 20 sınıfın kesinlik, duyarlılık ve F1 değerleri dört modelin JSON kayıtlarıyla eşleşti."
)
head("Tablo 1   /   Test ölçümleri (%) ve çapraz entropi")
table(
    [["Model", "Doğruluk", "Makro P", "Makro R", "Makro F1", "Kayıp"]]
    + [
        [m, fmt(100 * v["accuracy"])]
        + [fmt(100 * v["macro avg"][k]) for k in ["precision", "recall", "f1-score"]]
        + [str(round(v["loss"], 4)).replace(".", ",")]
        for m, v in r.items()
    ],
    [79, 89, 83, 83, 95, 80],
)
para(
    "Kesinlik (P), bir sınıfa atananların ne kadarının doğru olduğunu ölçer. Duyarlılık (R), gerçek sınıf üyelerinin ne kadarının bulunduğunu ölçer. F1 = 2PR / (P + R). Makro F1, sınıf F1’lerinin ortalamasıdır. Her sınıfta 500 test çizimi olduğu için makro duyarlılık toplam doğruluğa eşittir."
)
head("Tablo 2   /   Tesla T4 üzerinde eğitim ve doğrulama")
table(
    [
        ["Model", "En iyi / son", "Süre (sn)", "Sn / dönem", "Hata"],
        ["CNN", "9 / 13", "60,18", "4,63", "768"],
        ["LSTM", "25 / 25", "82,83", "3,31", "1.088"],
        ["GRU", "25 / 25", "78,59", "3,14", "1.009"],
        ["Hibrit", "11 / 15", "204,24", "13,62", "710"],
    ],
    [100, 119, 99, 106, 85],
)
para(
    "Google Colab üzerinde PyTorch 2.14.1+cu130 kullanıldı. Dönem süreleri eğitim ve doğrulamayı kapsar. Veri indirme, ağırlıkları diske yazma, bağımsız test ve grafik çizimi kapsam dışındadır. Değerler tek çalıştırmaya aittir ve çıkarım gecikmesini ölçmez."
)
para(
    "Hibrit ağın CNN’e göre parametre artışı %23,64, toplam süre oranı 3,39’dur. En az parametreli GRU, LSTM’den 79 fazla doğru karar üretmiştir. Başarı, süre ve model boyutuna verilen ağırlıklar farklı seçimlere yol açar."
)
start("Sınıf düzeyinde karşılaştırma", "07   Bulgular")
para(
    "Tablo 3. Hücrelerde sırasıyla kesinlik, duyarlılık ve F1 yüzdeleri bir ondalıkla gösterilir. Son sütun hibrit ile CNN arasındaki doğru tahmin sayısı farkıdır. Her satır 500 gerçek örneğe dayanır.",
    10,
)
diff = json.loads(Path("results/paired.json").read_text())["delta"]
table(
    [["Sınıf"] + models + ["Fark"]]
    + [
        [n]
        + [
            " / ".join(
                f"{100*r[m][n][k]:.1f}".replace(".", ",")
                for k in ["precision", "recall", "f1-score"]
            )
            for m in models
        ]
        + [f"{diff[n]:+d}"]
        for n in CLASSES
    ],
    [78, 98, 98, 98, 98, 39],
    22,
    8.1,
)
para(
    "Hibrit ağ, CNN’e göre 11 sınıfta daha fazla, sekiz sınıfta daha az örneği doğru bildi. Zarfta doğru sayısı değişmedi. En büyük düşüş ağaçta 13, ampulde 10 ve ayda 8 çizimdir. Yalnız doğru sayısı eşitken bile yanlış pozitiflerin dağılımı değiştiğinde kesinlik ve F1 farklılaşabilir.",
    10,
)
start("58 ek doğru kararın dağılımı", "08   Eşleştirilmiş analiz")
para(
    "Aynı test çizimleri iki modele de aynı sırada sunuldu. Tahmin dosyaları kimlik sütunu içermez. Eşleştirme ortak manifest, sıralı test döngüsü ve birebir eşleşen gerçek sınıf dizilerine dayanır."
)
table(
    [
        ["10.000 test çizimi", "CNN doğru", "CNN hatalı", "Toplam"],
        ["Hibrit doğru", "9.058", "232", "9.290"],
        ["Hibrit hatalı", "174", "536", "710"],
        ["Toplam", "9.232", "768", "10.000"],
    ],
    [175, 112, 112, 110],
)
head("Hangi sınıflar farkı taşıdı?")
para(
    "Güneş için doğru sayısı 439’dan 484’e, saat için 442’den 470’e yükseldi. Bu iki sınıfta sırasıyla 9,0 ve 5,6 yüzde puanlık duyarlılık artışı görüldü. Geri kalan 9.000 çizimde hibrit 8.336, CNN 8.351 doğru karar verdi. Bu sonradan yapılan ayrıştırma, genel puanın sınıf bileşimine duyarlılığını gösterir."
)
head("Belirsizlik ve testin kapsamı")
para(
    "Modellerin doğruluğunun ayrıştığı 406 örnekte, eşit marjinal başarı varsayımı altında hibrit lehindeki sayı Binom(406, 0,5) dağılımıyla karşılaştırıldı. İki yönlü kesin McNemar testi p = 0,00461 verdi. Karşılaştırma sonuçlar görüldükten sonra seçildiği için keşifseldir. Bu test makro F1 farkını değerlendirmez."
)
para(
    "Her örnekte hibrit doğruluğundan CNN doğruluğu çıkarılarak −1, 0 veya +1 elde edildi. Sınıf içi örnek varyanslarının ortalaması 10.000’e bölünüp karekökü alındı. Normal yaklaşımla fark için yaklaşık %95 güven aralığı +0,19 ile +0,97 yüzde puandır. Hesap, sabit sınıf ağırlıkları ve bağımsız çizimler varsayar."
)
para(
    "Aynı kişiden gelen çizimler ilişkili olabilir. Tek tohum kullanıldığı için eğitim rastlantısallığı aralığa dahil değildir. Farkın başka eğitimlerde veya 345 kategorinin tamamında korunacağı sonucuna varılamaz."
)
fig(
    "results/Hybrid/examples.png",
    215,
    "Her sınıftan ilk hatalı hibrit tahmini. Soldaki ad gerçek sınıftır. Bu seçki hata oranlarını yansıtmaz. Tam boyutlu görsel results/Hybrid/examples.png dosyasındadır.",
)
explain = [
    "En sık hata 48 ay çiziminin daire olarak etiketlenmesidir. 47 takvim klavye, 40 saat ay, 34 güneş ampul olarak sınıflandı. Izgaralı nesnelerin dış çerçeveleri ve iç bölmeleri benzer görünebilir. Bu yorum görsel yakınlık hipotezidir.",
    "Takvimde 500 çizimin 387’si doğru sınıflandırıldı. 36 takvim kitap, 21 takvim klavye olarak işaretlendi. Ayın daire olarak sınıflandığı 52 örnek, sıranın tek başına dairesel biçimleri ayırmaya yetmediğini düşündürüyor.",
    "GRU 400 takvimi ve 406 ayı doğru tanıdı. 31 takvim kitap olarak, 25 anahtar bulut olarak tahmin edildi. Sıra modelleri arasında GRU genel olarak önde olsa da ay sınıfında LSTM bir ek doğru karar verdi.",
    "53 ay daire, 39 takvim klavye ve 20 cep telefonu takvim olarak sınıflandı. CNN’de 40 olan saatten aya hata sayısı 9’a, 34 olan güneşten ampule hata sayısı 5’e indi. Buna karşılık aydan daireye hatalar 48’den 53’e çıktı.",
]
for i, m in enumerate(models):
    start(m + " | Hata matrisi", "09   Hata analizi")
    fig(
        "results/" + m + "/matrix.png",
        490,
        f"Şekil {4+i}. Satır gerçek sınıfı, sütun tahmini gösterir. Boş hücreler sıfırdır. Renk yoğunluğu sayıların kareköküne göre ölçeklenmiştir. Köşegen doğru kararlardır.",
    )
    head("Hata örüntüsü")
    para(explain[i])
start("Zamansal dikkat nasıl okunmalı?", "10   Model incelemesi")
fig(
    "results/Hybrid/attention.png",
    445,
    "Şekil 8. Her seçili sınıfın ilk test çizimi ve geçerli noktalara ait ağırlıklar. Dikey gri çizgiler kalem kaldırmayı işaretler. Y ekseni her satırda farklıdır.",
)
para(
    "Bilgisayar çiziminde ağırlık yaklaşık 43. nokta çevresinde yükseliyor. Ampulde belirgin yükseliş yaklaşık 22. noktada görülüyor. Ay örneğinde hem ilk hem son noktalar yüksek ağırlık alıyor. Karede daha az nokta olduğundan dağılımın doğal ölçeği farklıdır."
)
para(
    "Her örnekte geçerli ağırlıkların toplamı birdir. Grafikteki yatay eksen zaman damgası içermez. BiGRU geçmiş ve gelecek hareketleri birlikte kodladığından tepe noktası tek bir parçanın kararı belirlediğini kanıtlamaz. Görsel dalın katkısı da bu grafikle ölçülemez."
)
start("Sonuç ve yeniden üretim", "11   Tartışma")
head("Hangi model tercih edilmeli?")
para(
    "Bu örneklemde en yüksek makro F1 hibrit ağdadır. CNN’den 0,54 yüzde puan daha yüksek makro F1 için yaklaşık 144 saniye ek eğitim ve doğrulama süresi gerekmiştir. Çizgi sırasının saklanmadığı bir uygulamada CNN tek görüntüyle çalışır. Yalnız vektör verisinin bulunduğu ve parametre sayısının önemli olduğu durumda GRU güçlü bir seçenektir."
)
head("Sınırlılıklar")
para(
    "Örnekler kaynak dosyalarının başından alınmıştır. Dosya sırasındaki sistematik etkiler ve çizici kimliğinin bulunmaması genellemeyi sınırlar. Benzersiz raster denetimi birbirine çok yakın şekilleri ya da aynı kişinin farklı çizimlerini ayıklamaz. Etiket, oyunda istenen kategoriyi belirtir. Özellikle ay ve daire gibi sınıflarda etiketle görsel içerik örtüşmeyebilir."
)
para(
    "Ağlar aynı bütçe üst sınırı altında karşılaştırıldı. Yön sayısı, parametre sayısı ve dikkat birlikte değiştiği için kazanımın yalnızca dikkat mekanizmasından kaynaklandığı söylenemez. Yeni bir araştırmada benzer kapasiteli dikkatsiz bir füzyon ağı ve farklı tohumlar kullanılabilir."
)
head("Deney kaydı")
para(
    "README’deki sırayla veri hazırlama, pilot, manifest denetimi ve eğitim yürütülür. Kaydedilen test kararlarını incelemek için analysis.py yeterlidir. results altında sınıf metrikleri, eğitim geçmişi, tahminler ve örnek hatalar bulunur. report.py bu PDF’yi üretir. Veri ve ağırlıklar kaynak paketinden hariç tutulmuştur.",
    10,
)
head("Veri ve yazılım kaynakları")
para(
    "Akademik kaynakların tam künyeleri ve bağlantıları s. 2’dedir. [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Çizimler alt kümeye ayrıldı, ölçeklendi ve rasterleştirildi.",
    9.6,
)
para(
    "[PyTorch](https://pytorch.org/) • [NumPy](https://numpy.org/) • [Pillow](https://python-pillow.org/) • [Requests](https://requests.readthedocs.io/) • [scikit-learn](https://scikit-learn.org/) • [SciPy](https://scipy.org/) • [Matplotlib](https://matplotlib.org/) • [ReportLab](https://www.reportlab.com/)",
    10,
)
assert page == 15 and y > 38
c.save()
