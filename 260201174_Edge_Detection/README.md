# Kenar Algılama

**Bilgisayarlı Görmenin Temelleri · Gündüz, Grup 8**  
Semih Güler · Mehmet Eren Kışı · Samed Emre Karaoğlan

Projedeki Canny uygulaması ile OpenCV Canny aynı 51 sentetik test görüntüsünde karşılaştırıldı. Ayrı bir deneyde, görüntünün bir yarısı daha gürültülüyken yerel eşikli Scharr'ın sonuçları incelendi. Sobel ve Prewitt çıktıları da demoda görülebilir.

## Ödev isterleri: OpenCV çıktıları

| İster | Dosya | Ne yapıyor |
|---|---|---|
| Çıktı 1: OpenCV uygulaması ve sonuçları | `opencv_kenar.py` | `cv2.GaussianBlur` + `cv2.Canny` (3 × 3 Sobel, L2 gradyan) |
| Çıktı 2: OpenCV'nin yöntemini kendimiz yazmak | `kendi_canny.py` | Aynı yöntem yalnızca NumPy ile: 8 bit sabit noktalı Gauss, tam sayı Sobel, 4 yönlü inceltme, 8 komşulu histerezis |
| Çıktı 2: OpenCV ile kıyaslama | `opencv_kiyasla.py` | İkisini aynı girdide çalıştırır; piksel farkı, F1 ve süreyi yazar |

```powershell
python opencv_kenar.py assets/astronaut.png opencv_canny.png --sigma 1.2 --alt 73.44 --ust 183.6
python opencv_kiyasla.py
```

**Sonuç (σ = 1,2; eşikler 73,44 / 183,6):** 51 test görüntüsünün 51'inde kendi Canny'miz OpenCV ile piksel piksel aynı (0 / 82.063 kenar pikseli farklı), F1 ikisinde de 0,9715. Fotoğrafta 4 farklı σ ve 3 farklı eşikle (12 ayar) de fark 0 piksel. OpenCV görüntü başına ortalama 0,35 ms, kendi kodumuz 15,8 ms sürdü (OpenCV C++ ve SIMD kullanıyor). Ayrıntılar `sonuclar/opencv_kiyas.json`, `opencv_kiyas.csv` ve `opencv_kiyas.png` dosyalarında. Demoda **Canny** yönteminde **OpenCV ile karşılaştır** görünümü iki çıktıyı ve fark piksel sayısını gösterir.

Kendi Canny'mizin OpenCV ile birebir aynı çıkması için OpenCV'nin ayrıntıları da izlendi: Gauss katsayıları 1/256 biriminde tam sayıya yuvarlanır (σ = 1,2'de [0, 4, 21, 60, 86, 60, 21, 4, 0]), inceltmede tan 22,5° tam sayı sabitiyle (13573 / 2¹⁵) karşılaştırılır ve eşit komşularda OpenCV'nin kuralı (bir yanda >, öbür yanda ≥) uygulanır. Aşağıdaki yerel eşik deneyindeki "Canny (proje)" ise çift doğrusal inceltme kullanan ayrı bir sürümdür.

## Demoyu başlatma

ZIP'i bir klasöre çıkar ve Windows'ta **Demoyu_Ac.cmd** dosyasını aç. Python 3.10 veya üzeri gerekir. Paketler eksikse proje klasöründe şu komutları çalıştır.

```powershell
python -m pip install -r requirements.txt
python app.py
```

Paketler kurulduktan sonra demo çevrimdışı açılır. Varsayılan eşikleri ve kazancı `sonuclar/ozet.json` dosyasından okur. **PNG kaydet** sağdaki görüntüyü kaydeder. Demo, uzun kenarı 1.600 pikseli aşan görselleri küçültür. Komut satırı özgün boyutta çalışır. Projeyi başka bilgisayara taşırken `.venv` klasörünü ZIP'e ekleme. Hedef bilgisayarda bağımlılıkları `requirements.txt` dosyasından kur.

## Sınıfta demo akışı

1. **Sentetik örnek** seç. **Canny** yönteminde **OpenCV ile karşılaştır** görünümünü aç. Solda OpenCV, sağda proje Canny'si gösterilir. İki çıktı, aynı görüntü ve aynı ölçeğe getirilmiş eşiklerle hesaplanır. Tek bir OpenCV çıktısı için **OpenCV Canny** yöntemini seç.
2. **Bölgesel örnek** seç. Solda Canny, sağda Yerel Scharr açılır. Sağ üstteki daireye bak. Canny sağ yarıdaki gürültüyü bastırmak için tüm görüntüde 0,18 eşiğini kullanır ve dairenin çoğunu kaçırır. Yerel Scharr solda 0,14, sağda yaklaşık 0,18 eşik kullanır ve dairenin bir kısmını bulur.
3. **Yerel üst eşik** görünümünde sağ yarının neden daha açık olduğunu göster. Açık ton daha yüksek eşik demek. Bu görünüm gradyan görünümleriyle aynı parlaklık ölçeğindedir.
4. **Kazanç** değerini 10 yapıp **Uygula**'ya bas. Projenin ilk sürümündeki ayar buna denk gelir. Sağ yarıdaki eşik iki katından fazla yükselir (yaklaşık 0,40) ve daire tamamen kaybolur.
5. **Fotoğraf örneği** seç ve **Renkli bindirme** görünümünü aç.

**Gauss σ** yumuşatma ölçeğini piksel cinsinden verir. **Gürültü σ**, [0, 1] yoğunluk aralığında eklenen gürültünün standart sapmasıdır. **Kazanç** yalnızca Yerel Scharr'da etkindir. Üst eşiğin, gradyandaki gürültünün standart sapmasının kaç katı olacağını belirler.

## Yerel eşik nasıl hesaplanıyor?

1. Gauss artığı |I − G∗I| üzerinden 11 × 11 alanda medyan alınır ve 1,4826 ile çarpılır. Bu, artığın yerel standart sapmasıdır.
2. Gauss ve türev süzgeçleri gürültüyü azaltır. Bu yüzden artıktaki gürültü, süzgeçlerin dürtü yanıtından hesaplanan oranla gradyan ölçeğine çevrilir (σ = 1,2'de yaklaşık 0,22 / 0,91). Sonuç s, gradyan bileşenindeki gürültünün standart sapmasıdır.
3. Üst eşik = max(H, c·s), alt eşik = max(0,4·H, 0,4·c·s). İnceltme ve histerezis Canny'deki gibidir.

İlk sürümde eşik doğrudan piksel gürültüsüyle (2,4·n) ölçekleniyordu. Gradyan gürültüsü piksel gürültüsünden yaklaşık 4 kat küçük olduğundan bu ayar c ≈ 10'a karşılık geliyordu. Bu yüzden gürültülü yarıda orta kontrastlı kenarlar da siliniyordu.

## Deneyi yeniden üretme

```powershell
python deney.py
python edge_detection.py assets/astronaut.png canny.png --yontem Canny --sigma 1.2 --alt 0.072 --ust 0.18
python edge_detection.py assets/astronaut.png opencv_canny.png --yontem "OpenCV Canny" --sigma 1.2 --alt 0.072 --ust 0.18
python edge_detection.py assets/astronaut.png yerel_scharr.png --yontem "Yerel Scharr" --sigma 1.2 --alt 0.056 --ust 0.14 --kazanc 4.5
```

`deney.py` her yöntemin üst eşiğini (11 aday), yerel eşikli yöntemlerde kazancı da (10 aday) yalnızca ayrılmış sahne 0 üzerinde seçer. Kalibrasyonda tekdüze (0; 0,06; 0,12) ve bölgesel gürültülü görüntüler birlikte kullanılır. Test, sahne 1–3 üzerinde dört tekdüze koşul ve bir bölgesel gürültü koşulunda yapılır: 51 test görüntüsü, beş yöntemde 255 ölçüm. Ölçüm, geometrik şekillerin iç sınırları ve 1,5 piksel uzaklık toleransıyla yapılır. Eşleştirme bire bir değildir. Gerçek fotoğraf yalnızca görsel karşılaştırma içindir.

Çıktılar `sonuclar/` klasörüne yazılır:

- `olcumler.csv`: her görüntü ve yöntem için kesinlik, duyarlılık, F1
- `ozet.json`: seçilen parametreler, kalibrasyon F1'i, kazanç eğrisi, koşul başına ortalama ± standart sapma, sahne başına F1, Canny ile eşleştirilmiş karşılaştırma ve ek deney
- `canny_karsilastirma.csv`: proje Canny'si ve OpenCV Canny için aynı 51 görüntüden 102 ölçüm. Koşul ortalamaları, eşleşmiş F1 farkları ve OpenCV sürümü `ozet.json` içindeki `opencv_karsilastirma` alanında yer alır.
- `canny_karsilastirma.png`: gürültülü girdi ve iki Canny çıktısı. Diğer üç görsel klasik ve yerel eşikli yöntemleri gösterir.

**Canny + yerel eşik** bir ablasyondur. Sobel gradyanlı Canny'ye yalnızca yerel eşik eklenir. Sonuçları Yerel Scharr ile neredeyse aynıdır, yani fark Scharr çekirdeğinden değil yerel eşikten gelir.

## OpenCV Canny karşılaştırması

İki sürüm aynı Gauss çıktısından başlar (σ = 1,2 piksel). OpenCV için bu çıktı 8 bite çevrilir. `cv2.Canny` 3 × 3 Sobel ve `L2gradient=True` ile çalışır. Proje çekirdeğindeki Sobel ağırlıkları 1/4 ile normalize edildiğinden eşikler `255 × 4` ile çarpılır. Alt ve üst eşikler proje için 0,072 ve 0,180, OpenCV için 73,44 ve 183,60 olur. İki uygulamada da proje Canny'sinin kalibrasyon sahnesinde seçilen eşik çifti kullanılır.

| Yöntem | Kesinlik | Duyarlılık | F1 |
|---|---:|---:|---:|
| Canny (proje) | 0,996 | 0,948 | 0,970 |
| OpenCV Canny | 0,994 | 0,953 | 0,972 |

Değerler 51 görüntünün ortalamasıdır. OpenCV, üç tekdüze gürültü koşulunda daha yüksek ortalama F1 verdi. Bölgesel gürültüde proje Canny'si 0,975, OpenCV 0,972 F1 elde etti. Ölçümlerde aynı 1,5 piksel tolerans kullanıldı. Proje Canny'si inceltmede çift doğrusal enterpolasyon kullanır. OpenCV'nin 8 bit girdisi ve yönleri ayrık ele alan inceltmesi, kenar haritalarındaki piksel farklarına katkıda bulunabilir. [OpenCV Canny kılavuzu](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)

## Yerel eşik deneyinin sonuçları

Seçilen değerler: Sobel ve Prewitt 0,12; Canny 0,18; Yerel Scharr H = 0,14 ve c = 4,5.

| Gürültü σ | n | Canny | Yerel Scharr | Canny + yerel eşik |
|---|---|---|---|---|
| 0,00 | 3 | 0,968 ± 0,056 | 0,968 ± 0,056 | 0,968 ± 0,056 |
| 0,04 | 12 | 0,963 ± 0,046 | 0,968 ± 0,048 | 0,968 ± 0,048 |
| 0,08 | 12 | 0,966 ± 0,047 | 1,000 ± 0,000 | 1,000 ± 0,000 |
| 0,12 | 12 | 0,976 ± 0,034 | 0,995 ± 0,006 | 0,996 ± 0,005 |
| 0,03 / 0,18 (bölgesel) | 12 | 0,975 ± 0,030 | 0,971 ± 0,025 | 0,974 ± 0,023 |

- Tekdüze 0,08 ve 0,12 gürültüde yerel eşik daha iyi ve daha kararlı.
- Eşikler bölgesel gürültü de görülerek seçildiğinde, bölgesel testte ortalama F1 farkı 0,004'ün altında kaldı. Canny tek ve yüksek bir eşikle (0,18) gürültüyü bastırır ama düşük kontrastlı daireyi kaçırır. Yerel Scharr daireyi daha çok bulur ama gürültülü yarıda biraz daha fazla yanlış piksel bırakır.
- **Ek deney:** Eşikler yalnızca tekdüze gürültüyle seçilirse Canny 0,14 eşiğinde kalır ve bölgesel testte F1 0,884'e düşer. Yerel Scharr ise kendini ayarlar ve 0,953'te kalır. Yerel eşiğin asıl yararı, ayar sırasında görülmemiş gürültü düzeylerine dayanıklılıktır. Bu ek deneyde Yerel Scharr'ın tabanı aday aralığının alt ucunda (0,02) çıkar ve `deney.py` bunu uyarı olarak yazar.
- Kontrastı 0,185 olan daire, temiz görüntüde iki yöntemin de eşiğinin altında kalır. Canny'nin F1'inin gürültüyle hafifçe artmasının nedeni budur: gürültü dairenin bazı piksellerini eşiğin üstüne iter, histerezis de çemberin bir kısmını geri kazanır.

## Sınırlılıklar

- Sahneler basit geometrik şekillerden oluşur. Kalibrasyon tek bir sahnede yapılır.
- Gürültü [0, 1] aralığına kırpılır. Koyu arka planda σ = 0,18 iken bu gürültüyü Gauss olmaktan çıkarır.
- Gerçek fotoğrafta gürültü tahmini dokuyu da (saç, bayrak) gürültü sayar ve orada eşiği yükseltir.
- Sobel ve Prewitt'te inceltme yoktur. Kalın kenarlar 1,5 piksel toleransı aştığı için F1'leri 0,89 civarında kalır.

## Kaynaklar

- Derek Hoiem, *Lecture 06 – Edge Detection*, University of Illinois, 2017. Dersle birlikte verilen sunum.
- John Canny, *A Computational Approach to Edge Detection*, IEEE TPAMI, 8(6), 679–698, 1986. [DOI kaydı](https://doi.org/10.1109/TPAMI.1986.4767851)
- Hanno Scharr, *Optimale Operatoren in der Digitalen Bildverarbeitung*, doktora tezi, Universität Heidelberg, 2000.
- Peter J. Rousseeuw ve Christophe Croux, *Alternatives to the Median Absolute Deviation*, Journal of the American Statistical Association, 88(424), 1273–1283, 1993.
- Rafael C. Gonzalez ve Richard E. Woods, *Digital Image Processing*, 4. baskı, Pearson, 2018.
- Eileen Collins fotoğrafı, NASA. Projeye scikit-image veri örneğinden alındı. [Görsel ve kamu malı bilgisi](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.astronaut)
