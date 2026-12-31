# Türkçe belgelere çevrimdışı soru sor

[![tests](https://github.com/Aydinfatih21/turkish-document-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/Aydinfatih21/turkish-document-qa/actions/workflows/tests.yml) [English](README.md)

Bir PDF ya da metin dosyası yükle, Türkçe sor, cevabı dayandığı parçalarla birlikte gör. Gömme modeli de sohbet modeli de kendi
bilgisayarında çalışır. Bu, hasta listeleri gibi hiçbir yere yüklenemeyecek belgeler için önemlidir. Uygulama
[Foundry Local](https://learn.microsoft.com/azure/foundry-local/), [Ollama](https://ollama.com) ve OpenAI uyumlu API sunan diğer
sunucularla çalışır.

![Uygulama, örnek belgelerle ilgili üç soruyu cevaplıyor](docs/screenshot.png)

İlk sürüm, sık sık yanlış cevap veren tek bir betikti. Bu sürüm bunun nedenlerini buluyor, düzeltiyor ve eski kodu karşılaştırma için
saklıyor.

## Sonuçlar

Üç yapay belge hakkında 78 soru: 48 kişilik bir randevu listesi, bir kliniğin kuralları ve bir cihazın kılavuzu. *Bulamadı*,
uygulamanın bilgi bulamadığını söylediği durumdur. Okuyanı yalnızca yanlış cevap yanıltabilir.

| Sürüm | Sohbet modeli | Doğru | Bulamadı | Yanlış |
|---|---|---|---|---|
| İlk sürüm | `qwen2.5:1.5b` | 35 | 14 | 29 |
| Şimdi | `qwen2.5:1.5b` | 39 | 31 | 8 |
| Şimdi | `gemma3:1b` | 43 | 25 | 10 |
| Şimdi | `qwen2.5:3b` | 61 | 16 | 1 |
| Şimdi | `gemma3:4b` | 72 | 3 | 3 |

Soru türüne göre doğru cevaplar:

| | Soru | İlk sürüm, `qwen2.5:1.5b` | Şimdi, `qwen2.5:1.5b` | Şimdi, `gemma3:4b` |
|---|---|---|---|---|
| Kişi, tam adıyla | 12 | 7 | 9 | 12 |
| Kişi, özensiz yazılmış | 10 | 5 | 6 | 10 |
| Tarihten kişiye | 12 | 1 | 0 | 12 |
| Kurallar ve kılavuz | 26 | 17 | 8 | 23 |
| Kaç tane | 8 | 0 | 7 | 7 |
| Belgelerde olmayan | 10 | 5 | 9 | 8 |

Yeni sürüm eski modelle bile çok daha az yanlış yapıyor, ama o model hâlâ zayıf: emin olmadığında artık "bulamadım" diyor ve kurallarla
ilgili soruların eskisinden daha azını cevaplıyor. Bilgisayar kaldırıyorsa `gemma3:4b` daha iyi seçimdir. Onun üç yanlışından biri bir
kuralla, ikisi belgelerde hiç geçmeyen doktorlarla ilgili.

Yalnızca arama; ölçüt, cevabın modelin gördüğü parçalar arasında olup olmadığı:

| Arama | Cevap bulundu | Parçalardaki başka kişi sayısı, ortalama |
|---|---|---|
| İlk sürüm | 55 / 60 | 20,0 |
| Şimdi, yalnızca kelimeler | 58 / 60 | 0,1 |
| Şimdi, yalnızca gömmeler | 40 / 60 | 1,1 |
| Şimdi, ikisi birlikte | 60 / 60 | 0,2 |

**Komut metni nasıl seçildi?** İyi arama yetmedi: küçük modeller, doğru satır önlerindeyken de sık sık "bulamadım" dedi. Üç komut metni ve
parçaları göstermenin üç yolu, yukarıdaki sayılar dürüst kalsın diye başka belgelerde karşılaştırıldı (kütüphane listesi, yurt
kuralları, bisiklet kılavuzu). Her hücre dört sohbet modelinin toplam doğru / yanlış cevabını gösterir; toplam 216 cevap var:

| Komut metni | Bulunan bütün satırlar | Yalnızca eşleşen satırlar | Yalnızca eşleşen satırlar, liste hâlinde |
|---|---|---|---|
| özgün | 95 / 31 | 102 / 27 | 120 / 32 |
| kısa, kod sözcüğü | 111 / 40 | 125 / 30 | 129 / 28 |
| kısa, cümle | 127 / 73 | 146 / 49 | 145 / 52 |

"Kod sözcüğü" ve "cümle", modelin bir şey bulamadığını söylemesinin iki yolu. Başka kişilere ait satırları çıkarmak her komut metninde işe
yaradı. Uygulama, doğru eksi yanlış farkı en yüksek olan seçeneği kullanıyor: kod sözcüklü kısa metin ve liste hâlinde yalnızca eşleşen
satırlar.

**Tarih aralıkları ve tam listeler.** "1 Aralık'tan sonra kimlerin randevusu var?" sorusu üç parçaya değil, bütün tabloya bakmayı
gerektirir. Bu soruları dil modeli değil, kod cevaplıyor. Kod yazılırken yalnızca klinik tablosuyla ilgili 18 soru kullanıldı. Kütüphane
tablosuyla ilgili 18 soru önceden yazılmıştı ve ilk kez en sonda soruldu:

| | Doğru | Bulamadı | Yanlış |
|---|---|---|---|
| Klinik, kod yazılırken kullanılan | 18 | 0 | 0 |
| Kütüphane, ilk soruşta | 15 | 3 | 0 |
| Kütüphane, üç eksik giderilince | 18 | 0 | 0 |

Doğru, sayının tam tutması ya da listede doğru adların hepsinin bulunması ve başka ad olmaması demek. 36 sorunun 7'si bilerek belirsiz,
örneğin tabloda iki tarih sütunu olduğu için. Bunlarda cevap vermemek doğru sayılıyor. Önceki sürüm bütün aralıkları reddediyor, en fazla üç
kişi sayabiliyordu ([sorular](benchmark/filters.py), [sonuçlar](benchmark/results_filters.json)).

Her şey [benchmark/](benchmark) klasöründe: [sorular](benchmark/questions.py), bütün cevaplar
([son ölçüm](benchmark/results_models.json), [komut metni karşılaştırması](benchmark/results_tuning.json)) ve kod. Cevapları başka bir dil
modeli değil, sabit kurallar değerlendiriyor.

## Ne yanlıştı, ne değişti?

| İlk sürüm | Neden | Şimdi |
|---|---|---|
| Kelimeler ortadan bölünüyordu, içinde tablo olmayan bir PDF'ten 51 "kayıt" çıkıyordu | Sütunlar her sayfada harflerin konumundan tahmin ediliyordu | Sütun sınırı, her satırda boş kalan bir aralık olmak zorunda. Düz yazıda böyle bir aralık yok |
| "Kaç hasta var?" sorusu saklanan metin parçası sayısını veriyordu | Üç parça gören bir model tabloyu sayamaz | Satırları kod sayıyor. Güvenilir sayamıyorsa tahmin etmek yerine bunu söylüyor |
| Tek bir hastayla ilgili soru, modele ortalama 20 başka hastanın verisini de gönderiyordu | Bütün tablo tek parça olarak saklanıyordu | Her satır ayrı bir kayıt, başkalarına ait satırlar çıkarılıyor |
| Türkçe harfsiz ya da ek almış adlar ve *30 Kasım* gibi tarihler bulunamıyordu | Yalnızca birebir aynı kelimeler sayılıyordu | Harfler sadeleştiriliyor, kelimeler beş harfe kısaltılıyor, bütün tarihler tek biçime çevriliyor. BM25 ile gömmeler birlikte kullanılıyor |
| 60 tablo satırı 8.000 karakterden 236.000 karaktere şişiyordu | `sentences[-0:]` boş liste değil, listenin tamamıdır | Düzeltildi, tekrarlamaması için test eklendi |
| Yarıda kalan yükleme belgenin yarısını bırakıyordu | Her parça tek başına kaydediliyordu | Her belge tek işlemde kaydediliyor |
| Aynı ağdaki herkes uygulamayı açabiliyordu | Streamlit'in varsayılan ayarı | Yalnızca `127.0.0.1` adresini dinliyor, kullanım istatistiği göndermiyor |

Türkçe kelimeleri beş harfte kesmek kaba görünür, ama aramada tam bir kök bulucuya yakın sonuç verir
([Can ve ark., 2008](https://doi.org/10.1002/asi.20750)).

## Nasıl çalışıyor?

```mermaid
flowchart LR
    file[PDF ya da TXT] --> parse[Tablo satırları ve metin parçaları]
    parse --> embed[Gömme modeli] --> db[(SQLite)]
    q[Soru] --> count{"Kaç tane? Hepsini listele?"}
    count -->|evet| code[Satırları kod süzer] --> answer[Cevap]
    count -->|hayır| search["Arama: kelimeler (BM25) + gömmeler"]
    db --> search --> chat[Sohbet modeli] --> answer
    db --> code
```

## Çalıştırma

Uygulama bir model sunucusu ister. Yukarıdaki sayılar Ollama ile ölçüldü. Windows'ta (PowerShell):

```powershell
pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
ollama pull gemma3:4b
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:EMBED_MODEL = "qwen3-embedding:0.6b"
$env:CHAT_MODEL = "gemma3:4b"
streamlit run app.py
```

[config.py](localrag/config.py) içindeki varsayılanlar, ilk sürümün yazıldığı Foundry Local içindir:

```powershell
winget install Microsoft.FoundryLocal
foundry model load qwen3-embedding-0.6b
foundry model load qwen2.5-1.5b
foundry server status        # adresi yazdırır
```

Adres ve modeller kenar çubuğundan da değiştirilebilir. *Uydurma örnek dosyaları ekle* düğmesi örnek belgeleri yükler.

## Sınırlamalar

- Ölçüm belgeleri yapay ve küçüktür. Bilinen hataların giderilip giderilmediğini gösterir, uygulamanın senin belgelerindeki başarısını
  göstermez.
- Her sayfada tek bir tablo, tablo olarak okunur. Taranmış sayfalarda metin yoktur, önce OCR gerekir.
- Sayma ve listeleme, tablodaki değerleri birebir yazılınca, tarihlerle ve aylarla çalışır. "Yarın", "en yakın" ya da "40 yaşından
  büyük" gibi sorular reddedilir.
- Diğer sorular üç parçadan cevaplanır. Uzun bir metnin daha fazlasını gerektiren soruya eksik cevap verir.
- Kullanıcı hesabı yoktur. Gerçek hasta verisiyle ağa açma.

## Dosyalar

```
app.py               kullanıcı arayüzü (Streamlit)
localrag/            belge okuma, arama, sayma, kayıt, model bağlantısı
benchmark/           ilk sürüm, sorular, komut metni karşılaştırması, kayıtlı sonuçlar
examples/            yapay belgeler ve onları üreten kod
tests/               modellerin yerine sahtesini kullanan 101 test
```

`python -m benchmark.run` model gerektirmeyen ölçümleri tekrarlar. Diğerleri GitHub'da çalışır: ölçüm için adı `bench/`, komut metni
karşılaştırması için `tuning/` ile başlayan bir dal gönder.

## Hazırlayan

Fatih Aydın, Elektrik-Elektronik Mühendisliği, Dicle Üniversitesi.

Kod: MIT lisansı. Örnek dosyalardaki
bütün kişi ve kurumlar uydurmadır.
