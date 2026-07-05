# Visual Pipeline

Bu proje artik iki parca calisir: transkript bolme ve prompt uretme Gemini API ile, gorsel/video uretimi fal.ai ile yapilir.

ComfyUI dosyalari opsiyonel olarak duruyor ama ana akista gerekli degil.

## 1. Kurulum

Proje kokunden:

```powershell
visual-pipeline\scripts\setup_google_pipeline.ps1
```

Bu komut:

- `google-genai`, `pillow`, `requests` paketlerini kurar.
- `fal-client`, `langgraph`, `langchain-core` paketlerini kurar.
- `visual-pipeline\.env` dosyasini olusturur.
- 60 sahnelik prompt manifestini tekrar uretir.

Sonra `visual-pipeline\.env` dosyasini ac ve API key'i gir:

```env
GEMINI_API_KEY=buraya_google_api_key
FAL_AI_API_KEY=buraya_fal_api_key
```

API key: https://aistudio.google.com/app/apikey

Kurulumu kontrol etmek icin:

```powershell
python visual-pipeline\scripts\check_google_pipeline.py
```

## 2. Promptlari Sahnelere Ayirma

Kaynak dosya:

`nvidia-story/arcana-nvidia-gorsel-video-promptlari.txt`

Manifestleri yeniden uretmek icin:

```powershell
python visual-pipeline\scripts\extract_scene_prompts.py
```

Ciktilar:

- `visual-pipeline/scenes/nvidia-scenes.json`
- `visual-pipeline/scenes/nvidia-scenes.csv`
- `visual-pipeline/scenes/image-prompts/`
- `visual-pipeline/scenes/video-prompts/`

## Streamlit Kontrol Paneli

Kurulumdan sonra:

```powershell
visual-pipeline\scripts\start_streamlit.ps1
```

Tarayicida:

```text
http://127.0.0.1:8501
```

Panelde sunlari gorebilirsin:

- Transkript yukleyip/yapistirip LangGraph + Gemini ile yeni sahne manifesti uretme
- 60 sahnenin tablo hali
- Sahne bazli narration cue
- Sahne bazli image prompt
- Sahne bazli video prompt
- Prompt txt dosyalarinin dizinleri
- fal.ai image output klasoru
- fal.ai video output klasoru
- Secili sahne veya aralik icin calistirilacak komut
- fal.ai gorsel modeli olan `fal-ai/flux/schnell`
- fal.ai ucuz text-to-video modeli olan `fal-ai/wan-25-preview/text-to-video`
- Mevcut dosyalari transkript bazli isimlere ceviren `Rename media outputs` butonu

### Transkript Otomasyonu

Panelin ustundeki `Transcript Automation` alaninda:

1. `.txt`, `.md`, `.srt` veya `.vtt` transkript yukle ya da metni yapistir.
2. `Story title`, `Output format`, `Target seconds per scene`, `Max scenes` ve `Master visual prompt / style` alanlarini ayarla.
   `Long-form video (16:9)` icin sahne siniri en fazla 80'dir; `Max scenes` bos/0 birakilsa bile uzun format otomatik 80 sahneye kadar kirpilir.
   Mekanlarin, isigin, renk paletinin ve prop'larin sahneden sahneye kopmamasi icin `Environment consistency notes` alanina sabit ortam tarifleri yazabilirsin; bos birakilirsa sistem transcript ve master prompt'tan otomatik ortam referansi cikarir.
   Karakterlerin sahneden sahneye degismemesi icin `Character consistency notes` alanina sabit karakter tarifleri yazabilirsin; bos birakilirsa sistem transcript'ten otomatik karakter referansi cikarmaya calisir.
3. `Build scene prompts from transcript` butonuna bas.

Transcript uzunlugu icin pratik hedefler:

- Long-form 16:9 videolar: 10.000-15.000 karakter.
- Shorts/Reels/TikTok 9:16 videolar: yaklasik 500 karakter.

Streamlit bu araliklari karakter sayaciyla gosterir; araligin disina cikarsan
uyari verir ama isteresen yine de devam etmene izin verir.

Bu islem:

- Transkripti sahnelere/parcalara boler.
- Gemini ile her sahne icin `image_prompt` ve `video_prompt` uretir.
- Sahneler batch batch uretildikce Streamlit'teki `Scenes` tablosunda ara sonuclari gosterir; tum manifestin bitmesini beklemek gerekmez.
- Her `image_prompt` ve `video_prompt` basina sahnede gorunen karakterlerin sabit gorunum bilgisini ekler.
- Her `image_prompt` ve `video_prompt` basina master visual prompt, tekrar eden ortamlar, prop/renk/isik/palet surekliligi bilgisini ekler.
- `Long-form video (16:9)` secilirse yatay, `Shorts/Reels/TikTok (9:16)` secilirse dikey promptlar uretir.
- Her transkript icin yeni bir proje klasoru acar.
- Manifesti ve prompt txt dosyalarini o projenin `scenes/` klasorune yazar.
- Gorselleri `images/`, videolari `videos/` klasorune kaydeder.

Ornek proje yapisi:

```text
visual-pipeline/projects/
  20260613-154200_my-story/
    transcript/source-transcript.txt
    scenes/nvidia-scenes.json
    scenes/image-prompts/
    scenes/video-prompts/
    images/
    videos/
```

Kredi/kota biterse `Use local draft prompts if Gemini quota fails` acikken sistem durmaz; yerel taslak promptlarla manifest uretir. Bu taslaklar daha basittir, ama pipeline'i test etmek ve dosya akisini surdurmek icin kullanislidir.

`Generate images after prompt manifest` isaretlenirse manifest uretildikten sonra fal.ai `fal-ai/flux/schnell` ile sahne gorselleri otomatik uretilmeye baslar.

Komut satirindan ayni islem:

```powershell
python visual-pipeline\scripts\transcript_to_scene_prompts.py --transcript visual-pipeline\transcripts\my-transcript.txt --story-title "My Story" --target-seconds 8 --frame-aspect-ratio 16:9 --max-scenes 80 --fallback-on-error --character-reference "Milo: tiny cat, big round glasses, neat blue sweater, red backpack. Luna: sweet girl cat, pink dress, little bow." --environment-reference "Cozy school world, same classroom/cafeteria/school gate layout, warm pastel palette, soft golden sunlight, consistent props and weather."
```

### Streamlit'te kota dostu uretim

Panelin sol tarafindaki `Quota Safe Mode` ayarlari:

- `Output format`: Long-form icin `16:9`, shorts/reels/tiktok icin `9:16` varsayilanini secer.
- `Delay between API calls`: 20-30 saniye onerilir.
- `Retry count`: 2 veya 3 yeterli.
- `Retry wait`: 60-120 saniye onerilir.
- `Stop on quota/rate-limit error`: acik kalsin. Kota hatasi gelirse panel durur, bosuna istek yakmaz.
- `Skip existing images`: acik kalsin. Daha once uretilen sahneleri tekrar uretmez.

Tum sahneleri daha guvenli uretmek icin:

1. `Start scene`: 1
2. `End scene`: 60
3. `Batch copies`: 1
4. `Delay between API calls`: 20 veya 30
5. `Stop on quota/rate-limit error`: acik
6. `Skip existing images`: acik
7. `Generate image batch`

Kota daha dusukse 60 sahneyi tek sefer yerine parca parca calistir:

- 1-10
- 11-20
- 21-30
- 31-40
- 41-50
- 51-60

## 3. fal.ai ile Gorsel Uretme

Tek sahne:

```powershell
python visual-pipeline\scripts\generate_fal_images.py --scene 1
```

Ilk 5 sahne:

```powershell
python visual-pipeline\scripts\generate_fal_images.py --start 1 --end 5
```

Her sahne icin 3 varyasyon:

```powershell
python visual-pipeline\scripts\generate_fal_images.py --start 1 --end 5 --copies 3
```

Varsayilan model:

```text
fal-ai/flux/schnell
```

fal.ai tarafinda panelde secilebilir gorsel modeli:

- `fal-ai/flux/schnell`

2026-06-13 kontroluyle fal.ai FLUX Schnell sayfasinda fiyat `$0.003 / megapixel` olarak gorunuyor. Fiyatlar degisebilir, resmi sayfadan kontrol et:

https://fal.ai/models/fal-ai/flux/schnell

Uretilen gorseller:

Yeni transkript yuklendiğinde Streamlit bunu aktif proje klasorune kaydeder:

`visual-pipeline/projects/{proje_adi}/images/`

Gorseller proje icindeki tek `images` klasorunde tutulur ve sahne numarasi + transkript karsiligi ile baslar. fal.ai sonucuna gore uzanti `.png`, `.jpg` veya `.webp` olabilir:

```text
visual-pipeline/projects/20260613-154200_my-story/images/
  01_there-is-a-company-that-every-country-suddenly-needs_attempt_01_01.png
  02_not-because-it-owns-oil-not-because-it-controls-a-social-network_attempt_01_01.png
  03_they-are-the-engines-behind-chatbots-data-centers-robotics-and-drug-discovery_attempt_01_01.jpg
```

Mevcut ciktilari bu isim formatina cevirmek icin:

```powershell
python visual-pipeline\scripts\rename_media_outputs.py
```

## 4. fal.ai ile Video Uretme

fal.ai video modelleri pahali olabilecegi icin sadece kritik sahnelerde kullan:

```powershell
python visual-pipeline\scripts\generate_fal_videos.py --scene 1
```

Varsayilan video ayarlari:

- Model: `fal-ai/wan-25-preview/text-to-video`
- Aspect ratio: `16:9`
- Duration: `5` saniye
- Resolution: `480p`
- Audio: kapali

Uretilen videolar tek klasorde tutulur ve transkript bazli isimlendirilir:

```text
visual-pipeline/projects/20260613-154200_my-story/videos/
  01_there-is-a-company-that-every-country-suddenly-needs.mp4
  02_not-because-it-owns-oil-not-because-it-controls-a-social-network.mp4
```

Streamlit panelinde `Generate video for selected scene` ile tek sahne, `Generate video batch` ile aralik uretilebilir.

2026-06-13 kontroluyle fal.ai Wan 2.5 sayfasinda text-to-video icin fiyatlar soyle gorunuyor:

- `480p`: `$0.05 / sec`
- `720p`: `$0.10 / sec`
- `1080p`: `$0.15 / sec`

Wan 2.5 sadece `5` veya `10` saniyelik video uretir. Fiyatlar degisebilir:

https://fal.ai/models/fal-ai/wan-25-preview/text-to-video

Onerilen video sahneleri:

```text
1, 4, 6, 7, 18, 30, 38, 40, 44, 45, 47, 58, 59
```

Ornek:

```powershell
python visual-pipeline\scripts\generate_fal_videos.py --scene 1 --scene 4 --scene 6
```

Uretilen videolar:

`visual-pipeline/projects/{proje_adi}/videos/`

## 4.5. Local Chatterbox ile Voice-over Uretimi

Ana seslendirme akisi artik local Chatterbox Turbo'dur. ElevenLabs veya hazir
MP3 upload akisi yedek olarak durur, ama yeni videolarda varsayilan ses kaynagi
Streamlit panelinde `Chatterbox Turbo` olarak acilir. Ilk kurulum ve ilk model
indirmesi biraz agir olabilir:

```powershell
visual-pipeline\scripts\setup_local_voice.ps1
```

Elle kurmak istersen:

```powershell
python -m pip install --target visual-pipeline\.vendor chatterbox-tts
```

Windows'ta Perth watermark backend'i `pkg_resources` veya `onnxruntime` hatasi
verirse:

```powershell
python -m pip install --target visual-pipeline\.vendor onnxruntime "setuptools<81"
```

Streamlit `.venv` icinden calisirken `Could not import module 'LlamaModel'`
veya `torchvision::nms does not exist` hatasi gorursen, `.vendor` icindeki
Torch surumuyle uyumlu torchvision'u ekle:

```powershell
python -m pip install --target visual-pipeline\.vendor --no-deps torchvision==0.21.0
```

Aktif proje transcript'inden WAV uretmek icin:

```powershell
python visual-pipeline\scripts\generate_chatterbox_voice.py --engine turbo --device auto
```

Belirli bir proje ve referans ses klibiyle voice clone icin:

```powershell
python visual-pipeline\scripts\generate_chatterbox_voice.py --project visual-pipeline\projects\PROJE_KLASORU --engine turbo --audio-prompt voice-reference.wav --out visual-pipeline\projects\PROJE_KLASORU\voices\chatterbox_voice.wav
```

Kadin/erkek veya farkli anlatim tonu secimi Chatterbox'ta hazir ses listesinden
degil, referans ses klibinden gelir. Tekrar kullanacagin 5-15 saniyelik temiz
referans klipleri `visual-pipeline\voice-references\` klasorune koyarsan
Streamlit'teki `Reference voice` alaninda preset olarak secilebilir. Projeye
ozel referanslar `projects\PROJE_KLASORU\voices\references\` altindan da okunur.

Chatterbox Turbo English icin paralinguistic tag destekler. Transcript'e manuel
olarak `[laugh]`, `[chuckle]`, `[sigh]`, `[gasp]`, `[cough]` gibi tagler
ekleyebilirsin. Daha kontrollu sonuc icin varsayilan tag pass kapali gelir.
Hafif otomatik ekleme istersen:

```powershell
python visual-pipeline\scripts\generate_chatterbox_voice.py --engine turbo --tag-pass light
```

Script uzun transcriptleri kisa bloklara boler, aralara kisa bosluk koyar ve
sonucu `voices/` klasorune WAV olarak yazar. Streamlit'teki final render paneli
local Chatterbox dosyalarini once gosterir; komut satirinda `--audio` verilmezse
final composer da once en yeni Chatterbox/local WAV dosyasini secer.

## 4.6. Ses + 60 Gorselden Final Video

Eger `voices/` klasorune hazir voice-over MP3 eklediysen ve `images/` klasorunde 60 sahne gorseli varsa, editor'de tek tek dizmek yerine final videoyu otomatik birlestirebilirsin:

```powershell
python visual-pipeline\scripts\compose_image_audio_video.py --overwrite
```

Bu komut `visual-pipeline/projects/active_project.txt` icindeki aktif projeyi kullanir. Baska bir projeyi elle secmek icin:

```powershell
python visual-pipeline\scripts\compose_image_audio_video.py --project visual-pipeline\projects\PROJE_KLASORU --overwrite
```

Bu komut:

- `scenes/nvidia-scenes.json` icindeki 60 sahneyi okur.
- `images/` klasorunde her sahne icin `01_..._attempt_01_01.png` benzeri gorseli bulur.
- `voices/` klasorundeki ilk ses dosyasini kullanir.
- Sahne timecode surelerini sesin toplam uzunluguna orantili yayar.
- Varsayilan olarak Ken Burns hareketi ekler: zoom-in, zoom-out, saga/sola/yukari/asagi pan ve capraz drift.
- Once gorseli ekrani tamamen dolduracak sekilde scale/crop eder; pan/zoom sirasinda siyah/beyaz bosluk gostermez.
- Istersen `youtube-mascot/` klasorundeki seffaf PNG maskotu on plana bindirir.
- Maskot klasoru verilirse sahne metnine gore `Happy-Welcoming`, `thinking`, `find-idea`, `shocked` ve `laughing` pozlari otomatik degisir.
- Maskota da hafif Ken Burns benzeri zoom/salinim hareketi uygulanir.
- `videos/final_image_audio.mp4` ciktisini uretir.
- Kontrol icin `videos/final_image_audio_timeline.csv` ve `videos/final_image_audio.concat.txt` yazar.

Duz, hareketsiz eski stil render istersen:

```powershell
python visual-pipeline\scripts\compose_image_audio_video.py --motion none --overwrite
```

Sistemde `ffmpeg` yoksa once sunu kur:

```powershell
python -m pip install --target visual-pipeline\.vendor imageio-ffmpeg
```

Dikey Shorts/Reels/TikTok icin:

```powershell
python visual-pipeline\scripts\compose_image_audio_video.py --size 9:16 --overwrite
```

Maskot anlatimli final render icin:

```powershell
python visual-pipeline\scripts\compose_image_audio_video.py --size 9:16 --mascot-dir visual-pipeline\youtube-mascot --overwrite
```

Tek bir maskot pozu kullanmak istersen:

```powershell
python visual-pipeline\scripts\compose_image_audio_video.py --mascot visual-pipeline\youtube-mascot\thinking.png --mascot-position bottom-right --overwrite
```

## 5. Tavsiye Edilen Uretim Akisi

1. Tum sahneler icin once fal.ai image uret:

```powershell
python visual-pipeline\scripts\generate_fal_images.py --start 1 --end 60 --copies 2
```

2. En iyi gorselleri sec.
3. Ilk 30 saniye, Blackwell, H100, Sovereign AI ve final callback sahnelerini fal.ai video ile yap.
4. Diger gorselleri editor'de yavas zoom/pan/parallax ile canlandir.

## 6. Dry Run

API harcamadan hangi promptlarin gidecegini gormek icin:

```powershell
python visual-pipeline\scripts\generate_fal_images.py --start 1 --end 3 --dry-run
python visual-pipeline\scripts\generate_fal_videos.py --scene 1 --dry-run
```

## 7. Notlar

- Google tarafinda tum generated image ciktilarina SynthID watermark uygulanir.
- Promptlarda logo ve exact likeness kullanmiyoruz; bu daha guvenli ve belgesel stiline daha uygun.
- Gercek Jensen Huang, NVIDIA urunleri veya GTC goruntuleri icin lisansli/official kaynak kullanmak daha dogru olur.

## 8. Kota / Billing Hatasi

Su hata API key'in okundugunu ama projenin image generation kotasinin olmadigini gosterir:

```text
429 RESOURCE_EXHAUSTED
Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests
limit: 0
```

Yapilacaklar:

1. AI Studio rate limit sayfasina git: https://aistudio.google.com/rate-limit
2. API key'in bagli oldugu project'i kontrol et.
3. Google Cloud Console'da ayni project icin billing hesabini bagla.
4. Google kredilerin varsa kredinin bu billing account/project icin aktif oldugundan emin ol.
5. Gerekirse yeni bir billed project olusturup API key'i o project'ten tekrar uret.

Google rate limit dokumani:

https://ai.google.dev/gemini-api/docs/rate-limits
