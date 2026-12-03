# Hiding-Information-Using-Audio

## Architektura projektu

```text
Hiding-Information-Using-Audio/
├── README.md
├── requirements.txt
└── AudioStego/
    ├── docs/
    │   └── Research_papers.md
    ├── src/
    │   ├── algorithms/
    │   │   ├── __init__.py
    │   │   ├── alg1_lsb.py
    │   │   ├── alg2_chmap.py
    │   │   ├── alg3_dwt.py
    │   │   ├── alg4_phase.py
    │   │   ├── alg5_stegibiza.py
    │   │   ├── alg6_spectr.py
    │   │   ├── alg6_hybrid.py
    │   │   └── chaotic_maps.py
    │   ├── core/
    │   │   ├── audio_utils.py
    │   │   ├── image_utils.py
    │   │   └── metrics.py
    │   ├── gui/
    │   │   ├── app.py
    │   │   ├── tabs.py
    │   │   └── plotter.py
    │   └── main.py
    ├── assets/
    │   └── przykładowe pliki audio i obrazów
    └── results/
        └── katalog wynikowy dla wygenerowanych plików
```

Uwaga: na ten etap rozwoju projektu moduły algorytmów są używane osobno. 

## Jak używać alg1_lsb.py

Algorytm LSB ukrywa tekst UTF-8 w najmłodszym bicie kolejnych próbek pliku WAV
16-bit PCM. Obsługuje audio mono i wielokanałowe; pojemność zależy od liczby
próbek i kanałów. Uruchamiaj polecenia z katalogu głównego repozytorium.

### 1. Ukrywanie tekstu

```bash
python AudioStego/src/algorithms/alg1_lsb.py embed \
  -c AudioStego/assets/audio/Judas.wav \
  -m "Tajna wiadomość" \
  -o results/judas_lsb.wav
```

Jeśli pominięto `-o`, plik wynikowy zostanie zapisany obok cover jako
`<nazwa>_lsb.wav`.

### 2. Odczytywanie tekstu

```bash
python AudioStego/src/algorithms/alg1_lsb.py extract \
  -s results/judas_lsb.wav
```

Tekst można też zapisać do pliku UTF-8, podając `-o results/message.txt`.
Szczegóły opcji wyświetla `python AudioStego/src/algorithms/alg1_lsb.py --help`.

## Jak używać alg2_chmap.py

### 1. Szyfrowanie obrazu do pliku audio

```bash
python AudioStego/src/algorithms/alg2_chmap.py encrypt \
  -s assets/secret.png \
  -c assets/cover.wav \
  -o assets/cover_encrypted.wav \
  -m hybrid \
  -p 1 \
  -q 1 \
  -i 8 \
  -k "8,8,8,8,8,8,8,8" \
  -a 0.08
```

Jeśli nie podasz `-o` / `--output-path`, program zapisze wynik obok oryginalnego pliku cover z nazwą w formacie:

```text
cover_encrypted.wav
```

dla pliku `cover.wav`.

### 2. Odszyfrowanie obrazu z audio stego

```bash
python AudioStego/src/algorithms/alg2_chmap.py decrypt \
  -s assets/cover_encrypted.wav \
  -o results/recovered.png \
  -m hybrid \
  -p 1 \
  -q 1 \
  -i 8 \
  -k "8,8,8,8,8,8,8,8"
```

### Parametry wspierane przez program

#### Parametry dla trybu `encrypt`

- `-s`, `--secret-image` — ścieżka do obrazu tajnego (PNG/JPG),
- `-c`, `--cover-audio` — ścieżka do pliku cover WAV,
- `-o`, `--output-path` — opcjonalna pełna ścieżka do pliku stego; jeśli pominięte, używane jest `cover_encrypted.wav` w tym samym katalogu co plik cover,
- `-m`, `--map-type` — typ mapy: `arnold`, `baker`, `hybrid`,
- `-p`, `--p` — parametr `p` dla mapy Arnolda,
- `-q`, `--q` — parametr `q` dla mapy Arnolda,
- `-i`, `--iterations` — liczba iteracji mapy chaotycznej,
- `-k`, `--key-vector` — wektor klucza w formacie `"x,x,x,..."` dla Bakera lub hybrydy,
- `-a`, `--alpha` — współczynnik osadzania w sygnale audio.
- `-h`, `--help` — wyświetla pomoc dla trybu `encrypt`.

#### Parametry dla trybu `decrypt`

- `-s`, `--stego-audio` — ścieżka do pliku stego WAV,
- `-o`, `--output-path` — ścieżka do zapisania odzyskanego obrazu,
- `-m`, `--map-type` — typ mapy użytej podczas szyfrowania,
- `-p`, `--p`, `-q`, `--q`, `-i`, `--iterations`, `-k`, `--key-vector` — parametry synchronizujące proces odwracania mapy.
- `-h`, `--help` — wyświetla pomoc dla trybu `decrypt`.

### Obsługiwane typy map

- `arnold` — transformacja Arnolda,
- `baker` — mapa Baker,
- `hybrid` — łączenie Arnold + Baker.

## Jak używać alg3_dwt.py

Algorytm ukrywa obraz w WAV, wykorzystując jednoprzemianowy Haar DWT,
pseudolosową kolejność współczynników szczegółów i RSA-OAEP-SHA256. Najpierw
wygeneruj parę kluczy; klucz prywatny jest niezaszyfrowany, więc przechowuj go
bezpiecznie i nie udostępniaj. Uruchamiaj polecenia z katalogu głównego repozytorium.

### 1. Generowanie kluczy RSA

```bash
python AudioStego/src/algorithms/alg3_dwt.py keygen \
  --private-key results/dwt_private.pem \
  --public-key results/dwt_public.pem
```

### 2. Ukrywanie obrazu

```bash
python AudioStego/src/algorithms/alg3_dwt.py embed \
  -c AudioStego/assets/audio/NoChurchInTheWild.wav \
  -i AudioStego/assets/img/goat.png \
  -k results/dwt_public.pem \
  -o results/dwt_stego.wav \
  --seed 37 \
  --threshold-ratio 0.01
```

Jeśli pominięto `-o`, plik wynikowy zostanie zapisany obok cover jako
`<nazwa>_dwt.wav`.

### 3. Odzyskiwanie obrazu

```bash
python AudioStego/src/algorithms/alg3_dwt.py extract \
  -s results/dwt_stego.wav \
  -k results/dwt_private.pem \
  -o results/dwt_recovered.png \
  --seed 37 \
  --threshold-ratio 0.01
```

Przy ekstrakcji użyj klucza prywatnego z tej samej pary oraz identycznych
wartości `--seed` i `--threshold-ratio` jak przy osadzaniu. Domyślna wartość
progu to `0.01`; dostępne opcje opisują polecenia `keygen --help`, `embed --help`
i `extract --help`. Algorytm wymaga pakietu `cryptography` z `requirements.txt`.

## Jak używać alg4_phase.py

Uruchamiaj polecenia z katalogu głównego repozytorium. Algorytm przyjmuje
pliki WAV w formacie 16-bit PCM, osadza tajne audio w pierwszym kanale pliku
cover i zachowuje pozostałe kanały bez zmian. Tajne audio jest konwertowane
do mono, domyślnie próbkowane do 8000 Hz i kodowane jako 16-bitowe.
Nagłówek jest osadzany w pierwszych segmentach z wystarczającą energią
w wybranych binach; początkowa cisza jest pomijana automatycznie.

### 1. Osadzanie tajnego audio

```bash
python AudioStego/src/algorithms/alg4_phase.py encode --cover AudioStego/assets/audio/NoChurchInTheWild.wav --secret path/to/secret.wav --out results/phase_stego.wav
```

Wskazanie `--secret` zastąp ścieżką do własnego pliku tajnego WAV. Zbyt duży
payload zostanie odrzucony z informacją o brakującej pojemności. Można
zmniejszyć go przez obniżenie szybkości próbkowania lub głębi bitowej, np.:

```bash
python AudioStego/src/algorithms/alg4_phase.py encode --cover AudioStego/assets/audio/NoChurchInTheWild.wav --secret path/to/secret.wav --out results/phase_stego.wav --secret-rate 4000 --secret-bits 8
```

### 2. Odzyskiwanie tajnego audio

```bash
python AudioStego/src/algorithms/alg4_phase.py extract --stego results/phase_stego.wav --out results/phase_recovered.wav
```

### Parametry

- `--cover`, `--secret`, `--out` — plik cover, tajne audio i plik wyjściowy dla `encode`.
- `--stego`, `--out` — plik stego i plik wyjściowy dla `extract`.
- `--secret-rate` — docelowa częstotliwość próbkowania tajnego audio (domyślnie `8000` Hz).
- `--secret-bits` — głębia bitowa tajnego audio po przygotowaniu: `8` albo `16` (domyślnie `16`).
- `--segment-size`, `--bins`, `--bits-per-bin`, `--start-bin`, `--bin-stride` — parametry osadzania (domyślnie `2048`, `4`, `2`, `1`, `1`).
- `--repetition` — powtórzenie każdego bitu dla korekcji błędów; tę samą wartość trzeba podać przy osadzaniu i ekstrakcji (domyślnie `1`). Zwiększa odporność, ale zmniejsza pojemność.
- `--password` — opcjonalne hasło, które musi być takie samo podczas ekstrakcji. Ta wersja jedynie zaciemnia nagłówek przez XOR; nie zapewnia bezpiecznego szyfrowania.
- `--help` — wyświetla dostępne polecenia i opcje.

Przykłady powyżej nie używają hasła ani korekcji powtórzeniowej. Pełną listę
opcji można też zobaczyć poleceniami
`python AudioStego/src/algorithms/alg4_phase.py encode --help` i
`python AudioStego/src/algorithms/alg4_phase.py extract --help`.

## Jak używać alg5_stegibiza.py

Algorytm koduje tekst w alfabet Morse'a i ukrywa symbole przez skracanie lub
wydłużanie kolejnych fragmentów audio. Przy ekstrakcji z rzeczywistych utworów
podaj ten sam, niezmieniony plik cover (`-c`): naturalne transjenty i zmiany
rytmu nie pozwalają wiarygodnie odtworzyć granic fragmentów wyłącznie na
podstawie BPM. Podaj też te same wartości BPM, `delta-bpm` i `phi`, co przy
osadzaniu, oraz liczbę symboli strumienia StegIbiza. Jeżeli plik stego nazywa
się `<cover>_stegibiza.wav` i leży obok pliku cover, oryginał zostanie wykryty
automatycznie; w pozostałych przypadkach podaj go przez `-c`.

```bash
python AudioStego/src/algorithms/alg5_stegibiza.py embed \
  -c assets/cover.wav \
  -m "steganography is a dancer!" \
  -o assets/cover_stegibiza.wav \
  --bpm 128 \
  --delta-bpm 1 \
  --phi 1
```

Jeśli pominięto `-o`, wynik zostanie zapisany obok pliku cover jako
`<nazwa>_stegibiza.wav`. Liczbę symboli potrzebną do ekstrakcji można wyliczyć
w Pythonie po zaimportowaniu `StegIbiza`:

```python
from AudioStego.src.algorithms.alg5_stegibiza import StegIbiza

num_symbols = len(StegIbiza.text_to_stegibiza_stream("steganography is a dancer!"))
```

```bash
python AudioStego/src/algorithms/alg5_stegibiza.py extract \
  -s assets/cover_stegibiza.wav \
  -c assets/cover.wav \
  -n 88 \
  --bpm 128 \
  --delta-bpm 1 \
  --phi 1
```

## Jak używać alg6_spectr.py (SpectroArt)

SpectroArt zamienia tekst lub logo na bitmapę i dodaje energię tylko w pikselach
obrazu, w paśmie 16–19 kHz spektrogramu STFT. Faza pozostaje niezmieniona.
Domyślnie algorytm używa okna 2048 próbek, nakładania 1536 próbek i zapisuje WAV
float32. Zalecany jest nieskompresowany plik WAV o częstotliwości próbkowania
44,1 kHz lub wyższej. Dla krótkich nagrań albo innego pasma zmień odpowiednio
parametry STFT i częstotliwości.

### 1. Ukrywanie tekstu i zapis podglądu spektrogramu

```bash
python AudioStego/src/algorithms/alg6_spectr.py embed \
  -c AudioStego/assets/audio/NoChurchInTheWild.wav \
  -m "AGH 2026" \
  -o results/spectroart.wav \
  --spectrogram-output results/spectroart.png
```

Wynikowy PNG przedstawia pasmo 16–19 kHz, z czasem na osi poziomej i wyższymi
częstotliwościami u góry. Obraz można też wygenerować osobno:

```bash
python AudioStego/src/algorithms/alg6_spectr.py spectrogram \
  -a results/spectroart.wav \
  -o results/spectroart.png
```

Można zamiast tekstu wtopić monochromatyczne logo, podając `-i logo.png`
zamiast `-m "AGH 2026"`. Tekst o niestandardowych znakach może wymagać czcionki
TrueType, którą wskazuje się opcją `--font path/to/font.ttf`. Jeśli pominięto
`-o`, plik audio otrzyma nazwę `<nazwa>_spectroart.wav` obok pliku cover.

### 2. Automatyczne wyodrębnienie maski

```bash
python AudioStego/src/algorithms/alg6_spectr.py extract \
  -s results/spectroart.wav \
  -c AudioStego/assets/audio/NoChurchInTheWild.wav \
  -o results/spectroart_recovered.png
```

Podanie oryginalnego pliku przez `-c` pozwala porównać spektrogramy i daje
czytelniejszą maskę. Bez cover algorytm używa progowania amplitudy, więc
naturalna energia wysokich częstotliwości może też pojawić się na obrazie.
Parametry `--frequency-min`, `--frequency-max`, `--nperseg` i `--noverlap`
muszą być takie same przy osadzaniu, podglądzie i ekstrakcji. Siłę osadzania
zmienia `--strength-ratio` (domyślnie `0.01`); dla ekstrakcji z cover próg
ustawia `--threshold-ratio` (domyślnie `0.005`). Maskę PNG można otworzyć w
dowolnej przeglądarce obrazów; polecenia `embed --help`, `extract --help` i
`spectrogram --help` pokazują pełną listę opcji.

## Obsługiwane rozszerzenia plików

### Obrazy wejściowe

- `*.png`, `*.jpg`, `*.jpeg`, `*.bmp`, `*.tif`, `*.tiff` — obrazy tajne wczytywane przez Pillow, rozszerzane i konwertowane do skali szarości.

### Audio wejściowe i wyjściowe

- `*.wav` — jedyny wspierany format pliku cover/stego w tej wersji projektu. Algorytm LSB wymaga 16-bit PCM; DWT i SpectroArt zapisują plik stego jako WAV float32. Pozostałe algorytmy mogą mieć własne ograniczenia formatu.
- `*.wav` jest również używany jako format wyjściowy dla pliku stego generowanego przez `alg2_chmap.py`.

### Obraz wyjściowy odzyskany

- Zalecany format wyjściowy to `*.png`, ponieważ odzyskany obraz jest zapisywany w skali szarości.
- W praktyce Pillow obsługuje wyżej wymienione formaty, ale `PNG` jest rekomendowanym wyborem dla tej implementacji.

## Dodatkowe informacje

`main.py` jest obecnie plikiem pustym / placeholderem. W przyszłości będzie mogło pojawić się osobne wejście CLI, ale na ten etap projekt powinien być uruchamiany bezpośrednio z modułów algorytmów.

## Wymagania

```bash
pip install -r requirements.txt
```
