# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 7 — Projekt generacyjny, część 2: budowa i uczenie Char-RNN
**Autor / grupa:** Oskar Pietrzak / Gl.03
**Data:** 09.12.2026

## 1. Cel ćwiczenia

Wytrenowanie modelu przewidującego następny znak (Char-RNN: Embedding → GRU/LSTM → Linear) na korpusie tekstowym, porównanie co najmniej dwóch wariantów architektury w krótkim pilotażu o jednakowych warunkach, dłuższy trening wybranego wariantu z walidacją i zapisem najlepszego checkpointu (`best`), końcowa ocena na zbiorze testowym oraz przygotowanie checkpointu (wagi + konfiguracja + słownik) do generowania tekstu na laboratorium 8.

## 2. Metoda i implementacja

**Narzędzia:** Python, PyTorch, NumPy, pandas, matplotlib; Google Colab.

**Dane.** Materiałów z laboratorium 6 nie miałem do dyspozycji, dlatego potok danych zbudowałem od nowa w tej samej strukturze (korpus → oczyszczenie → słownik → podział → okna z przesunięciem o 1):

- korpus: „Pan Tadeusz” A. Mickiewicza (domena publiczna, Wolne Lektury, plik TXT); usunięto stopkę licencyjną, ujednolicono białe znaki, odrzucono znaki występujące rzadziej niż 20 razy; po oczyszczeniu **441 255 znaków**,
- słownik: wszystkie znaki oczyszczonego korpusu, **V = 74**, `stoi` / `itos` w kolejności alfabetycznej,
- podział ciągły: 80% trening / 10% walidacja / 10% test = **353 004 / 44 125 / 44 126 znaków**,
- okna treningowe: wszystkie okna długości `SEKW` z krokiem 1 (352 904 okna), tasowane; okna walidacyjne i testowe: rozłączne (krok = `SEKW`; po 441 okien), przez co ostatni batch jest krótszy.

**SEKW = 100.** Wartość wybrana jako kompromis: jeden wers (13-zgłoskowiec) ma ok. 50–60 znaków, więc okno obejmuje około dwóch wersów kontekstu, a jednocześnie koszt jednej aktualizacji (liczba pozycji `B × T`) pozostaje umiarkowany. Dłuższe okno daje więcej pozycji na aktualizację, ale propagacja wsteczna w czasie jest dłuższa i droższa. (Porównania SEKW z lab. 6 nie przeprowadzałem — to wybór uzasadniony, nie zmierzony.)

**Model.** `CharRNN`: `nn.Embedding(V, 64)` → `nn.GRU`/`nn.LSTM` (`hidden = 256`, `batch_first=True`, dropout 0,2 między warstwami przy 2 warstwach) → `nn.Linear(256, V)`. Trening z teacher forcing, stan początkowy `h=None` dla każdego okna.

**Strata i PPL.** `CrossEntropyLoss` na logitach `[B·T, V]`. Średnia strata dla treningu i walidacji jest ważona liczbą celów (`strata × yb.numel()`, suma / liczba wszystkich pozycji), więc krótszy ostatni batch nie zniekształca wyniku. `PPL = exp(średnia strata)`. Walidacja: `model.eval()` + `torch.no_grad()`. Strata treningowa na wykresie to średnia ze wszystkich kroków od poprzedniej walidacji (liczona w trybie `train`, z dropoutem).

```python
opt.zero_grad()
logits, _ = model(xb)
strata = kryterium(logits.reshape(-1, V), yb.reshape(-1))
strata.backward()
nn.utils.clip_grad_norm_(model.parameters(), CLIP)
opt.step()
```

**Konfiguracja.**

| Parametr | Wartość |
|---|---|
| SEKW | 100 |
| Rozmiar partii | 128 |
| Optymalizator | Adam, lr = 3e-3, bez harmonogramu |
| Przycinanie gradientu | norma 5,0 |
| Embedding / stan ukryty | 64 / 256 |
| Dropout | 0,2 (tylko modele 2-warstwowe) |
| Ziarno | 42 (modele, tasowanie) |
| Urządzenie | ⟨nazwa GPU/CPU z Colaba⟩ |

## 3. Wyniki

### 3.1 Pilotaż

Porównane warianty: **GRU 1 warstwa**, **LSTM 1 warstwa**, **GRU 2 warstwy** (zmieniany element: typ komórki / liczba warstw). Każdy wariant dostał te same pełne batche w tej samej kolejności (osobny `torch.Generator` z ziarnem 42, `drop_last=True`), te same dane walidacyjne, batch, optymalizator i urządzenie. Czas liczony tylko dla kroków treningowych (z `cuda.synchronize`), bez walidacji.

Limit aktualizacji dobrany z pomiaru: najwolniejszy wariant (GRU-2) potrzebował w próbnym biegu 51,4 ms na aktualizację, co przy celu ok. 120 s na wariant daje ok. 2330 kroków; po zaokrągleniu w dół do wielokrotności 400 limit wynosi **2000 aktualizacji**. Walidacja co 500 kroków — 4 wspólne pomiary (po 500, 1000, 1500 i 2000 kroków, w tym w połowie i na końcu pilotażu).

| Wariant | Parametry | PPL@500 | PPL@1000 | PPL@1500 | PPL@2000 | Czas [s] |
|---|---|---|---|---|---|---|
| GRU-1 | 271 050 | 6,150 | 6,481 | 7,093 | 7,582 | 42,6 |
| LSTM-1 | 353 482 | 6,548 | 6,149 | 6,341 | 6,848 | 45,4 |
| GRU-2 | 665 802 | **5,816** | **6,007** | **6,248** | **6,479** | 91,9 |

Reguła wyboru zakodowana w notatniku: wybierany jest wariant z najniższą końcową PPL walidacyjną; jeśli inny wariant mieści się w 2% tej wartości, wygrywa szybszy. **Wybrany wariant: GRU-2** (dwuwarstwowy GRU).

Uzasadnienie: GRU-2 miał najniższą walidacyjną PPL w każdym z czterech pomiarów, więc jego przewaga nie zależy od momentu porównania. Na końcu pilotażu jest lepszy o 5,4% od LSTM-1 (6,479 vs 6,848) i o 14,6% od GRU-1 (6,479 vs 7,582), czyli poza tolerancją 2%, przy której rozstrzygałby krótszy czas. Koszt: ok. 2× więcej czasu (91,9 s wobec 42,6–45,4 s) i ok. 1,9× więcej parametrów niż LSTM-1. Warto też zauważyć, że w pilotażu PPL walidacyjna rosła w kolejnych pomiarach u GRU-1 i GRU-2 (a u LSTM-1 po minimum w 1000. kroku), tzn. już po 500 krokach modele zaczynały się przeuczać; wolniej robił to LSTM-1.

### 3.2 Trening wybranego wariantu i test

Budżet: 8000 aktualizacji (czas treningu 370 s), walidacja co 200 kroków (40 pomiarów). `best` zapisywany przy każdej nowej najniższej stracie walidacyjnej, `last` (wraz ze stanem optymalizatora) przy każdej walidacji.

![Krzywe uczenia](krzywe_uczenia.png)

*Rys. 1. Strata treningowa i walidacyjna; czerwony punkt — checkpoint `best` (krok 600).*

Wybrane punkty przebiegu:

| Krok | Strata treningowa | Strata walidacyjna | PPL walidacyjna |
|---|---|---|---|
| 200 | 2,2363 | 1,8900 | 6,620 |
| 400 | 1,6968 | 1,7741 | 5,895 |
| **600 (best)** | 1,5624 | **1,7597** | **5,811** |
| 1000 | 1,4332 | 1,7911 | 5,996 |
| 2000 | 1,3307 | 1,8626 | 6,440 |
| 4000 | 1,2595 | 1,9240 | 6,848 |
| 8000 | 1,2103 | 1,9693 | 7,166 |

Wyniki końcowe (checkpoint `best`, krok 600):

| Model | Strata | PPL |
|---|---|---|
| Losowy (jednostajny), V = 74 | 4,3041 | 74,00 |
| Unigramowy (częstości z treningu) | 3,3983 | 29,91 |
| Char-RNN GRU-2 `best` — walidacja | 1,7597 | 5,81 |
| Char-RNN GRU-2 `best` — **test** | **1,7386** | **5,69** |

### 3.3 Sprawdzenie checkpointu

Checkpoint `char_rnn_best.pt` zawiera: `model` (state_dict), `config` (typ, layers, emb, hidden, dropout, sekw, batch, lr, clip, seed, vocab, wariant), `stoi`, `itos`, `krok`, `val_loss`. Model odtworzono wyłącznie z zawartości pliku (po usunięciu obiektów treningowych) i wygenerowano kontynuację (T = 0,8, ziarno 0). Odtworzona konfiguracja: `{'typ': 'GRU', 'layers': 2, 'emb': 64, 'hidden': 256, 'dropout': 0.2, 'sekw': 100, 'batch': 128, 'lr': 0.003, 'clip': 5.0, 'seed': 42, 'vocab': 74, 'wariant': 'GRU-2'}`.

- początek: `Pan Tadeusz szedł przez las. `
- kontynuacja:

```
Stał skórę zwycięstwo złoty,
Widząc kieliska kręcąc, co za ci za mac przeciwał powiada,
Pokoju mówić się jednego zapał wielkie gładka się byli osobić,
A cóż by ten z Hrabiej przeciw drogi poławują.
Pr
```

## 4. Analiza i interpretacja

- **Pilotaż.** Wszystkie trzy warianty osiągnęły minimum walidacyjne wcześnie (GRU-1 i GRU-2 najniższą PPL miały już w pierwszym pomiarze, po 500 krokach, LSTM-1 w drugim, po 1000), a potem PPL rosła. Końcowa PPL po 2000 krokach mierzy więc częściowo szybkość przeuczania, nie tylko tempo uczenia. Mimo to ranking GRU-2 < LSTM-1 < GRU-1 po 2000 krokach, a przy 500 krokach GRU-2 < GRU-1 < LSTM-1, zawsze z GRU-2 na czele. LSTM-1 przeucza się wolniej od GRU-1 (wzrost PPL z 6,149 do 6,848 wobec 6,150 → 7,582); przyczyn tej różnicy nie badałem oddzielnie.
- **Krzywe.** Strata walidacyjna spada do kroku 600 (1,7597), po czym rośnie monotonicznie (1,9693 w kroku 8000), a strata treningowa dalej spada (1,5624 → 1,2103). To klasyczne przeuczenie: model, mający 665 802 parametrów przy 353 004 znakach treningowych, zaczyna zapamiętywać korpus. Do kroku 600 model zobaczył każdą pozycję tekstu ok. 22 razy (600·128·100 / 353 004), choć okna się nakładają. Przerwa między stratą treningową a walidacyjną w punkcie `best` wynosi ok. 0,20, a w kroku 8000 już ok. 0,76. Strata treningowa jest liczona z dropoutem i uśredniana w trakcie uczenia, więc po wyłączeniu dropoutu byłaby nieco niższa. Gdyby model trenowano „do końca”, otrzymany model miałby PPL 7,17 zamiast 5,81, czyli ok. 23% gorszą — wybór `best` jest tu istotny. Minimum leży między krokami 400 a 800 (rozdzielczość walidacji to 200 kroków).
- **Test.** PPL testowa (5,69) jest nieco niższa od walidacyjnej (5,81). Podział jest ciągły (koniec poematu trafia do testu, środek do walidacji), więc zbiory różnią się treścią i stylem; różnica ok. 2% nie świadczy o przecieku danych, tylko o tym, że ten fragment tekstu jest dla modelu trochę łatwiejszy. Wynik jest wyraźnie lepszy od baseline'u losowego (PPL 74) i unigramowego (29,9): model uczy się zależności kontekstowych, nie samych częstości znaków. PPL 5,7 oznacza, że model jest średnio „tak niepewny, jakby wybierał między ok. 6 równie prawdopodobnymi znakami”.
- **Próbka.** Wygenerowany tekst zachowuje strukturę wersowaną (znaki nowej linii, wielkie litery na początku wersów, przecinki i kropki na końcach), używa wielu prawdziwych polskich wyrazów i form fleksyjnych („kieliska”, „zwycięstwo”, „powiada”), ale składnia i sens są zaburzone, a pojawiają się też neologizmy („przeciwał”, „poławują”, „osobić”). Jest to zgodne z PPL ≈ 5,7: model dobrze uczy się pisowni i formy wersu, ale nie znaczenia.
- **Ograniczenia:** jeden korpus (441 tys. znaków, język XIX-wieczny, wiersz), jedno ziarno, krótki pilotaż (po minimum walidacyjnym), stałe lr bez harmonogramu, walidacja co 200 kroków (gruba rozdzielczość minimum), PPL zależna od słownika (porównywalna tylko dla znaków w tym samym słowniku). Nie wykonano części „Dla chętnych” (porównanie dwóch SEKW).

## 5. Wnioski

1. Do dalszego treningu wybrano dwuwarstwowy GRU (GRU-2): miał najniższą PPL walidacyjną we wszystkich czterech pomiarach pilotażu (po 2000 krokach 6,48 wobec 6,85 dla LSTM-1 i 7,58 dla GRU-1), kosztem ok. 2× dłuższego treningu.
2. Najlepszy checkpoint pochodzi z kroku 600: strata walidacyjna 1,7597 (PPL 5,81), **test: strata 1,7386, PPL 5,69**. Dalszy trening pogarszał walidację (PPL 7,17 w kroku 8000), więc walidacja i wybór `best` realnie chronią przed przeuczeniem.
3. Checkpoint zawiera wagi, konfigurację i słownik; model odtworzono z samego pliku i wygenerował wersowany tekst o zachowanej strukturze, lecz bez spójnego sensu. Jest gotowy do generowania na laboratorium 8 (SEKW = 100).
4. Kierunki poprawy: silniejsza regularyzacja (większy dropout, weight decay, mniejszy `hidden`), harmonogram lub zmniejszanie lr, częstsza walidacja (np. co 50 kroków) i wczesne zatrzymanie, pilotaż kończony przed minimum walidacyjnym, więcej danych, kilka ziaren dla wiarygodniejszego porównania wariantów oraz porównanie różnych SEKW.
