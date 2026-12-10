# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 7 — Projekt generacyjny, część 2: budowa i uczenie Char-RNN
**Autor / grupa:** …
**Data:** 10.12.2026

> Pola oznaczone ⟨…⟩ uzupełnij liczbami z wydruków notatnika `lab07_char_rnn.ipynb` po uruchomieniu w Colabie. Ostatnia komórka notatnika wypisuje gotowe tabele w Markdownie do wklejenia.

## 1. Cel ćwiczenia

Wytrenowanie modelu przewidującego następny znak (Char-RNN: Embedding → GRU/LSTM → Linear) na korpusie tekstowym, porównanie co najmniej dwóch wariantów architektury w krótkim pilotażu o jednakowych warunkach, dłuższy trening wybranego wariantu z walidacją i zapisem najlepszego checkpointu (`best`), końcowa ocena na zbiorze testowym oraz przygotowanie checkpointu (wagi + konfiguracja + słownik) do generowania tekstu na laboratorium 8.

## 2. Metoda i implementacja

**Narzędzia:** Python, PyTorch, NumPy, pandas, matplotlib; Google Colab (GPU).

**Dane.** Materiałów z laboratorium 6 nie miałem do dyspozycji, dlatego potok danych zbudowałem od nowa w tej samej strukturze (korpus → oczyszczenie → słownik → podział → okna z przesunięciem o 1):

- korpus: „Pan Tadeusz” A. Mickiewicza (domena publiczna, Wolne Lektury, plik txt pobierany w notatniku); usunięto stopkę licencyjną, ujednolicono białe znaki, odrzucono znaki występujące rzadziej niż 20 razy,
- słownik: wszystkie znaki oczyszczonego korpusu (V = ⟨…⟩), `stoi` / `itos` w kolejności alfabetycznej,
- podział ciągły: 80% trening / 10% walidacja / 10% test (⟨…⟩ / ⟨…⟩ / ⟨…⟩ znaków),
- okna treningowe: wszystkie okna długości `SEKW` z krokiem 1, tasowane; okna walidacyjne i testowe: rozłączne (krok = `SEKW`), przez co ostatni batch jest krótszy.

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
| Urządzenie | ⟨GPU Colab: nazwa karty⟩ |

## 3. Wyniki

### 3.1 Pilotaż

Porównane warianty: **GRU 1 warstwa**, **LSTM 1 warstwa**, **GRU 2 warstwy** (zmieniany element: komórka / głębokość). Każdy wariant dostał te same pełne batche w tej samej kolejności (osobny `torch.Generator` z ziarnem 42, `drop_last=True`), te same dane walidacyjne, batch, optymalizator i urządzenie. Czas liczony tylko dla kroków treningowych (z `cuda.synchronize`), bez walidacji.

Limit aktualizacji dobrany z pomiaru: 40 kroków najwolniejszego wariantu trwało ⟨…⟩ s (⟨…⟩ ms/krok), co przy celu ok. 120 s na wariant daje limit **⟨LIMIT⟩** aktualizacji. Walidacja co ⟨LIMIT/4⟩ kroków (4 wspólne pomiary, w tym w połowie i na końcu).

| Wariant | Parametry | PPL@⟨…⟩ | PPL@⟨…⟩ | PPL@⟨…⟩ | PPL@⟨LIMIT⟩ | Czas [s] |
|---|---|---|---|---|---|---|
| GRU-1 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| LSTM-1 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| GRU-2 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

Reguła wyboru zakodowana w notatniku: wybierany jest wariant z najniższą końcową PPL walidacyjną; jeśli inny wariant mieści się w 2% tej wartości, wygrywa szybszy. **Wybrany wariant: ⟨…⟩.** Uzasadnienie: ⟨porównaj PPL na końcu i w trakcie pilotażu, czas, liczbę parametrów; czy kolejność zmieniała się między pomiarami⟩.

### 3.2 Trening wybranego wariantu i test

Budżet: 8000 aktualizacji, walidacja co 200 kroków (40 pomiarów). `best` zapisywany przy każdej nowej najniższej stracie walidacyjnej, `last` (wraz ze stanem optymalizatora) przy każdej walidacji.

![Krzywe uczenia](krzywe_uczenia.png)

*Rys. 1. Strata treningowa i walidacyjna; czerwony punkt — checkpoint `best` (krok ⟨…⟩).*

| Model | Strata | PPL |
|---|---|---|
| Losowy (jednostajny), V = ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| Unigramowy (częstości z treningu) | ⟨…⟩ | ⟨…⟩ |
| Char-RNN `best` — walidacja | ⟨…⟩ | ⟨…⟩ |
| Char-RNN `best` — **test** | ⟨…⟩ | ⟨…⟩ |

### 3.3 Sprawdzenie checkpointu

Checkpoint `char_rnn_best.pt` zawiera: `model` (state_dict), `config` (typ, layers, emb, hidden, dropout, sekw, batch, lr, clip, seed, vocab), `stoi`, `itos`, `krok`, `val_loss`. Model odtworzono wyłącznie z zawartości pliku (po usunięciu obiektów treningowych) i wygenerowano kontynuację (T = 0,8):

- początek: `Pan Tadeusz szedł przez las. `
- kontynuacja: ⟨wklej wynik komórki 6⟩

## 4. Analiza i interpretacja

- **Pilotaż:** ⟨który wariant szybciej się uczył, czy wczesny wynik zgadzał się z końcowym, ile kosztuje dodatkowa warstwa / LSTM w czasie i parametrach⟩.
- **Krzywe:** ⟨kiedy strata walidacyjna osiąga minimum; czy po minimum rośnie przy dalej spadającej stracie treningowej — wtedy przeuczenie; różnica train–val w punkcie `best`⟩. Strata treningowa jest liczona z dropoutem i uśredniana w trakcie uczenia, więc jest zawyżona względem walidacyjnej w tym samym kroku.
- **Test:** ⟨PPL testowa vs walidacyjna; ewentualna różnica wynika też z podziału ciągłego — fragmenty korpusu różnią się tematycznie/stylistycznie⟩. Wynik jest wyraźnie lepszy od baseline'u losowego (PPL = V) i unigramowego, czyli model uczy się zależności kontekstowych, nie tylko częstości znaków.
- **Ograniczenia:** jeden korpus (≈ ⟨…⟩ tys. znaków), jedno ziarno, pilotaż krótszy niż pełny trening (ranking wariantów mógłby się zmienić), stałe lr bez harmonogramu, PPL zależna od słownika i tokenizacji (porównywalna tylko dla znaków w tym samym słowniku).
- Nie wykonano części „Dla chętnych” (porównanie dwóch SEKW).

## 5. Wnioski

1. ⟨wybrany wariant i uzasadnienie⟩.
2. ⟨najlepszy checkpoint w kroku …, test PPL = …⟩; walidacja i wybór `best` chronią przed przeuczeniem widocznym w późniejszych krokach.
3. Checkpoint zawiera konfigurację i słownik, więc model da się odtworzyć bez kodu treningowego (lab. 8).
4. Kierunki poprawy: harmonogram lr, większy dropout / regularyzacja, więcej danych, kilka ziaren dla wiarygodniejszego porównania wariantów, porównanie SEKW.
