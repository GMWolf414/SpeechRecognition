# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 8 — Projekt generacyjny, część 3: generowanie i ocena tekstu
**Autor / grupa:** …
**Data:** 10.12.2026

> Pola oznaczone ⟨…⟩ uzupełnij po uruchomieniu notatnika `lab08_generowanie.ipynb` w Colabie (wszystkie próbki są w jego wydrukach; ostatnia komórka wypisuje tabele w Markdownie).

## 1. Cel ćwiczenia

Sprawdzenie, jak długość tekstu startowego, temperatura oraz filtry top-k i top-p wpływają na kontynuacje generowane przez Char-RNN z laboratorium 7, oraz porównanie próbek własnego modelu z polskim modelem językowym papuGaPT2.

## 2. Metoda i implementacja

**Model i ustawienia.**

- Checkpoint: `char_rnn_best.pt` (best z lab. 7: ⟨wariant, krok, strata walidacyjna⟩). Wczytanie: `torch.load` → odtworzenie klasy `CharRNN` z `config` (typ, layers, emb, hidden, dropout) → `load_state_dict` → `eval()`; mapowania `stoi` / `itos` pochodzą z checkpointu (kolejność słownika jest częścią modelu).
- **SEKW = 100** (wartość użyta w treningu na lab. 7, zapisana w sprawozdaniu 7 i w `config` checkpointu).
- Generowanie: model w `eval()`, `torch.no_grad()`, na CPU (powtarzalność); cały tekst startowy podawany modelowi, potem pętla autoregresyjna ze zachowanym stanem rekurencji; 150 nowych znaków.

**Teksty startowe** (wszystkie znaki obecne w słowniku — sprawdzone w notatniku):

| Początek | Tekst | Długość |
|---|---|---|
| A (krótki, temat korpusu) | `Hrabia jechał konno przez dwór.` | 31 |
| B (krótki, inny temat) | `Procesor wykonał program szybko.` | 32 |
| C (długi, temat korpusu) | `Zaszło słońce, nad łąkami wiał chłodny wieczór i cisza w Soplicowie. Hrabia jechał konno przez dwór.` | 100 = SEKW |

C powstał przez dopisanie kontekstu przed A, więc A i C kończą się tym samym fragmentem.

**Ustawienia dekodowania i ziarna.**

| Wariant | Temperatura | Filtr |
|---|---|---|
| Greedy (1 próba na początek) | — | — |
| Próbkowanie | 0,3 · 0,8 · 1,0 · 1,5 · **2,0** (własna) | brak |
| Top-k | 1,0 | k = 5 (V ≥ 5) |
| Top-p | 1,0 | p = 0,9 |

Ziarna dla każdej próby z losowaniem: **0, 1, 2** (`torch.manual_seed` przed każdą próbą). Razem 22 próbki na początek, 66 łącznie.

Filtry zaimplementowane jak w notatniku ćwiczeniowym (`filtr`: maska `-inf` dla top-k i `cum > top_p` z przesunięciem dla top-p). Dodatkowo policzono dwie miary pomocnicze dla 150 wygenerowanych znaków: udział słów (poza ostatnim, ucinanym) występujących w korpusie — przybliżona miara pisowni — oraz udział unikalnych trójek znaków — miara powtarzalności.

## 3. Wyniki

### 3.1 Char-RNN: wpływ dekodowania i początku

Średnie z trzech ziaren (greedy: jedna próba):

| Wariant | słowa z korpusu A / B / C | unikalne trójki A / B / C |
|---|---|---|
| greedy | ⟨…⟩ | ⟨…⟩ |
| T = 0,3 | ⟨…⟩ | ⟨…⟩ |
| T = 0,8 | ⟨…⟩ | ⟨…⟩ |
| T = 1,0 | ⟨…⟩ | ⟨…⟩ |
| T = 1,5 | ⟨…⟩ | ⟨…⟩ |
| T = 2,0 | ⟨…⟩ | ⟨…⟩ |
| top-k = 5, T = 1,0 | ⟨…⟩ | ⟨…⟩ |
| top-p = 0,9, T = 1,0 | ⟨…⟩ | ⟨…⟩ |

Dobrane fragmenty (początek A, kontynuacje 150 znaków; `/` oznacza koniec wersu):

| Ustawienie | Ziarno | Fragment |
|---|---|---|
| greedy | – | ⟨…⟩ |
| T = 0,3 | 0 | ⟨…⟩ |
| T = 1,0 | 0 | ⟨…⟩ |
| T = 1,5 | 0 | ⟨…⟩ |
| T = 2,0 | 0 | ⟨…⟩ |
| top-k = 5 | 0 | ⟨…⟩ |
| top-p = 0,9 | 0 | ⟨…⟩ |

**Obserwacje** (uzupełnij na podstawie wydruków — oceniana jest dopisana kontynuacja):

- *Greedy i niskie T:* ⟨powtórzenia, zapętlenia, odtwarzanie fragmentów korpusu⟩.
- *T = 0,8–1,0:* ⟨pisownia, składnia wersów, związek z początkiem⟩.
- *T = 1,5 oraz T = 2,0:* ⟨błędy pisowni, „nowe” słowa, utrata tematu; co zmieniła dodatkowa temperatura 2,0 względem 1,5⟩.
- *Filtry względem T = 1,0 bez filtra:* ⟨czy top-k = 5 i top-p = 0,9 ograniczają błędy pisowni z ogona rozkładu; różnorodność⟩.
- *Różnice między ziarnami:* ⟨które efekty powtarzają się we wszystkich trzech ziarnach, a które są przypadkowe⟩.

### 3.2 Krótki a długi początek (A vs C)

Zestawienie przy tych samych ustawieniach i ziarnach (komórka 6 notatnika):

| Ustawienie | Ziarno | A (krótki) | C (długi) |
|---|---|---|---|
| ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

Wniosek: ⟨czy dodatkowy kontekst pomógł utrzymać temat (Soplicowo, dwór, las) i spójnie rozwinąć tekst; czy kontynuacje A i C różnią się już po kilku znakach; początek B (inny temat) — jak model radzi sobie ze słowami spoza domeny korpusu⟩.

### 3.3 Char-RNN a papuGaPT2

Model: **papuGaPT2** (`flax-community/papuGaPT2`, GPT-2, ok. 124 mln parametrów, tokeny BPE). Ustawienia dla obu modeli: T = 1,0, top-p = 0,9, ziarna 0, 1, 2. Dla papuGaPT2 jawnie `top_k=0`, aby wyłączyć domyślny filtr top-k biblioteki `transformers`; efektywną konfigurację wypisuje notatnik (`generation_config`). papuGaPT2 generuje dokładnie 80 tokenów (`min_new_tokens = max_new_tokens = 80`), po czym kontynuację przycięto do 150 znaków, jak w Char-RNN.

Skala i tokenizacja: Char-RNN ma ⟨…⟩ parametrów i operuje na ⟨V⟩ znakach (A: 31 pozycji), papuGaPT2 ma ok. 124 mln parametrów, a A to ⟨…⟩ tokenów BPE; Char-RNN uczył się wyłącznie na „Panu Tadeuszu” (⟨…⟩ tys. znaków), papuGaPT2 na dużym korpusie polskim (m.in. Wikipedia, OSCAR).

| Początek | Ziarno | Char-RNN | papuGaPT2 |
|---|---|---|---|
| A | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| A | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| B | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| B | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

Miary pomocnicze (słowa z korpusu / unikalne trójki): ⟨tabela z notatnika⟩. Uwaga: „słowa z korpusu” dla papuGaPT2 zaniża wynik, bo model nie był trenowany na tym korpusie — to miara zgodności ze słownikiem „Pana Tadeusza”, nie poprawności polszczyzny, więc ocenę pisowni papuGaPT2 oprzyj na czytaniu próbek.

Ocena: ⟨pisownia, spójność składniowa i tematyczna, związek z początkiem A i B, czy Char-RNN utrzymuje styl korpusu (wersy), czy papuGaPT2 pozostaje przy temacie; ewentualne halucynacje faktograficzne papuGaPT2 — oceniaj osobno od płynności⟩.

### 3.4 Dla chętnych — blokada powtórzeń trójek znaków

Blokada wyklucza (logit = −∞, przed filtrami) znak, który z dwoma ostatnimi znakami utworzyłby trójkę już obecną w historii (łącznie z tekstem startowym); gdyby wykluczone zostały wszystkie znaki, generowanie kończy się. Początki: zapętlony `Szumi las, szumi las, szumi las, szumi las, szumi las, ` oraz naturalny A; ustawienia: greedy oraz T = 1,0 (ziarna 0, 1, 2), z blokadą i bez.

| Początek | Ustawienie | Ziarno | Blokada | liczba „szumi las” | powtórzone trójki |
|---|---|---|---|---|---|
| ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | nie / tak | ⟨…⟩ | ⟨…⟩ |

Wnioski: ⟨czy model powtarza frazę z pętli; czy blokada przerywa pętlę; czy usuwa też naturalne powtórzenia — np. częste trójki typu „ na ”, „ się” w naturalnym tekście, co może wymuszać nietypową pisownię⟩.

## 4. Analiza i interpretacja

- Generowanie jest autoregresyjne i, inaczej niż w treningu (teacher forcing), model widzi własne wybory, więc pojedynczy nietrafiony znak zmienia kontekst kolejnych — błędy kumulują się szczególnie przy T ≥ 1,5.
- Temperatura zmienia kompromis między wiernością a różnorodnością: ⟨niskie T / greedy → powtarzalność i pętle; wysokie T → błędy pisowni i dryf tematu⟩. Filtry top-k i top-p odcinają ogon rozkładu bez zmiany T: ⟨efekt zaobserwowany⟩.
- Efekty widoczne w kilku ziarnach: ⟨powtarzalne vs przypadkowe⟩. Przy trzech ziarnach wnioski mają charakter jakościowy; miary pomocnicze są przybliżone (długość 150 znaków, słownik jednego korpusu).
- Dłuższy kontekst (C) vs A: ⟨ocena⟩. Model rekurencyjny o stanie 256 jednostek i treningu na oknach 100 znaków ma ograniczoną „pamięć”, więc wpływ początku zanika po kilkudziesięciu znakach.
- Ograniczenia: mały korpus jednego autora (archaiczna polszczyzna, wiersz), model nie zna pojęć spoza korpusu (początek B), a papuGaPT2 mimo płynności może produkować nieprawdziwe treści.

## 5. Wnioski

1. ⟨wpływ temperatury, filtrów i długości początku — 2–3 zdania z odwołaniem do fragmentów⟩.
2. Porównanie z papuGaPT2: ⟨skala (⟨…⟩ vs 124 mln), dane treningowe, tokenizacja znakowa vs BPE⟩.
3. **Ustawienie, którego użyłbym dla własnego modelu:** ⟨np. T = ⟨…⟩ z top-p = 0,9 (lub top-k = 5), długi początek ≈ SEKW⟩ — uzasadnienie na podstawie próbek: ⟨…⟩.
4. Kierunki poprawy: większy korpus i model, blokada powtórzeń lub kara za powtórzenia, dłuższe okno treningowe, kilka ziaren do uśrednienia ocen.
