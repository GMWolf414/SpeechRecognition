# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 8 — Projekt generacyjny, część 3: generowanie i ocena tekstu
**Autor / grupa:** Oskar Pietrzak / Gl.03
**Data:** 09.12.2026

## 1. Cel ćwiczenia

Sprawdzenie, jak długość tekstu startowego, temperatura oraz filtry top-k i top-p wpływają na kontynuacje generowane przez Char-RNN z laboratorium 7, oraz porównanie próbek własnego modelu z polskim modelem językowym papuGaPT2.

## 2. Metoda i implementacja

**Model i ustawienia.**

- Checkpoint: `char_rnn_best.pt` z lab. 7 — GRU 2 warstwy (emb 64, hidden 256, 665 802 parametry), krok 600, strata walidacyjna 1,7597 (PPL 5,81; test: PPL 5,69). Wczytanie: `torch.load` → odtworzenie klasy `CharRNN` z `config` (typ, layers, emb, hidden, dropout) → `load_state_dict` → `eval()`; mapowania `stoi` / `itos` (V = 74) pochodzą z checkpointu, bo kolejność słownika jest częścią modelu.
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
| Top-k | 1,0 | k = 5 (V = 74 ≥ 5) |
| Top-p | 1,0 | p = 0,9 |

Ziarna dla każdej próby z losowaniem: **0, 1, 2** (`torch.manual_seed` przed każdą próbą). Razem 22 próbki na początek, 66 łącznie; wszystkie wypisane w notatniku.

Filtry zaimplementowane jak w notatniku ćwiczeniowym (`filtr`: maska `-inf` dla top-k i `cum > top_p` z przesunięciem dla top-p). Dodatkowo policzono dwie miary pomocnicze dla 150 wygenerowanych znaków:

- **słowa z korpusu** — udział słów (poza ostatnim, ucinanym) występujących w „Panu Tadeuszu”; przybliżona miara pisowni, ale nie gramatyki (słowo istniejące może stać w błędnym miejscu),
- **unikalne trójki** — udział różnych trójek znaków wśród wszystkich trójek próbki; miara powtarzalności (1,0 = brak powtórzeń).

## 3. Wyniki

### 3.1 Char-RNN: wpływ dekodowania i początku

Średnie z trzech ziaren (greedy: jedna próba):

| Wariant | słowa z korpusu: A / B / C | unikalne trójki: A / B / C |
|---|---|---|
| greedy | 1,000 / 1,000 / 1,000 | 0,581 / 0,669 / 0,581 |
| T = 0,3 | 0,965 / 0,964 / 0,953 | 0,845 / 0,838 / 0,822 |
| T = 0,8 | 0,823 / 0,846 / 0,827 | 0,939 / 0,950 / 0,953 |
| T = 1,0 | 0,671 / 0,677 / 0,712 | 0,950 / 0,957 / 0,946 |
| T = 1,5 | 0,458 / 0,371 / 0,458 | 0,957 / 0,966 / 0,957 |
| T = 2,0 | 0,214 / 0,200 / 0,214 | 0,995 / 1,000 / 0,995 |
| top-k = 5, T = 1,0 | 0,783 / 0,790 / 0,783 | 0,894 / 0,869 / 0,881 |
| top-p = 0,9, T = 1,0 | 0,730 / 0,883 / 0,708 | 0,910 / 0,917 / 0,923 |

Dobrane fragmenty (początek A, ziarno 0, o ile nie podano inaczej; `/` oznacza koniec wersu):

| Ustawienie | Fragment (150 znaków) |
|---|---|
| greedy | `/ Pod stary za nim starzy starzec w konopie, / Który się w tym za nim starzy starzec w konopie / I pod stołu i starzy się w końcu strony i przez pole. / Prze` |
| T = 0,3 (ziarno 1) | `/ Pod niebios nie dostał z pole nie zapale. / Wyszedł do pasach, jak kul za nim na koniecha, / Od czasów nie wiem, że to był przy głowę wyprawę / Wyprawę w k` |
| T = 0,8 | `/ Weszli w biegli; wstęgą, zaś cichy i pładzę zadziwił, / A dla dostaw tak cara się w brzegu przemówić. / Czy znaczył każdego miejsce w jest mu lubistwo. /` |
| T = 1,0 | `/ I w książki groźlibnie Biłośne *gadia kady, zbytrowiczy, / Gdy Takie Tadeusza siedzą rzeczko go nadkrywa), / Przytem kaptur! i tego w jest mu lubistwo;` |
| T = 1,5 | `» / Iby, żem wypelku —biestu zaśrad*i kigałady, / I dziś, widzilmalny człowieka, wszedlę rzednie go, / Zdziwił groziotem; a rzędem dziela jest mu lubastwo;` |
| T = 2,0 | `» / Iby, żyć wmiglą; —bezwaB zaśrap*jy igałady, rędzia, / Jak WlmalTą cz tnieca, wszedlę rzadki, żómtejko Człowić*. / / Jekał bół; strguma jestum gle asowsko` |
| top-k = 5 | `/ Weszli w kapeluszu i stało wspomnieli nadzwenił; / Wszyscy jakie miał z piersi powiadał; / Choć stał po wielkim stały się w konerka, wyraźny wypić, / Choć` |
| top-p = 0,9 | `/ Księże kiwając szukać w Litwie nie zgadać. / «Odkrópił z damami i w podoba, / Czyli nie ziemi kimka, o wielkim groja śród okienia, / Ale się uchy osobnie` |

**Obserwacje.** Oceniana jest wyłącznie dopisana kontynuacja.

- **Greedy.** Pisownia bezbłędna w sensie miary (100% słów z korpusu), ale kontynuacja zapętla się: fraza „za nim starzy starzec w konopie” pojawia się dwa razy w trzech wersach, a odsetek unikalnych trójek jest najniższy ze wszystkich ustawień (0,58 dla A). Greedy nie daje związku z początkiem (A i C dają dokładnie ten sam tekst, B bardzo podobny: „Wojski z pole w końcu stary stary się w konopie / I pod stołu i starzy się w końcu strony…”).
- **T = 0,3.** Pisownia prawie bez błędów (0,95–0,97), wersy czytelne, ale lokalnie powtarzają się częste słowa i zwroty („za nim”, „pod”, „stary”, „w końcu”, „Wyprawę … wyprawę”); składnia nieregularna („Wyszedł do pasach, jak kul za nim na koniecha”). Różnorodność wyraźnie niższa niż przy T ≥ 0,8 (0,82–0,85 vs 0,94–0,95).
- **T = 0,8–1,0.** Zachowana struktura wersowana, rymy i znaki interpunkcyjne, ale narastają wyrazy nieistniejące („pładzę”, „lubistwo”, „zbytrowiczy”, „romony”); udział słów z korpusu spada do 0,82–0,85 (T = 0,8) i 0,67–0,71 (T = 1,0). Wyrazy te zwykle przypominają polską morfologię (końcówki, przedrostki).
- **T = 1,5 i 2,0.** T = 1,5: nadal polskie końcówki i wersy, ale większość słów zniekształcona („zaśrad*i kigałady”, „wypelku”), pojawiają się losowe znaki (`*`, `»`, `—`). Dodatkowa temperatura 2,0 względem 1,5 zmienia jakość: spada udział słów z korpusu z 0,37–0,46 do 0,20–0,21, rozkład wielkich i małych liter przestaje być regularny wewnątrz wyrazów („WlmalTą”, „GłóJkk”, „bezwaB”, „ŻeN”), a interpunkcja pojawia się w losowych miejscach. Odsetek unikalnych trójek dochodzi do 0,995–1,0, czyli tekst jest „różnorodny”, ale bezużyteczny — wysoka różnorodność nie oznacza tu jakości. Przy T = 2,0 rozkład jest tak spłaszczony, że dla danego ziarna wszystkie trzy początki (A, B, C) dały **identyczną** kontynuację; przy T = 1,5 identyczna dla A, B i C jest kontynuacja dla ziarna 0.
- **Filtry względem T = 1,0 bez filtra.** Oba filtry poprawiają pisownię (top-k: 0,67–0,71 → 0,78–0,79; top-p: do 0,71–0,88) kosztem różnorodności (unikalne trójki 0,95 → 0,87–0,92). Mniej jest „wymyślonych” znaków (np. `*`) niż przy T = 1,0, ale wyrazy nieistniejące nadal się zdarzają („nadzwenił”, „konerka”, „kimka”, „osobnie”). Przy trzech ziarnach różnicy między top-k a top-p nie można rozstrzygnąć: top-k lepszy dla A i C, top-p dla B.
- **Efekty widoczne w kilku ziarnach.** (i) Ziarno ustala początek kontynuacji niezależnie od temperatury: ziarno 1 daje „Prawd…” przy T = 0,8, 1,0 i top-p (`Prawda, gdy mu…`, `Prawdzie i on wszystko z romony…`, `Prawdzie i on wszystko z romony jak pieśnia`), ziarno 2 daje „Zdarzy…” przy T = 0,8, 1,0 i top-k, a ziarno 0 daje „» / Iby, ż…” przy T = 1,5 i 2,0; temperatura zmienia dopiero dalszy przebieg. (ii) Fragment „jest mu lubistwo/lubastwo” pojawia się dla ziarna 0 przy T = 0,8, 1,0 i 1,5. (iii) Ziarno decyduje też o „stylu” próbki: ziarno 2 często zaczyna od wielkiej litery bez poprzedzającego `/` (brak wersu otwierającego).

### 3.2 Krótki a długi początek (A vs C)

Przy tych samych ustawieniach i ziarnach kontynuacje A i C były **identyczne w 17 z 22 par** (w tym greedy, wszystkie próby T = 1,5 i T = 2,0), a w pozostałych 5 parach (T = 0,3 ziarno 0; T = 0,8 ziarno 2; T = 1,0 ziarno 0; top-k ziarno 0; top-p ziarno 0) różniły się już od pierwszych znaków.

| Ustawienie, ziarno | A (krótki) | C (długi) |
|---|---|---|
| T = 1,0, ziarno 1 | `/ Prawdzie i on wszystko z romony jak piągnąć, / Ojmniej byla innymi kupy najlepiej nieszczęście jak róży; / Zosia dla Hrabiego zżyczał;…` | identyczna kontynuacja |
| greedy | `/ Pod stary za nim starzy starzec w konopie, / Który się w tym…` | identyczna kontynuacja |
| T = 0,3, ziarno 0 | `/ Wojski milczenie w niebieskim polskie króla w domu i przeciwników, / Tak za młodu chciał…` | `/ Panie Tadeusz w końcu stał polowanie gadał, / Który już pod stary za nim stary się w niebios pod brzegi…` |
| T = 1,0, ziarno 0 | `/ I w książki groźlibnie Biłośne *gadia kady, zbytrowiczy, / Gdy Takie Tadeusza siedzą…` | `/ Obejrzało w kalku —bie wymowne pogadiła. / Sędzia rozumie, lecz pierwszy cara się w brzegu». / Wojski kwiaty z gromada…` |

Miary pomocnicze różnią się między A i C nieznacznie i bez stałego kierunku (np. słowa z korpusu: T = 1,0: 0,671 vs 0,712; T = 0,3: 0,965 vs 0,953; top-p: 0,730 vs 0,708), co przy 3 ziarnach i 5 różniących się parach mieści się w szumie.

Wniosek: dodatkowy kontekst **nie pomógł** modelowi utrzymać temat — w kontynuacjach C nie pojawia się Soplicowo, wieczór, cisza ani żadne nawiązanie do dopisanego zdania; jedyne słowa wspólne z początkiem (np. „Hrabiego”, „Tadeusza”) występują tak samo w kontynuacjach A. Zgodność kontynuacji A i C dla tego samego ziarna wskazuje, że rozkład następnego znaku zależy praktycznie od ostatnich kilkudziesięciu znaków (wspólna końcówka `Hrabia jechał konno przez dwór.`), a kontekst sprzed niej jest zapomniany: przy tym samym ziarnie wylosowane liczby są te same, więc inny wynik pojawia się tylko tam, gdzie niewielka różnica rozkładów przesuwa granicę wylosowanego znaku.

### 3.3 Char-RNN a papuGaPT2

Model: **papuGaPT2** (`flax-community/papuGaPT2`, GPT-2, 124 439 808 parametrów; Char-RNN: 665 802, czyli ok. 187× mniej). Ustawienia obu modeli: T = 1,0, top-p = 0,9, ziarna 0, 1, 2. Dla papuGaPT2 jawnie `do_sample=True, temperature=1.0, top_p=0.9, top_k=0` (wyłączone domyślne top-k biblioteki; `generation_config` modelu zawiera tylko `bos/eos_token_id` i `use_cache`), generowanych jest dokładnie 80 tokenów (`min_new_tokens = max_new_tokens = 80`), po czym kontynuację przycięto do 150 znaków, jak w Char-RNN.

Skala i tokenizacja: tekst A (31 znaków) to 31 pozycji dla Char-RNN i 8 tokenów BPE dla papuGaPT2 (B: 32 znaki i 6 tokenów). Char-RNN przewiduje pojedyncze znaki i uczył się tylko na „Panu Tadeuszu” (441 tys. znaków, jeden autor, XIX w., wiersz); papuGaPT2 przewiduje podwyrazy ze słownika BPE i uczył się na dużym polskim korpusie internetowym (według karty modelu — podzbiór OSCAR), więc zna współczesne słownictwo i tematy.

Początek A (`Hrabia jechał konno przez dwór.`):

| Ziarno | Char-RNN | papuGaPT2 |
|---|---|---|
| 0 | `/ Księże kiwając szukać w Litwie nie zgadać. / «Odkrópił z damami i w podoba, / Czyli nie ziemi kimka, o wielkim groja śród okienia, / Ale się uchy osobnie` | `Wpadł, kiedy zobaczył karczmarkę ze szwedzkim oficerem. Indianie w Afryce chwycili za róg i wyciągnęli za swoje konie. Wkrótce książę, młodzieniec, u` |
| 1 | `/ Prawdzie i on wszystko z romony jak pieśnia, / O znaczynie pod brzegu, znajdziesz niespodzianie / Rozestał w pułka, trudno przypuścił; o chubianie. / Tade` | `Widział przechodzących obok ludzi w ubraniach o barwie brunatnożółtej. Byli to starsi chłopcy, inni w mundurach galowych, a niektóre w bucikach pod p` |
| 2 | `/ Z krwawych patrząc się nie pod końca okiem w stół siecię, / Czerpienie jest mieszkała miłości ziemię pokojawka, / Obiegał rannych oczu niezmieszana / Ledwi` | `Po drodze jeszcze raz zaatakował załogę Baru Kramarzkiela. Została do niego strzeżona wielka żelazna brama z sokołem, żołnierze noszą runiczne sztand` |

Początek B (`Procesor wykonał program szybko.`):

| Ziarno | Char-RNN | papuGaPT2 |
|---|---|---|
| 0 | `/ Weszli w bronicę — niewymawiając z ogród mu zbyt innych, / Gdy na czele przez szeple — Tadeusz mówiąc waść na gromada w to przeguma jest mu rzucił, / Zo` | `W połowie wykonywania programu, gdy wykrył SMART, wcisnął Enter, podpiął wskaźnik, wyskoczyła wartość f(), i poszedł sobie na dywanik, gdy się zorien` |
| 1 | `/ Ja już go od wspomnienie coś nie zapewne i z jednej palcem, / Gdzie poznał się na przychodzić jak róży tu pusta, / Jednym przy głosem ostatnie drzwi w k` | `Program wsadowy, który nie dał rady uruchomić bez powodu. Testy laboratoryjne trwały długo, program instalacyjny zbyt szybko się rozkręcał. Trochę za` |
| 2 | `/ Z krwawych patrząc się nie pod końca okiem w stół siecię, / Czerpienie jest mieszkała miłości ziemię pokojawka, / Obiegał rannych oczu niezmieszana / Ledwi` | `Niestety nie potrafię go skompilować za pomocą Spotify w Wolnym Oprogramowaniu - za bardzo straciłem na tym swoje szanse :)Acustic Kenwood Sizzling F` |

Miary pomocnicze (średnia z trzech ziaren):

| Początek | słowa z korpusu: Char-RNN / papuGaPT2 | unikalne trójki: Char-RNN / papuGaPT2 |
|---|---|---|
| A | 0,730 / 0,698 | 0,910 / 0,930 |
| B | 0,883 / 0,581 | 0,917 / 0,926 |

Miara „słowa z korpusu” dotyczy zgodności ze słownikiem „Pana Tadeusza” i dla papuGaPT2 z natury jest niższa (inne dane), więc nie mierzy poprawności polszczyzny; potwierdza to próbka B/ziarno 1 Char-RNN (100% słów z korpusu, a zdanie „coś nie zapewne … poznał się na przychodzić” jest niegramatyczne). Ocenę opieram więc na czytaniu próbek.

Ocena:

- **Czy kontynuacja trzyma się początku (A):** Char-RNN — nie wprost, ale zachowuje świat korpusu (Litwa, dwór, księża, „Tade…”), w obu początkach tak samo; papuGaPT2 podejmuje motywy z początku (karczmarka, oficer, „swoje konie” ~ „jechał konno”, „książę” ~ „hrabia”), lecz szybko dryfuje do niespójnej fabuły (Indianie w Afryce; „Bar Kramarzkiela”, brama z sokołem, runiczne sztandary).
- **Początek B (inny temat):** Char-RNN w ogóle go nie podejmuje — odpowiada „Panem Tadeuszem” (np. „Tadeusz mówiąc waść na gromada…”), bo nie zna procesorów ani programów. papuGaPT2 zachowuje temat (wykonywanie programu, Enter, testy, kompilacja, „Program wsadowy”), ale wprowadza elementy halucynacyjne i szum (SMART, `f()`, „Spotify w Wolnym Oprogramowaniu”, „Acustic Kenwood Sizzling F” po emotikonie).
- **Pisownia i składnia:** papuGaPT2 tworzy poprawne wyrazy i zdania (jedyne zauważone błędy: „Została do niego strzeżona”, wymyślona nazwa „Kramarzkiela”, ciąg anglojęzycznych nazw); Char-RNN tworzy poprawną strukturę wersu, ale wiele wyrazów nie istnieje („kimka”, „pokojawka”, „przeguma”, „romony”, „Odkrópił”) i zdania nie mają sensu.
- **Powtórzenia:** w obu modelach niewielkie (unikalne trójki 0,88–0,95), wyższe niż w greedy.
- **Różnice przyczyn:** skala (187× mniej parametrów), dane (jedna książka vs duży korpus), tokenizacja (znaki → model musi „nauczyć się pisać” wyrazy, co przy T = 1,0 prowadzi do neologizmów; BPE → wyrazy składane ze znanych podwyrazów, ale możliwe halucynacje faktograficzne i fabularne).

### 3.4 Dla chętnych — blokada powtórzeń trójek znaków

Blokada wyklucza (logit = −∞, przed filtrami) znak, który z dwoma ostatnimi znakami utworzyłby trójkę już obecną w historii (łącznie z tekstem startowym); gdyby wykluczone zostały wszystkie znaki, generowanie kończy się (w żadnej próbie to nie nastąpiło — wszystkie próbki mają 150 znaków). Początki: zapętlony `Szumi las, szumi las, szumi las, szumi las, szumi las, ` oraz naturalny A; ustawienia: greedy i T = 1,0 (ziarna 0, 1, 2), z blokadą i bez.

| Początek | Ustawienie | Liczba „szumi las” w kontynuacji (bez / z blokadą) | Powtórzone trójki bez blokady (ziarna 0 / 1 / 2) | Z blokadą |
|---|---|---|---|---|
| pętla | greedy | 0 / 0 | 84 | 0 |
| pętla | T = 1,0 | 0 / 0 | 8 / 5 / 9 | 0 / 0 / 0 |
| A | greedy | 0 / 0 | 62 | 0 |
| A | T = 1,0 | 0 / 0 | 5 / 12 / 5 | 0 / 0 / 0 |

Para fragmentów (A, greedy): bez blokady `/ Pod stary za nim starzy starzec w konopie, / Który się w tym za nim starzy starzec w konopie…`; z blokadą `/ Pod stary za nim szerokiem w karczmach z pole wyprawę / I znowu i pierwszy wielkim, jak waścianku wstrzymał…`. Para (pętla, greedy): bez blokady `w tył za nim stało się za nim starzec, / Podniósł w pole w końcu starego za nim starzec, / Potem za nim starzec w końcu starego…`; z blokadą `w tył za nim stało się z pole. / Przecież wielkie spojrzał wyprawę wszystkich zwijać swej skrzydła…`. Para (A, T = 1,0, ziarno 0): bez blokady `…*gadia kady, zbytrowiczy, / Gdy Takie Tadeusza siedzą rzeczko go nadkrywa)…`; z blokadą `…*gadiarkadza nad rosów / Na liściem, co tocząc się waść, idzie, mówiąc, / Które chce ną drzwi i tego władnikieg*…` (początek identyczny do pierwszej zablokowanej trójki).

Wnioski:

- Model **nie powtórzył frazy z pętli** — ani w greedy, ani w próbkowaniu fraza „szumi las” nie wystąpiła w kontynuacji (0 wystąpień we wszystkich 8 próbach bez blokady). Zamiast tego greedy wpadł w **własną** pętlę („za nim starzec”, 84 powtórzone trójki), taką samą jak przy naturalnym początku A (62) — jest to atraktor modelu, a nie skutek zapętlonego promptu.
- Blokada **przerwała pętlę** greedy (84 → 0 i 62 → 0 powtórzonych trójek) i zmieniła tekst od momentu pierwszego zablokowanego znaku.
- Blokada **usuwa także naturalne powtórzenia**: przy T = 1,0 liczba powtórzonych trójek spadła z 5–12 do 0, mimo że w zwykłym polskim tekście częste trójki (np. spacja + „w” + spacja, końcówki typu „ego”) powtarzają się naturalnie w 150 znakach. Jest to widoczne w próbkach z blokadą jako dodatkowe zniekształcenia wyrazów (np. „władnikieg*” z urwaną końcówką, „zakkopie”, „Sędzniejszykiem”); nie liczyłem miary pisowni dla tych próbek, więc to obserwacja jakościowa — wyrazy nieistniejące występują też bez blokady.

## 4. Analiza i interpretacja

- **Mechanizm.** Generowanie jest autoregresyjne: w odróżnieniu od treningu (teacher forcing) model widzi własne wybory, więc pojedynczy nietrafiony znak zmienia kontekst kolejnych. Dlatego błędy kumulują się szczególnie przy T ≥ 1,5, gdzie ogon rozkładu zaczyna być losowany często.
- **Temperatura** wyznacza kompromis między wiernością a różnorodnością, co potwierdzają miary: wraz ze wzrostem T udział słów z korpusu spada monotonicznie (1,00 → 0,96 → 0,82–0,85 → 0,67–0,71 → 0,37–0,46 → 0,20–0,21), a odsetek unikalnych trójek rośnie (0,58 → 0,84 → 0,94–0,95 → 0,95–0,96 → 0,96–0,97 → 0,995–1,0). Niska temperatura i greedy dają poprawne słowa, lecz zapętlenia; wysoka — różnorodne, ale nieczytelne ciągi znaków. Wartość T = 2,0 nie przynosi nowej jakości względem 1,5, tylko dalszy rozpad (wielkie litery w środku wyrazów, losowa interpunkcja).
- **Filtry** (top-k = 5, top-p = 0,9 przy T = 1,0) obcinają ogon rozkładu bez zmiany temperatury i poprawiają pisownię względem T = 1,0 bez filtra, ale nie eliminują wyrazów nieistniejących. Na obu miarach jednocześnie lepszy od obu filtrów okazał się T = 0,8 bez filtra (słowa z korpusu 0,82–0,85 wobec 0,71–0,79 dla filtrów — z jednym wyjątkiem: top-p dla B, 0,883; unikalne trójki 0,94–0,95 wobec 0,87–0,92).
- **Ziarna.** Przy trzech ziarnach wnioski mają charakter jakościowy; ziarno determinuje początek kontynuacji i wspólne fragmenty między temperaturami, więc różne temperatury z tym samym ziarnem nie są niezależnymi próbami. Miary pomocnicze są przybliżone (150 znaków, słownik jednego dzieła, odcięte ostatnie słowo).
- **Długi początek.** Rekurencyjny model o stanie 256 jednostek, trenowany na oknach 100 znaków, bardzo słabo przenosi informację z początku okna: kontynuacje A i C były identyczne w 17 z 22 par. Tekst startowy ma też niewielki wpływ na temat — dla nietypowego początku B model przechodzi do stylu korpusu natychmiast, a przy T = 2,0 wszystkie trzy początki dają tę samą kontynuację (dominuje ziarno).
- **Ograniczenia:** mały korpus jednego autora (archaiczna polszczyzna, wiersz), model nie zna pojęć spoza korpusu (początek B), jedno przebieg generowania na ziarno, tylko 3 ziarna, miary pomocnicze nie oceniają gramatyki ani sensu. papuGaPT2 mimo płynności produkuje nieprawdziwe i niespójne treści, więc płynność i zgodność z faktami trzeba oceniać osobno.

## 5. Wnioski

1. Temperatura silnie steruje jakością próbek Char-RNN: greedy i T = 0,3 dają poprawne słowa, ale powtórzenia i zapętlenia (greedy: 0,58 unikalnych trójek), T = 0,8–1,0 dają wersowane teksty z częścią wyrazów nieistniejących, a T ≥ 1,5 rozpad pisowni (T = 2,0: 20–21% słów z korpusu, losowe wielkie litery i interpunkcja). Filtry top-k i top-p poprawiają pisownię względem T = 1,0, ale kosztem różnorodności.
2. Dodatkowy kontekst (początek C o długości SEKW) nie poprawił spójności tematycznej: kontynuacje A i C były identyczne w 17 z 22 par, a w pozostałych pięciu różnice nie wynikały z tematu dopisanego zdania. Model Char-RNN utrzymuje styl korpusu, ale nie temat tekstu startowego.
3. Char-RNN (666 tys. parametrów, jedna książka) tworzy tekst o strukturze wersowanej, ale bez sensu i z neologizmami; papuGaPT2 (124 mln parametrów, duży korpus, tokeny BPE) tworzy poprawnie zbudowane zdania i trzyma temat dla początku spoza korpusu (B), lecz dryfuje fabularnie (A) i halucynuje szczegóły (np. „Indianie w Afryce”, „Acustic Kenwood Sizzling F”).
4. **Ustawienie, którego użyłbym dla własnego modelu: T = 0,8 bez filtra.** Z przetestowanych ustawień daje najlepszy kompromis: udział słów z korpusu 0,82–0,85 (więcej niż T = 1,0, top-k i top-p) przy niemal pełnej różnorodności (0,94–0,95 unikalnych trójek), brak pętli typowych dla greedy, a próbki zachowują strukturę wersów. T = 0,3 daje lepszą pisownię (0,95–0,97), ale z wyraźnymi powtórzeniami słów i niższą różnorodnością (0,82–0,85). Nie testowałem kombinacji T = 0,8 z top-p = 0,9; to naturalny następny krok. Blokada trójek znaków jest przydatna jako zabezpieczenie przed pętlą greedy, ale przy próbkowaniu zniekształca naturalne powtórzenia, więc nie włączałbym jej domyślnie.
5. Kierunki poprawy: większy i bardziej zróżnicowany korpus, silniejsza regularyzacja i dłuższe okno treningowe (lepsza pamięć kontekstu), uśrednianie ocen z większej liczby ziaren, ocena pisowni słownikiem polskim zamiast słownikiem jednego dzieła.
