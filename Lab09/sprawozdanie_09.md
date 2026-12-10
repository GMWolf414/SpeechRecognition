# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 9 — Klasyfikacja tekstu i analiza sentymentu
**Autor / grupa:** Oskar Pietrzak / Gl.03
**Data:** 10.12.2026

## 1. Cel ćwiczenia

Sprawdzenie, czy model domenowy lepiej rozpoznaje sentyment w swojej domenie (finanse) i jak radzi sobie poza nią, w porównaniu z polskim modelem odniesienia na tych samych, ręcznie oznaczonych zdaniach.

## 2. Metoda i implementacja

**Narzędzia:** Python, Hugging Face Transformers (`pipeline`), scikit-learn, pandas, matplotlib; Google Colab.

**Zbiór testowy.** 30 własnych, krótkich zdań po polsku, wybrana domena: **finanse**.

| Część zbioru | Pozytywne | Neutralne | Negatywne | Razem |
|---|---|---|---|---|
| Ogólna (codzienne sytuacje poza finansami) | 5 | 5 | 5 | 15 |
| Domenowa (wiadomości finansowe o spółkach) | 5 | 5 | 5 | 15 |

Etykiety przypisałem ręcznie przed uruchomieniem modeli. Zdań trudnych jest 11 (z 30), rozłożonych na obie części (ogólna: 5, domenowa: 6), z czterema zjawiskami: negacja (4), ocena pośrednia (3), ironia (2), połączenie pochwały z krytyką (2).

**Instrukcja oznaczania.** W części ogólnej oceniam wydźwięk z perspektywy autora wypowiedzi (jego stosunek do opisywanej sytuacji). W części finansowej oceniam, czy informacja jest korzystna, obojętna czy niekorzystna dla opisywanej spółki i jej akcjonariuszy. Opinię mieszaną oznaczam według elementu przeważającego: w części ogólnej według ostatecznego wniosku autora (np. „zadowolony”), w finansowej według elementu bardziej istotnego dla wyniku spółki (np. spadek marży przeważa nad wzrostem przychodów). Neutralne jest zdanie podające fakt bez oceny albo bez wyraźnego wpływu na spółkę (także gdy zawiera negację, np. „kurs nie zmienił się”).

| # | Część | Zdanie | Etykieta ręczna | Trudność |
|---|---|---|---|---|
| 1 | ogólna | Obiad u babci był przepyszny, dokładka obowiązkowa. | pozytywny | — |
| 2 | ogólna | Dzisiejszy spacer nad rzeką świetnie poprawił mi humor. | pozytywny | — |
| 3 | ogólna | Kurier dostarczył paczkę przed czasem i był bardzo uprzejmy. | pozytywny | — |
| 4 | ogólna | Nie mogę narzekać, wizyta w serwisie poszła naprawdę sprawnie. | pozytywny | negacja |
| 5 | ogólna | Film miał kilka dłużyzn, ale zakończenie mnie oczarowało i wyszedłem z kina zadowolony. | pozytywny | pochwała z krytyką |
| 6 | ogólna | Autobus linii 15 odjeżdża z przystanku o 7:42. | neutralny | — |
| 7 | ogólna | Jutro w pracy mam spotkanie o dziesiątej w sali konferencyjnej. | neutralny | — |
| 8 | ogólna | W sobotę przeprowadzam się do mieszkania na trzecim piętrze. | neutralny | — |
| 9 | ogólna | Biblioteka jest czynna od poniedziałku do piątku. | neutralny | — |
| 10 | ogólna | Nie padało i nie świeciło słońce, niebo było po prostu zachmurzone. | neutralny | negacja |
| 11 | ogólna | Wspaniale, kolejny raz internet padł w środku ważnej rozmowy. | negatywny | ironia |
| 12 | ogólna | Obsługa w restauracji była bardzo wolna, a zupa przyszła zimna. | negatywny | — |
| 13 | ogólna | Hałas z sąsiedniego mieszkania nie pozwolił mi zasnąć przez całą noc. | negatywny | — |
| 14 | ogólna | Bateria w nowym telefonie trzyma tylko dwie godziny. | negatywny | ocena pośrednia |
| 15 | ogólna | Remont wyszedł fatalnie: płytki odpadają, a ściany są krzywe. | negatywny | — |
| 16 | finansowa | Spółka zwiększyła zysk netto o 25 proc. rok do roku i podniosła prognozę na cały rok. | pozytywny | — |
| 17 | finansowa | Zarząd zapowiedział wypłatę rekordowej dywidendy w tym roku. | pozytywny | — |
| 18 | finansowa | Spółka obniżyła zadłużenie o jedną trzecią, mimo że stopy procentowe poszły w górę. | pozytywny | ocena pośrednia |
| 19 | finansowa | Spółka podpisała pięcioletni kontrakt wart 300 mln zł z największym odbiorcą. | pozytywny | — |
| 20 | finansowa | Agencja ratingowa nie obniżyła oceny spółki, choć rynek spodziewał się cięcia. | pozytywny | negacja |
| 21 | finansowa | Walne zgromadzenie akcjonariuszy odbędzie się 14 czerwca w siedzibie spółki. | neutralny | — |
| 22 | finansowa | Spółka opublikuje raport kwartalny w przyszłym tygodniu. | neutralny | — |
| 23 | finansowa | Przychody wyniosły 120 mln zł wobec 120 mln zł w analogicznym okresie ubiegłego roku. | neutralny | — |
| 24 | finansowa | Rada nadzorcza powołała nowego członka zarządu odpowiedzialnego za finanse. | neutralny | — |
| 25 | finansowa | Kurs akcji nie zmienił się po publikacji komunikatu. | neutralny | negacja |
| 26 | finansowa | Spółka odnotowała stratę netto w wysokości 80 mln zł i wstrzymała wypłatę dywidendy. | negatywny | — |
| 27 | finansowa | Sprzedaż spadła o 18 proc., a zarząd obniżył prognozy na cały rok. | negatywny | — |
| 28 | finansowa | Brawo zarząd: po raz trzeci w tym roku obniżył prognozy wyników. | negatywny | ironia |
| 29 | finansowa | Spółka pochwaliła się wzrostem przychodów, ale marża spadła do najniższego poziomu od dekady. | negatywny | pochwała z krytyką |
| 30 | finansowa | Kara w wysokości 50 mln zł wyniesie niemal cały zeszłoroczny zysk spółki. | negatywny | ocena pośrednia |

**Modele.**

- referencyjny: `Voicelab/herbert-base-cased-sentiment` (HerBERT dostrojony na recenzjach i danych własnych),
- domenowy: `bardsai/finance-sentiment-pl-base` (polskie wiadomości finansowe),
- dla chętnych: zero-shot NLI `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, etykiety `pozytywny`/`neutralny`/`negatywny`, szablon `Wydźwięk tej wypowiedzi jest {}.`, `multi_label=False`.

**Mapowanie klas.** Nazwy klas odczytane z `model.config.id2label`: Voicelab — `{0: negative, 1: neutral, 2: positive}`; bardsai — `{0: positive, 1: neutral, 2: negative}`. Kolejność indeksów jest w obu modelach różna, dlatego mapowanie wykonuję po nazwach klas, nie po indeksach. Jawne mapowanie: `positive → pozytywny`, `neutral → neutralny`, `negative → negatywny`; etykieta spoza mapowania przerywa działanie notatnika. Kolejność klas we wszystkich macierzach i raportach: pozytywny, neutralny, negatywny; wiersze — etykiety ręczne, kolumny — predykcje.

```python
def klasyfikuj(p, zdania):
    wyniki = p(zdania, batch_size=16, truncation=True)
    etykiety = [w['label'].lower() for w in wyniki]
    brak = sorted(set(etykiety) - set(MAPA))
    if brak:
        raise ValueError(...)
    return [MAPA[e] for e in etykiety], [w['score'] for w in wyniki]
```

Metryki: `accuracy_score`, `f1_score(average='macro')`, `confusion_matrix`, `classification_report` (z `zero_division=0`).

## 3. Wyniki

### 3.1 Cały zbiór (30 zdań)

| Model | Trafienia | Accuracy | Macro-F1 |
|---|---|---|---|
| Voicelab (referencyjny) | 22/30 | 0,733 | 0,735 |
| bardsai finance (domenowy) | 22/30 | 0,733 | 0,729 |

Macierze pomyłek (wiersze: etykieta ręczna, kolumny: predykcja; kolejność: pozytywny, neutralny, negatywny); rysunek: `macierze_pomylek.png`.

**Voicelab**

| | pred: pozytywny | pred: neutralny | pred: negatywny |
|---|---|---|---|
| ręcznie: pozytywny | 8 | 2 | 0 |
| ręcznie: neutralny | 2 | 8 | 0 |
| ręcznie: negatywny | 2 | 2 | 6 |

| Klasa | Precision | Recall | F1 | Liczność |
|---|---|---|---|---|
| pozytywny | 0,667 | 0,800 | 0,727 | 10 |
| neutralny | 0,667 | 0,800 | 0,727 | 10 |
| negatywny | 1,000 | 0,600 | 0,750 | 10 |

**bardsai finance**

| | pred: pozytywny | pred: neutralny | pred: negatywny |
|---|---|---|---|
| ręcznie: pozytywny | 8 | 1 | 1 |
| ręcznie: neutralny | 1 | 9 | 0 |
| ręcznie: negatywny | 0 | 5 | 5 |

| Klasa | Precision | Recall | F1 | Liczność |
|---|---|---|---|---|
| pozytywny | 0,889 | 0,800 | 0,842 | 10 |
| neutralny | 0,600 | 0,900 | 0,720 | 10 |
| negatywny | 0,833 | 0,500 | 0,625 | 10 |

### 3.2 Części zbioru osobno (po 15 zdań)

| Część | Model | Trafienia / zdań | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Ogólna | Voicelab | 12/15 | 0,800 | 0,794 |
| Ogólna | bardsai finance | 11/15 | 0,733 | 0,725 |
| Domenowa (finanse) | Voicelab | 10/15 | 0,667 | 0,672 |
| Domenowa (finanse) | bardsai finance | 11/15 | 0,733 | 0,731 |

Uzupełniająco — zdania trudne i pozostałe:

| Grupa | Model | Trafienia / zdań | Accuracy | Macro-F1 |
|---|---|---|---|---|
| trudne | Voicelab | 7/11 | 0,636 | 0,635 |
| trudne | bardsai finance | 7/11 | 0,636 | 0,643 |
| pozostałe | Voicelab | 15/19 | 0,789 | 0,803 |
| pozostałe | bardsai finance | 15/19 | 0,789 | 0,787 |

### 3.3 Zero-shot NLI (dla chętnych)

| Model | Trafienia | Accuracy | Macro-F1 |
|---|---|---|---|
| Voicelab | 22/30 | 0,733 | 0,735 |
| bardsai finance | 22/30 | 0,733 | 0,729 |
| zero-shot mDeBERTa | 19/30 | 0,633 | 0,605 |

Macierz zero-shot: pozytywny → 7 / 1 / 2; neutralny → 3 / 3 / 4; negatywny → 1 / 0 / 9 (kolejność kolumn: pozytywny, neutralny, negatywny). Recall: 0,70 / **0,30** / 0,90; precision: 0,64 / 0,75 / 0,60.

Dwa zdania, dla których zero-shot różni się od co najmniej jednego klasyfikatora:

- *„Obsługa w restauracji była bardzo wolna, a zupa przyszła zimna.”* (ręcznie: negatywny) — zero-shot: **negatywny** (0,54), Voicelab: neutralny, bardsai: neutralny. Zero-shot trafił tam, gdzie oba klasyfikatory zawiodły; zdanie opisuje niedogodności bez słów oceniających — możliwe, że NLI łatwiej wywodzi z nich „negatywny” niż klasyfikatory (hipoteza, nie sprawdzałem).
- *„Zarząd zapowiedział wypłatę rekordowej dywidendy w tym roku.”* (ręcznie: pozytywny) — zero-shot: **negatywny** (0,99), Voicelab: neutralny, bardsai: pozytywny. Pewna, ale błędna predykcja zero-shot; z samego tekstu nie widać, dlaczego (możliwe: skojarzenie „wypłata” z odpływem pieniędzy) — to hipoteza, której nie sprawdzałem.

Zdań z różnicą jest w sumie 17 (wszystkie w notatniku). Zero-shot zbyt często oznacza zdania neutralne jako negatywne (4 z 10: rozkład jazdy autobusu, spotkanie, „nie padało…”, walne zgromadzenie; wszystkie z niską pewnością 0,38–0,58).

### 3.4 Tabela ze zdaniami i predykcjami

✗ oznacza błąd względem etykiety ręcznej. Pełna tabela z wartościami `score` w pliku `lab09_wyniki.csv`.

| # | Zdanie | Część | Ręcznie | Voicelab | bardsai | zero-shot | Trudność |
|---|---|---|---|---|---|---|---|
| 0 | Obiad u babci był przepyszny, dokładka obowiązkowa. | ogólna | poz. | poz. | poz. | neg. ✗ | — |
| 1 | Dzisiejszy spacer nad rzeką świetnie poprawił mi humor. | ogólna | poz. | poz. | poz. | poz. | — |
| 2 | Kurier dostarczył paczkę przed czasem i był bardzo uprzejmy. | ogólna | poz. | poz. | neut. ✗ | poz. | — |
| 3 | Nie mogę narzekać, wizyta w serwisie poszła naprawdę sprawnie. | ogólna | poz. | poz. | poz. | poz. | negacja |
| 4 | Film miał kilka dłużyzn, ale zakończenie mnie oczarowało i wyszedłem z kina zadowolony. | ogólna | poz. | poz. | poz. | poz. | pochwała z krytyką |
| 5 | Autobus linii 15 odjeżdża z przystanku o 7:42. | ogólna | neut. | neut. | neut. | neg. ✗ | — |
| 6 | Jutro w pracy mam spotkanie o dziesiątej w sali konferencyjnej. | ogólna | neut. | neut. | neut. | neg. ✗ | — |
| 7 | W sobotę przeprowadzam się do mieszkania na trzecim piętrze. | ogólna | neut. | neut. | neut. | neut. | — |
| 8 | Biblioteka jest czynna od poniedziałku do piątku. | ogólna | neut. | poz. ✗ | neut. | poz. ✗ | — |
| 9 | Nie padało i nie świeciło słońce, niebo było po prostu zachmurzone. | ogólna | neut. | neut. | neut. | neg. ✗ | negacja |
| 10 | Wspaniale, kolejny raz internet padł w środku ważnej rozmowy. | ogólna | neg. | poz. ✗ | neut. ✗ | poz. ✗ | ironia |
| 11 | Obsługa w restauracji była bardzo wolna, a zupa przyszła zimna. | ogólna | neg. | neut. ✗ | neut. ✗ | neg. | — |
| 12 | Hałas z sąsiedniego mieszkania nie pozwolił mi zasnąć przez całą noc. | ogólna | neg. | neg. | neg. | neg. | — |
| 13 | Bateria w nowym telefonie trzyma tylko dwie godziny. | ogólna | neg. | neg. | neut. ✗ | neg. | ocena pośrednia |
| 14 | Remont wyszedł fatalnie: płytki odpadają, a ściany są krzywe. | ogólna | neg. | neg. | neg. | neg. | — |
| 15 | Spółka zwiększyła zysk netto o 25 proc. rok do roku i podniosła prognozę na cały rok. | finansowa | poz. | poz. | poz. | poz. | — |
| 16 | Zarząd zapowiedział wypłatę rekordowej dywidendy w tym roku. | finansowa | poz. | neut. ✗ | poz. | neg. ✗ | — |
| 17 | Spółka obniżyła zadłużenie o jedną trzecią, mimo że stopy procentowe poszły w górę. | finansowa | poz. | poz. | poz. | poz. | ocena pośrednia |
| 18 | Spółka podpisała pięcioletni kontrakt wart 300 mln zł z największym odbiorcą. | finansowa | poz. | poz. | poz. | poz. | — |
| 19 | Agencja ratingowa nie obniżyła oceny spółki, choć rynek spodziewał się cięcia. | finansowa | poz. | neut. ✗ | neg. ✗ | neut. ✗ | negacja |
| 20 | Walne zgromadzenie akcjonariuszy odbędzie się 14 czerwca w siedzibie spółki. | finansowa | neut. | neut. | neut. | neg. ✗ | — |
| 21 | Spółka opublikuje raport kwartalny w przyszłym tygodniu. | finansowa | neut. | neut. | neut. | neut. | — |
| 22 | Przychody wyniosły 120 mln zł wobec 120 mln zł w analogicznym okresie ubiegłego roku. | finansowa | neut. | poz. ✗ | poz. ✗ | poz. ✗ | — |
| 23 | Rada nadzorcza powołała nowego członka zarządu odpowiedzialnego za finanse. | finansowa | neut. | neut. | neut. | poz. ✗ | — |
| 24 | Kurs akcji nie zmienił się po publikacji komunikatu. | finansowa | neut. | neut. | neut. | neut. | negacja |
| 25 | Spółka odnotowała stratę netto w wysokości 80 mln zł i wstrzymała wypłatę dywidendy. | finansowa | neg. | neg. | neut. ✗ | neg. | — |
| 26 | Sprzedaż spadła o 18 proc., a zarząd obniżył prognozy na cały rok. | finansowa | neg. | neg. | neg. | neg. | — |
| 27 | Brawo zarząd: po raz trzeci w tym roku obniżył prognozy wyników. | finansowa | neg. | poz. ✗ | neg. | neg. | ironia |
| 28 | Spółka pochwaliła się wzrostem przychodów, ale marża spadła do najniższego poziomu od dekady. | finansowa | neg. | neut. ✗ | neg. | neg. | pochwała z krytyką |
| 29 | Kara w wysokości 50 mln zł wyniesie niemal cały zeszłoroczny zysk spółki. | finansowa | neg. | neg. | neut. ✗ | neg. | ocena pośrednia |

## 4. Analiza i interpretacja

**Przypadki błędne i rozbieżne**

| # | Zdanie | Ręcznie | Voicelab | bardsai | zero-shot | Możliwa przyczyna |
|---|---|---|---|---|---|---|
| 10 | Wspaniale, kolejny raz internet padł w środku ważnej rozmowy. (ironia) | negatywny | pozytywny (0,96) | neutralny (1,00) | pozytywny (0,98) | Ironia: słowo „wspaniale” niesie pozytywny sygnał leksykalny, a negatywny sens wynika dopiero z opisu awarii. Zawiodły wszystkie trzy modele, żaden nie uznał zdania za negatywne. |
| 27 | Brawo zarząd: po raz trzeci w tym roku obniżył prognozy wyników. (ironia) | negatywny | pozytywny (0,99) | negatywny (1,00) | negatywny (0,97) | Ta sama konstrukcja co wyżej, ale model domenowy trafia: „obniżył prognozy” jest silnym sygnałem negatywnym w wiadomościach o spółkach. Voicelab (recenzje) ufa „Brawo” (hipoteza: nie zna wagi „obniżenia prognoz”). W tej próbie ironia daje więc przeciwny wynik dla modelu domenowego w finansach (trafia) i poza nimi (pudło), choć to po jednym zdaniu. |
| 19 | Agencja ratingowa nie obniżyła oceny spółki, choć rynek spodziewał się cięcia. (negacja) | pozytywny | neutralny (0,70) | negatywny (1,00) | neutralny (0,86) | Negacja i perspektywa: korzyść wynika z niespełnienia oczekiwań rynku. bardsai reaguje na „obniżyła” i „cięcia” (pewnie, ale błędnie); pozostałe modele wybierają neutralny. Etykieta jest też dyskusyjna (zdanie można odczytać jako neutralne), co zaznaczam jako ograniczenie. |
| 25 | Spółka odnotowała stratę netto w wysokości 80 mln zł i wstrzymała wypłatę dywidendy. | negatywny | negatywny (0,71) | neutralny (1,00) | negatywny (0,99) | Jednoznacznie niekorzystna informacja, a model domenowy ocenił ją jako neutralną z pełną pewnością. Przyczyny nie sprawdzałem; możliwe, że rzeczowy ton komunikatu giełdowego bierze górę nad treścią. Podobnie w zdaniu 29 (kara 50 mln zł) i 13 (bateria). |
| 22 | Przychody wyniosły 120 mln zł wobec 120 mln zł w analogicznym okresie ubiegłego roku. | neutralny | pozytywny (0,92) | pozytywny (1,00) | pozytywny | Modele nie porównują liczb (brak zmiany); schemat „przychody wyniosły … wobec … w analogicznym okresie” jest typowy dla wyników, a częściej dotyczy wzrostów. Etykieta „neutralny” też jest dyskusyjna (brak wzrostu można uznać za niekorzystny). |

Ponadto: zdanie 8 („Biblioteka jest czynna od poniedziałku do piątku”, neutralny) Voicelab uznał za pozytywne (0,84) — hipoteza: informacja o dostępności usługi bywa w recenzjach częścią pozytywnej oceny.

**Trudne zdania trafione przez oba klasyfikatory** (5): „Nie mogę narzekać…” (negacja, pozytywny), „Film miał kilka dłużyzn, ale… zadowolony” (pochwała z krytyką), „Nie padało i nie świeciło słońce…” (negacja, neutralny), „Spółka obniżyła zadłużenie o jedną trzecią, mimo że stopy… w górę” (ocena pośrednia), „Kurs akcji nie zmienił się…” (negacja, neutralny). W tych zdaniach wydźwięk jest zbieżny z wyraźnymi słowami („zadowolony”, „obniżyła zadłużenie”) albo negacja dotyczy zdarzeń, a nie oceny; to hipoteza, bo nie badałem uwagi modeli.

**Który model na której części.** W części ogólnej lepszy jest Voicelab (12/15 wobec 11/15), w finansowej bardsai (11/15 wobec 10/15). Każda z różnic to jedno zdanie (6,7 pkt proc.), a na całości oba modele mają po 22/30 (0,733), macro-F1 0,735 vs 0,729. Voicelab traci przy przejściu do finansów 2 zdania (0,800 → 0,667), bardsai ma w obu częściach tyle samo (11/15, 0,733).

**Jakie klasy mylą.** Voicelab: błędy rozłożone symetrycznie (po 2 pomyłki pozytywny↔neutralny i negatywny→pozytywny/neutralny); jego klasa negatywna ma precision 1,00, ale recall 0,60 — nie zgłasza fałszywych negatywów, ale pomija część negatywnych (w tym ironię). bardsai: jedyny istotny wzorzec to **negatywny → neutralny** (5 z 10 negatywnych zdań, recall 0,50, precision klasy neutralnej tylko 0,60); neutralne zdania rozpoznaje najlepiej (recall 0,90). Zero-shot: pomija klasę neutralną (recall 0,30) i przesadnie przypisuje negatywną (recall 0,90, precision 0,60).

**Zjawiska.** Ironia: Voicelab 0/2, bardsai 1/2 (tylko finansowa), zero-shot 1/2 (tylko finansowa). Ocena pośrednia: Voicelab 3/3, bardsai 1/3 (zdania 13 i 29 jako neutralne). Negacja (4 zdania): oba klasyfikatory trafiają 3/4, wspólnie pudłując zdanie 19. Pochwała z krytyką: Voicelab 1/2 (pudło w finansowym), bardsai 2/2. Są to liczby z 2–4 zdań na zjawisko, więc mają charakter ilustracyjny.

**Czy specjalizacja pomogła.** Na tym zbiorze nie ma dowodu, że tak: model domenowy wygrywa o jedno zdanie w finansach i przegrywa o jedno poza domeną, przy równym wyniku łącznym. Co ważniejsze, jego błędy są inne, nie mniej liczne — pomija wyraźne negatywy (także w finansach: zdania 25 i 29) i myli się na zdaniach „oczywistych”, co jest zaskakujące dla modelu dostrojonego do wiadomości o spółkach; Voicelab natomiast myli ironię. Wspólnie oba modele mylą się tylko na 4 zdaniach (10, 11, 19, 22), a każdy z osobna jest jedynym błędnym na kolejnych 4; gdyby dało się za każdym razem wybrać właściwy model, wynik wyniósłby 26/30, ale to górne ograniczenie bez realnego sposobu wyboru.

**Wielkość próby.** 30 zdań (po 10 na klasę, po 15 w części) to bardzo mało: jedno zdanie zmienia accuracy całości o 3,3 pkt proc., a części o 6,7 pkt proc.; przybliżony 95% przedział ufności dla accuracy 0,733 przy n = 30 to ok. ±16 pkt proc. Różnice 22 vs 22 oraz 12 vs 11 i 10 vs 11 są więc w granicach szumu; nawet różnica 22 vs 19 między klasyfikatorami a zero-shot (3 zdania) nie jest rozstrzygająca. Dodatkowo zdania napisałem sam, 37% z nich to zdania trudne, a część etykiet (19, 22) jest dyskusyjna.

## 5. Wnioski

1. Oba klasyfikatory osiągnęły to samo: 22/30 trafień (accuracy 0,733), macro-F1 0,735 (Voicelab) i 0,729 (bardsai); zero-shot mDeBERTa był gorszy (19/30, macro-F1 0,605) głównie przez niskie recall klasy neutralnej (0,30).
2. Specjalizacja w finansach nie dała mierzalnej przewagi: bardsai ma o jedno trafienie więcej w części finansowej (11 vs 10) i o jedno mniej w ogólnej (11 vs 12). Przy 15 zdaniach w części taka różnica to jedno zdanie i nie pozwala wnioskować o skuteczności specjalizacji. Zauważalny jest natomiast odmienny profil błędów: model domenowy myli negatywne z neutralnymi (5 z 10), referencyjny — ironię (2/2) i neutralne informacje o usługach.
3. Najtrudniejsze były ironia (zdanie 10 pomylili wszyscy), zdania o wiadomościach wymagających perspektywy spółki (19, 22) oraz ocena pośrednia dla modelu domenowego; najłatwiejsze — zdania z wyraźnymi słowami oceniającymi lub faktami bez oceny.
4. Kierunki poprawy: większy i bardziej zróżnicowany zbiór (setki zdań), kilku annotatorów i miara zgodności (np. kappa Cohena), przedziały ufności lub test dla par (np. McNemara) zamiast samych różnic liczby trafień, osobna analiza progu pewności (score) i łączenie modeli.
