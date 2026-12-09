# ✈️ Predykcja opóźnień przylotów lotniczych w celu optymalizacji zasobów OCC

Kompleksowy projekt z zakresu **Uczenia Maszynowego w Biznesie**, łączący uczenie nadzorowane, uczenie nienadzorowane (segmentację i wykrywanie anomalii) oraz wyjaśnialną sztuczną inteligencję (XAI) w celu wsparcia decyzji operacyjnych w Centrum Kontroli Ruchu Lotniczego (OCC).

---

## 🎯 Problem biznesowy i cel

Kierownik Operacyjny OCC na 24 godziny przed planowanym odlotem ($T - 24\text{h}$) dysponuje ograniczonym budżetem zasobów rezerwowych, który pozwala zabezpieczyć jedynie **10% rejsów o najwyższym ryzyku opóźnienia** (przydział zapasowych bramek, rezerwowych załóg oraz priorytetowej obsługi naziemnej).

* **Odbiorca i moment decyzji:** Kierownik Operacyjny OCC, godz. 18:00 dnia poprzedzającego operacje ($T - 24\text{h}$).
* **Główna miara sukcesu (`Recall@10%`):** Maksymalizacja odsetka faktycznie opóźnionych przylotów ($\ge 15$ minut) wykrytych w górnym decylu ryzyka, aby zapobiec kaskadowym opóźnieniom kolejnych rotacji samolotów (*efekt kuli śnieżnej*).

---

## 📊 Zbiór danych

* **Źródło:** *Flight Delay Dataset — 2024* (schemat raportowania U.S. DOT / Bureau of Transportation Statistics – BTS TranStats, repozytorium Kaggle).
* **Jednostka obserwacji i okres:** Pojedynczy wiersz oznacza jeden zaplanowany krajowy rejs pasażerski w USA w okresie **styczeń–grudzień 2024 r.**
* **Czyszczenie danych:** Z surowych **10 018 rekordów** usunięto 18 dokładnych duplikatów, 175 lotów odwołanych lub przekierowanych (`cancelled=1` / `diverted=1`) oraz 3 rekordy z błędnym ujemnym dystansem. Ostateczna próba liczy **9 822 zrealizowane loty** (odsetek opóźnień $\ge 15\text{ min}$: **24,27%**).

---

## 📁 Struktura repozytorium

```text
├── data/
│   ├── raw/               <- Surowe, niemodyfikowane dane źródłowe (flight_data_2024_sample.csv)
│   └── processed/         <- Oczyszczone i podzielone zbiory gotowe do modelowania
├── models/                <- Zapisane potoki predykcyjne i artefakty (.joblib)
├── notebooks/             <- Notatniki Jupyter do eksploracji danych (EDA) i eksperymentów
├── src/
│   ├── __init__.py
│   └── train.py           <- Zautomatyzowany potok treningu, walidacji, XAI i ewaluacji
├── app/
│   └── app.py             <- Interaktywny dashboard webowy (Streamlit) do predykcji na żywo
├── .gitignore             <- Reguły wykluczeń dla systemu kontroli wersji Git
├── requirements.txt       <- Lista wymaganych bibliotek Pythona
└── README.md              <- Dokumentacja projektu
——
## 🏗️ Architektura modelu (Pipeline)
Wszystkie kroki przetwarzania wstępnego, inżynierii cech, imputacji oraz skalowania zostały zamknięte wewnątrz obiektów sklearn.pipeline.Pipeline (z własnym transformatorem FlightFeatureEngineer), co całkowicie eliminuje ryzyko wycieku danych (data leakage) podczas walidacji krzyżowej.
data/raw/flight_data_2024_sample.csv
  │
  ├──► Czyszczenie rekordów (duplikaty, loty odwołane/przekierowane, distance <= 0)
  ├──► Chronologiczny podział: Train (I–X 2024, N=8 212) | Test (XI–XII 2024, N=1 610)
  │
  ├──► [Pipeline Nadzorowany]
  │      ├── FlightFeatureEngineer (dep_hour, arr_hour, is_weekend, is_peak_season, scheduled_speed)
  │      ├── ColumnTransformer (SimpleImputer + StandardScaler | OneHotEncoder)
  │      └── Algorytmy (Regresja Logistyczna, Las Losowy, Gradient Boosting, Drzewo Decyzyjne, k-NN)
  │
  ├──► [Pipeline Nienadzorowany]
  │      ├── FlightFeatureEngineer (6 cech operacyjnych rejsu)
  │      ├── ColumnTransformer (SimpleImputer + StandardScaler)
  │      └── Algorytmy (k-means, GMM, Klasteryzacja hierarchiczna, DBSCAN, PCA, Isolation Forest)
  │
  └──► [Ewaluacja, XAI (PFI) i Eksport Modelu] ──► models/flight_delay_occ_pipelines.joblib
———
## 📈 Główne wyniki (Zbiór testowy: listopad–grudzień 2024, N = 1\,610)
| Podejście | Recall@10% | Precision@10% | ROC-AUC |
|---|---|---|---|
| Losowy wybór 10% rejsów | 10,0% | 28,2% | 0,500 |
| Prognoza bazowa (historyczna częstość carrier + origin) | 15,4% | 43,5% | 0,582 |
| Regresja Logistyczna (C = 0{,}2) | 17,8% | 50,3% | 0,664 |
 * Zysk operacyjny: Wybrany model wykrywa 81 z 454 opóźnionych lotów w ramach sztywnego limitu 161 interwencji (+78% skuteczności względem losowania oraz +15,6% relatywnie względem dotychczasowej heurystyki biznesowej OCC).
 * Segmentacja i XAI: Klasteryzacja k-means (k=4, silhouette = 0,249) wyodrębniła 4 profile rejsów — model najskuteczniej zabezpiecza loty w szczycie sezonowym (Klaster 3), podczas gdy największa liczba przeoczeń (71 lotów) dotyczy rejsów średniodystansowych poza szczytem (Klaster 2). Analiza Permutation Feature Importance (PFI) potwierdziła, że najważniejszymi czynnikami ryzyka są godzina wylotu (dep_hour), przewoźnik (op_unique_carrier) oraz lotnisko wylotu (origin).
## 🚀 Instrukcja uruchomienia
1. Przygotowanie środowiska
git clone <adres-repozytorium>
cd <nazwa-katalogu>
python -m venv .venv
source .venv/bin/activate  # W systemie Windows: .venv\Scripts\activate
pip install -r requirements.txt

2. Uruchomienie potoku treningowego i ewaluacji
Umieść plik źródłowy w data/raw/flight_data_2024_sample.csv i uruchom:
python -m src.train

Skrypt automatycznie oczyści dane (zapisując przetworzone zbiory w data/processed/), przeprowadzi 5-krotną walidację chronologiczną (TimeSeriesSplit), oceni model na zbiorze testowym, wykona segmentację oraz analizę XAI i zapisze gotowy artefakt w models/flight_delay_occ_pipelines.joblib.
3. Uruchomienie aplikacji webowej (Streamlit)
streamlit run app/app.py

## 📌 Ograniczenia i dalszy rozwój
 * Ograniczenia danych: Model korzysta wyłącznie z informacji rozkładowych dostępnych na 24 godziny przed odlotem (brak prognoz pogody w czasie rzeczywistym oraz numeru rejestracyjnego konkretnego samolotu Tail Number).
 * Rekomendacja wdrożeniowa: Przed pełnym uruchomieniem zaleca się 4-tygodniowy test A/B na wybranych lotniskach przesiadkowych (EWR, JFK, ORD) w celu pomiaru faktycznej redukcji czasu opóźnień wtórnych.

