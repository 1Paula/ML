# ✈️ Predykcja opóźnień przylotów lotniczych w celu optymalizacji zasobów OCC

Kompleksowy projekt z zakresu **Uczenia Maszynowego w Biznesie**, łączący uczenie nadzorowane, uczenie nienadzorowane (segmentację i wykrywanie anomalii) oraz wyjaśnialną sztuczną inteligencję (XAI) w celu wsparcia decyzji operacyjnych w Centrum Kontroli Ruchu Lotniczego (OCC).

---

## 🎯 Problem biznesowy

Kierownik Operacyjny OCC na 24 godziny przed planowanym odlotem ($T - 24\text{h}$) dysponuje ograniczonym budżetem zasobów rezerwowych, który pozwala zabezpieczyć jedynie **10% rejsów o najwyższym ryzyku opóźnienia** (przydział zapasowych bramek, rezerwowych załóg oraz priorytetowej obsługi naziemnej).

* **Cel główny:** Maksymalizacja odsetka faktycznie opóźnionych przylotów ($\ge 15$ minut) wykrytych w górnym decylu ryzyka (**`Recall@10%`**), aby ograniczyć efekt kuli śnieżnej (kaskadowe opóźnienia kolejnych rotacji samolotów).
* **Zbiór danych:** *Flight Delay Dataset — 2024* (schemat raportowania U.S. DOT / BTS TranStats, `flight_data_2024_sample.csv`, 10 018 surowych obserwacji / 9 822 zrealizowanych lotów po oczyszczeniu).

---

## 🏗️ Architektura projektu i przepływ danych (`Pipeline`)

Projekt wykorzystuje hermetyzowane potoki `scikit-learn` (`BaseEstimator` + `TransformerMixin`), co eliminuje ryzyko wycieku danych (*data leakage*) pomiędzy zbiorami treningowym, walidacyjnym i testowym.

```text

data/raw/flight_data_2024_sample.csv
  │
  ├──► Data Cleaning (deduplication, removing cancelled/diverted & invalid distances)
  ├──► Chronological Split: Train (Jan–Oct 2024, N=8,212) | Test (Nov–Dec 2024, N=1,610)
  │
  ├──► [Supervised Pipeline]
  │      ├── FlightFeatureEngineer (dep_hour, arr_hour, is_weekend, is_peak_season, scheduled_speed)
  │      ├── ColumnTransformer (SimpleImputer + StandardScaler | OneHotEncoder)
  │      └── Classifiers (Logistic Regression, Random Forest, Gradient Boosting, Decision Tree, k-NN)
  │
  ├──► [Unsupervised Pipeline]
  │      ├── FlightFeatureEngineer (6 operational flight features)
  │      ├── ColumnTransformer (SimpleImputer + StandardScaler)
  │      └── Models (k-means, GMM, Agglomerative Clustering, DBSCAN, PCA, Isolation Forest)
  │
  └──► [Evaluation, XAI (PFI) & Serialization] ──► models/flight_delay_occ_pipelines.joblib

