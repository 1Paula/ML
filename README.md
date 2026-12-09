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
flight_data_2024_sample.csv
  │
  ├──► Czyszczenie danych (duplikaty, loty odwołane/przekierowane, distance <= 0)
  ├──► Chronologiczny podział: Train (I–X 2024, N=8 212) | Test (XI–XII 2024, N=1 610)
  │
  ├──► [Pipeline Nadzorowany]
  │      ├── FlightFeatureEngineer (dep_hour, arr_hour, is_weekend, is_peak_season, scheduled_speed)
  │      ├── ColumnTransformer (SimpleImputer + StandardScaler | OneHotEncoder)
  │      └── Estymator (Regresja Logistyczna / Las Losowy / Gradient Boosting / Drzewo / k-NN)
  │
  ├──► [Pipeline Nienadzorowany]
  │      ├── FlightFeatureEngineer (6 cech operacyjnych rejsu)
  │      ├── ColumnTransformer (SimpleImputer + StandardScaler)
  │      └── Modele (k-means, GMM, Agglomerative, DBSCAN, PCA, Isolation Forest)
  │
  └──► [Ewaluacja, XAI (PFI) i Eksport Modelu (.joblib)]






## 📁 Repository Structure

```text
├── data/
│   ├── raw/               <- Immutable raw data source files
│   └── processed/         <- Cleaned, transformed data ready for modeling
├── models/                <- Serialized model pipelines and artifacts
├── notebooks/             <- Jupyter notebooks for EDA and experimentation
├── src/
│   ├── __init__.py
│   └── train.py           <- Automated training and evaluation pipeline
├── app/
│   └── app.py             <- Streamlit web dashboard for live inference
├── .gitignore             <- Pre-configured Git exclusion rules
├── requirements.txt       <- Python dependencies
└── README.md
```
# 🚀 Quickstart Guide
## 1. Clone the Repository
```Bash
git clone https://github.com/Olat1337/e2e-data-science-template.git
cd e2e-data-science-template
```
## 2. Set Up a Virtual Environment
macOS / Linux:
```Bash
python3 -m venv .venv
source .venv/bin/activate
```
Windows (PowerShell):
```Bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```
(If PowerShell execution policy blocks the script, run Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass).
## 3. Install Dependencies
```Bash
pip install --upgrade pip
pip install -r requirements.txt
```
## 4. Train the Model Pipeline
Run the automated data preparation and model training script:
```Bash
python src/train.py
```
This script will:
Verify or generate sample training data in data/raw/.
Fit a preprocessing and RandomForestRegressor pipeline.
Print validation metrics (R^2, MAE, RMSE).
Export the artifact to models/model_pipeline.joblib.
##5. Launch the Web Application
```Bash
streamlit run app/app.py
```
The application will open in your browser at http://localhost:8501.
# 🛠️ Customizing for Your Team Project
- Replace the Data: Place your CSV/Parquet files in data/raw/ or connect an API scraper in src/.
- Experiment in Notebooks: Use notebooks/ to clean data, engineer features, and compare models.
- Automate in src/train.py: Move your best data preparation steps and modeling code from notebooks into a reproducible Python pipeline.
- Build the UI in app/app.py: Customize input widgets and result visualizations to match your project domain.
