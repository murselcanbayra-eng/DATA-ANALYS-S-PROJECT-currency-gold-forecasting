# 📈 Currency & Gold Price Forecasting
### A Machine Learning Approach — MIS 308 Data Science | OSTİM Technical University

---

## 📌 Project Overview

This project builds and deploys a **machine learning pipeline** to forecast:

- 🇺🇸 **USD/TRY** — US Dollar to Turkish Lira exchange rate
- 🇪🇺 **EUR/TRY** — Euro to Turkish Lira exchange rate
- 🥇 **Gold (USD/oz)** — Gold spot price in US Dollars

Historical daily data from **2020 to 2024** (sourced via `yfinance`) is used to train
**LSTM (Long Short-Term Memory)** neural networks. The trained models achieve high predictive
accuracy (R² up to 0.98) and are served through an interactive **Streamlit** web interface.

---

## 🗂️ Repository Structure

```
.
├── app.py                   # Streamlit web application (main entry point)
├── data.csv                 # Processed historical dataset (2020–2024)
├── data_preparation.ipynb   # Data download & feature engineering notebook
├── ml_models.ipynb          # Model training notebook (LSTM, RF, XGBoost)
├── model_results.csv        # Evaluation metrics for all trained models
├── model_usd_lstm.keras     # Trained LSTM model — USD/TRY
├── model_eur_lstm.keras     # Trained LSTM model — EUR/TRY
├── model_gold_lstm.keras    # Trained LSTM model — Gold
├── scaler_usd.pkl           # MinMaxScaler — USD/TRY
├── scaler_eur.pkl           # MinMaxScaler — EUR/TRY
├── scaler_gold.pkl          # MinMaxScaler — Gold
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## 🚀 How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** TensorFlow requires Python 3.9–3.11. It is recommended to use a virtual environment.

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

### 2. Launch the Streamlit app

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

### 3. Using the app

1. **Select an asset** (USD/TRY, EUR/TRY, or Gold) from the left sidebar
2. **Choose a forecast horizon** — 1 to 30 days ahead
3. Click **🔮 Run Forecast**
4. Explore the results:
   - Full historical price chart
   - Rolling LSTM forecast chart
   - Actual vs. Predicted comparison (last 30 days)
   - Model performance metrics table (MAE, RMSE, R²)

---

## 🧠 Model Architecture

| Property        | Detail                         |
|-----------------|--------------------------------|
| Architecture    | LSTM (Long Short-Term Memory)  |
| Input Window    | 30 consecutive trading days    |
| Input Shape     | `(1, 30, 1)`                   |
| Scaling         | MinMaxScaler `[0, 1]`          |
| Forecast Mode   | Rolling (iterative) prediction |
| Framework       | TensorFlow / Keras             |

### Performance Summary

| Asset         | MAE    | RMSE   | R²     |
|---------------|--------|--------|--------|
| USD/TRY       | 0.2672 | 0.3079 | 0.9502 |
| EUR/TRY       | 0.2555 | 0.3175 | 0.9566 |
| Gold (USD/oz) | 24.54  | 31.25  | 0.9798 |

---

## 👥 Team Members

| Student ID   | Name              |
|--------------|-------------------|
| 220106010    | Metin Özdoğan     |
| 220106011    | Mürselcan Bayrak  |
| 220106017    | Sabri Gündüz      |
| 230106038    | Burak Talu        |

---

## 📄 License

This project is developed for academic purposes as part of the **MIS 308 Data Science** course
at **OSTİM Technical University**.
