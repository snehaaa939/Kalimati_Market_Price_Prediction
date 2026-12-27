# Kalimati Market Price Prediction

The main objective of this project is to analyze historical fruit and vegetable price data from the Kalimati Market (Kathmandu, Nepal) and build a machine learning system that predicts the daily average price of each commodity for the next seven days. The forecasts are evaluated on past dates and compared with a simple baseline. They are made available through an interactive Streamlit web application, where users can select a commodity and a forecasting model, and view the predicted prices for the next seven days.

## App Preview

### Forecast table for a commodity
![Forecast page](screenshots/app_forecast.png)

### Choosing the forecasting model, with the forecast chart
![Model selector and chart](screenshots/app_model_selector.png)

### Commodity without a recent record
![No forecast page](screenshots/app_no_forecast.png)

## Project Objective

Build a regression model that predicts the daily average price (`Average`) of each commodity for the next seven days.

- One global regression model is used for all commodities.
- `Commodity` and `Unit` (Kg, Dozen, Piece) are model features. Prices in different units are never treated as equivalent.
- Seven separate daily prices are predicted, not one weekly average.
- Forecasts are generated **recursively**: each predicted price is added to the history before the next day is predicted. No future actual prices are used.

## Dataset

- **Source:** Kalimati Tarkari Dataset, [Open Data Nepal](https://opendatanepal.com/dataset/kalimati-tarkari-dataset)
- **Data provider:** Kalimati Fruits and Vegetable Market Development Board
- **License:** Creative Commons Attribution (CC BY)

Two original CSV files were combined:

| File | Period |
|---|---|
| `kalimati_dataset_1.csv` | June 2013 to May 2021 |
| `kalimati_dataset_2.csv` | May 2021 to September 2023 |

Combined dataset: 280,939 rows, 136 commodities, from 2013-06-16 to 2023-09-28.
135 invalid records (all Asparagus: zero or negative prices, or an inconsistent Minimum/Maximum/Average) were removed, leaving **280,804 rows**. Missing dates are never filled with invented prices.

## Exploratory Data Analysis

Prices follow a repeating pattern during the year and also rise over time. For example, the monthly average price of Tomato Big (Nepali) goes up and down every year, and its peaks are higher in recent years. This is why calendar features (`Year`, `Month`, `DayOfWeek`) and recent price history are used as model inputs.

![Monthly average price trend of Tomato Big (Nepali)](screenshots/eda_price_trend.png)

## Methodology

1. **Data preparation and EDA** (`01_Data_Preparation_EDA.ipynb`): loading, unit and date checks, merging the two datasets, validation and exploratory analysis.
2. **Feature engineering** (`02_Machine_Learning.ipynb`):

   | Feature | Meaning |
   |---|---|
   | `Commodity`, `Unit` | Categorical features (one-hot encoded) |
   | `Year`, `Month`, `DayOfWeek` | Calendar features |
   | `Previous_Average` | Price at the previous available record |
   | `Days_Since_Last_Record` | Days since the previous record |
   | `Previous_3_Observations_Avg` | Mean of the previous 3 records |
   | `Lag_7_Average` | Price 7 records back |

   `Minimum` and `Maximum` are not used, because they are not available for future dates. Lag features use previous *available* records, not necessarily previous calendar days.
3. **Chronological split** (no shuffling): training 2013-06-26 to 2021-10-01 (208,548 rows), testing 2021-10-02 to 2023-09-28 (71,304 rows).
4. **Models:** Naive Baseline (previous price), Linear Regression, Random Forest (100 trees) and Decision Tree (`max_depth=12`, `min_samples_leaf=20`). The Decision Tree was also trained to predict the *price change* from the previous price (the "change model").
5. **Evaluation:** overall metrics, per-commodity MAE, percentage error, and a recursive seven-day backtest on past dates.

## Results

### One-step-ahead results (same chronological test set)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive Baseline (previous price) | **6.9695** | 18.9944 | 0.9764 |
| Linear Regression | 7.8580 | **18.8044** | **0.9769** |
| Decision Tree (predicts price change) | 7.5369 | 19.3760 | 0.9754 |
| Decision Tree (predicts price) | 8.4952 | 26.3622 | 0.9545 |
| Random Forest | 9.2190 | 27.8785 | 0.9492 |

**Per-commodity findings:** among the Naive Baseline, Linear Regression and the Decision Tree (change), the Naive Baseline had the lowest MAE for 125 of 133 commodities. The median error was about 7 to 8% of the price for all three models. The largest errors in rupees occurred for expensive commodities (Asparagus, Mint, Parsley), and the largest percentage errors for volatile commodities such as Water Melon and Coriander Green.

### Seven-day recursive forecast (backtest)

Forecasts were made from 8 past cutoff dates (every three months from 2021-12-31 to 2023-09-20), using only records available up to each cutoff. The corrected backtest produced **5,346 evaluation rows** across 8 cutoff dates and 7 forecast horizons. Values are the mean absolute error (MAE) in rupees.

| Forecast day | Naive | Linear Regression | Decision Tree (change) |
|---|---:|---:|---:|
| Day 1 | 6.22 | 6.59 | 6.64 |
| Day 2 | 9.07 | 9.26 | 9.53 |
| Day 3 | 11.15 | 11.25 | 11.63 |
| Day 4 | 11.75 | 12.17 | 12.38 |
| Day 5 | 12.28 | 12.66 | 12.88 |
| Day 6 | 14.15 | 14.35 | 14.64 |
| Day 7 | 16.41 | 16.78 | 16.73 |
| **Overall MAE** | **11.50** | **11.79** | **11.99** |

### Final model

**Linear Regression** was selected as the final model because it had the lowest seven-day error of the trained models, the best RMSE and R² in the one-step evaluation, and it is simple, fast and easy to explain. It is the default model in the app.

The evaluation results above come from models trained only on data before 2021-10-02. For the app, Linear Regression and the Decision Tree (change model) were refitted on all 279,852 available rows with the same settings, and saved as `models/final_linear_regression.joblib` and `models/final_decision_tree_change.joblib`.

## Streamlit Application

The app (`app/app.py`):

1. loads the saved models and the cleaned price history;
2. lets the user select a commodity;
3. lets the user select the forecasting model:
   - **Naive Baseline (Previous Price):** repeats the latest recorded price for all seven days;
   - **Linear Regression** (default): predicts the price directly;
   - **Decision Tree (Change Model):** predicts the change from the previous price and adds it to the previous price;
4. shows the unit, the last recorded date and the latest recorded prices;
5. shows the predicted prices for the next seven days in a table and a chart, with the selected model's name;
6. shows a note that the forecasts are estimates.

All three models forecast recursively, using the previous predicted price to build the next day's features. Predicted prices are never allowed to be negative. If a commodity's last record is more than 7 days before the end of the dataset, the app shows its latest prices and a message, but no forecast.

## How to Run
The project was developed and tested with Python 3.14.2 on Windows.
```bash
git clone https://github.com/snehaaa939/Kalimati_Market_Price_Prediction.git
cd Kalimati_Market_Price_Prediction

python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

streamlit run app/app.py
```

To reproduce the analysis, open the notebooks in `notebooks/` in order (`01_...` then `02_...`). Training the Random Forest in notebook 02 takes about 37 minutes.

## Project Structure

```
Kalimati_Market_Price_Prediction/
├── app/
│   └── app.py                              # Streamlit application
├── data/
│   ├── raw/                                # Original datasets
│   └── processed/                          # Prepared and cleaned data
├── models/
│   ├── final_linear_regression.joblib
│   └── final_decision_tree_change.joblib
├── notebooks/
│   ├── 01_Data_Preparation_EDA.ipynb
│   └── 02_Machine_Learning.ipynb
├── screenshots/
├── requirements.txt
└── README.md
```

## Limitations

- No trained model clearly beat the simple Naive Baseline (previous price) in these tests. The models are close to the baseline, and the baseline gives a flat line for seven days, which is why trained models are offered in the app.
- Forecast error grows with distance: in the backtest, Linear Regression had an average error of about Rs 6.6 on day 1 and about Rs 17 on day 7.
- Sudden price changes (shocks, festivals, weather, supply problems) cannot be predicted, because the models use only past prices and calendar features.
- The dataset ends on 2023-09-28, so forecasts cover the seven days after a commodity's last recorded date, not the days after today.
- The forecast was tested only on commodities with a recent record, so the app shows no forecast when a commodity's last record is more than 7 days before the end of the dataset (36 of the 136 commodities).
- Error values in rupees are dominated by high-priced commodities.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit, Jupyter.

## Possible Future Work

- Add external information such as festivals, holidays and weather.
- Train separate models for groups of similar commodities.
- Evaluate forecasts for more cutoff dates and for commodities with irregular records.
- Provide prediction ranges (uncertainty) instead of single values.

## Author

Sneha Kumari Yadav

## Acknowledgement

Data: Kalimati Fruits and Vegetable Market Development Board, published on Open Data Nepal under the Creative Commons Attribution (CC BY) license.