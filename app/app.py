import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent

NAIVE = "Naive Baseline (Previous Price)"
LINEAR = "Linear Regression"
TREE = "Decision Tree (Change Model)"
MODEL_OPTIONS = [NAIVE, LINEAR, TREE]


@st.cache_resource
def load_models():
    models_dir = project_dir / "models"
    files = {
        LINEAR: models_dir / "final_linear_regression.joblib",
        TREE: models_dir / "final_decision_tree_change.joblib",
    }
    return {name: joblib.load(path) for name, path in files.items() if path.exists()}


@st.cache_data
def load_history():
    path = project_dir / "data" / "processed" / "kalimati_clean_history.csv"
    return pd.read_csv(path, parse_dates=["Date"])


feature_columns = [
    "Commodity",
    "Unit",
    "Year",
    "Month",
    "DayOfWeek",
    "Previous_Average",
    "Days_Since_Last_Record",
    "Previous_3_Observations_Avg",
    "Lag_7_Average",
]


def build_feature_row(commodity, unit, prices, last_date, forecast_date):
    row = {
        "Commodity": commodity,
        "Unit": unit,
        "Year": forecast_date.year,
        "Month": forecast_date.month,
        "DayOfWeek": forecast_date.day_of_week,
        "Previous_Average": prices[-1],
        "Days_Since_Last_Record": (forecast_date - last_date).days,
        "Previous_3_Observations_Avg": np.mean(prices[-3:]),
        "Lag_7_Average": prices[-7],
    }
    return pd.DataFrame([row])[feature_columns]


def forecast_next_days(model_name, models, commodity, unit, prices, last_date, days=7):
    prices = list(prices)
    current_last_date = last_date
    results = []

    for step in range(1, days + 1):
        forecast_date = last_date + pd.Timedelta(days=step)
        row = build_feature_row(
            commodity, unit, prices, current_last_date, forecast_date
        )
        previous_price = row["Previous_Average"].iloc[0]

        if model_name == NAIVE:
            pred = previous_price
        elif model_name == LINEAR:
            pred = models[LINEAR].predict(row)[0]
        else:
            # Decision Tree predicts the CHANGE from the previous price
            pred = previous_price + models[TREE].predict(row)[0]

        pred = max(pred, 0)  # a market price cannot be negative

        results.append({"Date": forecast_date, "Predicted_Average": round(pred, 2)})
        prices.append(pred)
        current_last_date = forecast_date

    return pd.DataFrame(results)


# ---------------- Page ----------------
st.set_page_config(
    page_title="Kalimati Market Price Prediction",
    layout="wide"
)

st.title("Kalimati Market Price Prediction")
st.caption("Seven-day vegetable and fruit price forecasting")

models = load_models()
history = load_history()

# ---------------- Sidebar ----------------
st.sidebar.title("Forecast Settings")

commodity = st.sidebar.selectbox(
    "Select a commodity",
    sorted(history["Commodity"].unique())
)

model_choice = st.sidebar.selectbox(
    "Select Forecasting Model",
    MODEL_OPTIONS,
    index=1
)

commodity_history = history[
    history["Commodity"] == commodity
].sort_values("Date")

last_date = commodity_history["Date"].max()
unit = commodity_history["Unit"].iloc[0]
dataset_end = history["Date"].max()

st.sidebar.divider()
st.sidebar.write(f"**Unit:** {unit}")
st.sidebar.write(f"**Last recorded date:** {last_date.date()}")

# ---------------- Main Area ----------------
if model_choice != NAIVE and model_choice not in models:
    st.error(
        f"The saved file for '{model_choice}' was not found in the models folder. "
        "Please save the model from the notebook first."
    )
    st.stop()

if (dataset_end - last_date).days > 7:
    st.warning(
        f"No forecast is shown for this commodity. Its last record is "
        f"{last_date.date()}, which is more than 7 days before the end "
        f"of the dataset ({dataset_end.date()})."
    )
    st.stop()

# Latest recorded prices
st.subheader("Latest Recorded Prices")

latest = commodity_history.tail(7)[["Date", "Average"]].copy()
latest["Date"] = latest["Date"].dt.date

st.dataframe(latest, hide_index=True, use_container_width=True)

# Forecast
st.subheader("Predicted Prices for the Next 7 Days")
st.write(f"**Selected model:** {model_choice}")

st.caption(
    f"Forecast starts the day after the last recorded date "
    f"({last_date.date()})."
)

prices = commodity_history["Average"].tolist()

forecast_raw = forecast_next_days(
    model_choice, models, commodity, unit, prices, last_date
)

forecast = forecast_raw.copy()
forecast["Day"] = forecast["Date"].dt.day_name()
forecast["Date"] = forecast["Date"].dt.date

forecast = forecast.rename(
    columns={"Predicted_Average": f"Predicted price (per {unit})"}
)

st.dataframe(
    forecast[["Date", "Day", f"Predicted price (per {unit})"]],
    hide_index=True,
    use_container_width=True
)

# Chart
st.subheader(f"Recorded and Predicted Prices - {model_choice}")

recorded = (
    commodity_history.tail(14)
    .set_index("Date")["Average"]
    .rename("Recorded")
)

predicted = (
    forecast_raw.set_index("Date")["Predicted_Average"]
    .rename("Predicted")
)

predicted.loc[last_date] = recorded.iloc[-1]

chart_df = pd.concat(
    [recorded, predicted.sort_index()],
    axis=1
)

st.line_chart(chart_df, use_container_width=True)

# Explanation
if model_choice == NAIVE:
    st.info(
        "The Naive Baseline repeats the latest recorded price for all seven days. "
        "It is a simple reference, not a trained model. Actual prices may differ."
    )
else:
    st.info(
        f"These forecasts are estimates produced by {model_choice}, trained "
        "on historical Kalimati market prices. Actual prices may differ, "
        "especially when market conditions change suddenly."
    )
    