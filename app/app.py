import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_model():
    return joblib.load(project_dir / "models" / "final_linear_regression.joblib")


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


def forecast_next_days(pipeline, commodity, unit, prices, last_date, days=7):
    prices = list(prices)
    current_last_date = last_date
    results = []

    for step in range(1, days + 1):
        forecast_date = last_date + pd.Timedelta(days=step)
        row = build_feature_row(
            commodity, unit, prices, current_last_date, forecast_date
        )
        pred = max(pipeline.predict(row)[0], 0)

        results.append({"Date": forecast_date, "Predicted_Average": round(pred, 2)})
        prices.append(pred)
        current_last_date = forecast_date

    return pd.DataFrame(results)


# ---------------- Page ----------------
st.title("Kalimati Market Price Prediction")

model = load_model()
history = load_history()

commodity = st.selectbox("Select a commodity", sorted(history["Commodity"].unique()))

commodity_history = history[history["Commodity"] == commodity].sort_values("Date")
last_date = commodity_history["Date"].max()
unit = commodity_history["Unit"].iloc[0]
dataset_end = history["Date"].max()

st.write(f"**Unit:** {unit}   |   **Last recorded date:** {last_date.date()}")

st.subheader("Latest recorded prices")
latest = commodity_history.tail(7)[["Date", "Average"]].copy()
latest["Date"] = latest["Date"].dt.date
st.dataframe(latest, hide_index=True)

# ---- NEW: do not forecast commodities without recent records ----
if (dataset_end - last_date).days > 7:
    st.warning(
        f"No forecast is shown for this commodity. Its last record is {last_date.date()}, "
        f"which is more than 7 days before the end of the dataset ({dataset_end.date()}). "
        "The forecast was only tested on commodities with recent records."
    )
    st.stop()
# -----------------------------------------------------------------

st.subheader("Predicted prices for the next 7 days")
st.caption(
    f"Forecast starts the day after the last recorded date ({last_date.date()})."
)

prices = commodity_history["Average"].tolist()
forecast = forecast_next_days(model, commodity, unit, prices, last_date)

forecast["Day"] = forecast["Date"].dt.day_name()
forecast["Date"] = forecast["Date"].dt.date
forecast = forecast.rename(
    columns={"Predicted_Average": f"Predicted price (per {unit})"}
)

st.dataframe(
    forecast[["Date", "Day", f"Predicted price (per {unit})"]], hide_index=True
)

st.subheader("Recorded and predicted prices")

chart_forecast = forecast_next_days(model, commodity, unit, prices, last_date)

recorded = commodity_history.tail(14).set_index("Date")["Average"].rename("Recorded")
predicted = chart_forecast.set_index("Date")["Predicted_Average"].rename("Predicted")
predicted.loc[last_date] = recorded.iloc[-1]

chart_df = pd.concat([recorded, predicted.sort_index()], axis=1)
st.line_chart(chart_df)

st.info(
    "These are estimates from a Linear Regression model trained on historical Kalimati "
    "prices (2013 to 2023). In tests on past dates, the average error across all commodities "
    "was about Rs 6.5 for day 1 and about Rs 17 for day 7. Sudden price changes cannot be predicted."
)
