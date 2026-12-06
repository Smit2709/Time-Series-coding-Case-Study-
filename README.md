# Time-Series-coding-Case-Study-
Time Series Analysis - Data Science Case study  
# Household Electricity Demand Forecasting

This project forecasts household electricity consumption over a 24-hour horizon using the UCI Household Electric Power Consumption dataset.

## Models
Mean, Naive, Seasonal Naive, Drift, SARIMA, SARIMAX, Histogram Gradient Boosting and Chronos.

## Repository Contents
- `Electricity_Forecasting_Improved.ipynb` — Main analysis notebook.
- `forecasting_pipeline.py` — Python forecasting pipeline.
- `requirements.txt` — Required dependencies.
- `outputs/` — Generated figures, forecasts and evaluation metrics.

## How to Run
Open the notebook in Google Colab, select a T4 GPU if available and click **Runtime → Run all**. The dataset and required dependencies are downloaded automatically.

Alternatively, install dependencies using `pip install -r requirements.txt` and execute `python forecasting_pipeline.py`. Google Colab is the primary tested environment.

## Dataset
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption


