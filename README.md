# Traffic Congestion Prediction (LSTM)

This folder contains:

- `Goal of our project.pdf`: project goals (short-term traffic forecasting for a junction)
- `Wandegeya_LSTM_Ready.xlsx`: cleaned dataset (2-minute intervals)
- `Traffic_LSTM_Pipeline.ipynb`: end-to-end notebook pipeline (load -> EDA -> preprocess -> window -> train LSTM -> evaluate -> peak periods)

## What the pipeline does

1. Loads `Cleaned_Data` from the XLSX (the file has a legend row, so the header is row 2).
2. Builds features:
   - past `flow` and `queue length`
   - cyclical time features (`minute-of-day` and `day-of-week` as sin/cos)
   - `weekend` flag
   - one-hot for `direction` and `movement`
3. Creates LSTM training windows per `(direction, movement, date, session)` and also breaks sequences on time gaps.
4. Trains a PyTorch LSTM that predicts future **flow** and **queue length** for multiple horizons.
5. Writes metrics + predictions to `artifacts/`, plus two CSVs that rank “peak congestion” periods.
6. Saves audit summaries and visual QA/model-diagnostic plots under `artifacts/visuals/`.

## Horizon mapping (important)

The dataset is collected every **2 minutes**, so the model predicts in steps of 2 minutes:

- step 1 = 2 minutes ahead
- step 3 = 6 minutes ahead
- step 5 = 10 minutes ahead

If you need an exact “5 minute” forecast, you can approximate it using step 2 (4 min) or step 3 (6 min), or interpolate between them.

## Run

Open and run `Traffic_LSTM_Pipeline.ipynb` in Jupyter / VS Code.

Outputs:

- `artifacts_notebook/model.pt` (best model weights)
- `artifacts_notebook/scaler.pkl` (inverse-transform for flow/queue)
- `artifacts_notebook/metrics.json` (baseline + LSTM MAE/RMSE per horizon)
- `artifacts_notebook/predictions_test.csv` (test-set predictions)
- `artifacts_notebook/peak_congestion_true.csv` and `artifacts_notebook/peak_congestion_pred.csv` (top congestion periods)
- `artifacts/audit_summary.json` (data QA summary)
- `artifacts/visuals/*.png` (data completeness, distributions, time-series, residuals, and peak comparison plots)
