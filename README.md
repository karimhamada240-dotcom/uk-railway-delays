# UK Railway Delays

A scikit-learn pipeline that estimates whether a train will arrive late and exports predictions for synthetic journeys.

## How the target works

The training script excludes cancelled trips and missing arrival times. It computes the closest clock difference across midnight. A train due at 23:55 and arriving at 00:05 is ten minutes late. Arrival at or before the scheduled time maps to class `0`.

The classifier uses purchase and journey dates, scheduled times, stations, payment method, ticket type, class and railcard. Actual arrival is used only to construct the label.

## Run the pipeline

Use Python 3.11 in PowerShell. Supply a local `railway.csv` with the following headers. Use ISO dates and `HH:MM:SS` times.

```csv
Date of Purchase,Date of Journey,Departure Time,Arrival Time,Actual Arrival Time,Journey Status,Payment Method,Ticket Type,Departure Station,Arrival Destination,Railcard,Ticket Class
```

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```powershell
python model_training_pipeline.py
python predict.py
```

| Stage | Output |
| --- | --- |
| [Train](model_training_pipeline.py) | Fits preprocessing and a class-balanced random forest on the training split. Prints a classification report and confusion matrix. |
| [Predict](predict.py) | Generates synthetic journeys and writes class and probability columns to `synthetic_future_predictions.csv`. |

The evaluation uses a random 80/20 split. It measures performance on held-out rows from the same data, without testing future timetable changes. Only load a model you trained locally. Source records, the fitted model and generated CSVs are excluded.
