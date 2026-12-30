# UK Railway Delays

A scikit-learn pipeline estimates train delays. 

## Getting started

Use an isolated Python environment from the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Keep railway.csv in the project root. Run `python model_training_pipeline.py` then `python predict.py`. The second script creates synthetic trips. Use a model you trained locally. 

## Project files

- Start with `model_training_pipeline.py`.

## Notes

The training pipeline excludes cancelled and missing arrivals and accounts for midnight rollover. Historical reports may differ.

## Data

Provide the input dataset separately. No source records, fitted models or saved notebook outputs are included.
