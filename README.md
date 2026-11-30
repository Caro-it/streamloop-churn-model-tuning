# StreamLoop — Churn Model Tuning

4Geeks project: tune a churn classifier with a held-out test set and a two-stage search (RandomizedSearchCV → GridSearchCV), using the F2 score as the business metric.

- `tune_churn.ipynb` — full, executed notebook (loads the dataset from the IBM URL).
- `tuning_report.md` — baseline vs tuned comparison, final hyperparameters, metric choice and stability trade-off.

```bash
pip install -r requirements.txt
jupyter notebook tune_churn.ipynb
```
