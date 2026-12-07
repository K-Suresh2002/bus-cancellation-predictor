# Bus Booking Cancellation Predictor

A machine learning project that predicts whether a bus booking will be cancelled, built on a relational booking database (routes, schedules, bookings).

**Stack:** Python, SQL (SQLite), pandas, scikit-learn, Streamlit

## What it does
1. Joins three SQL tables (`bookings`, `schedules`, `routes`) into one training table.
2. Cleans the data and engineers features: booking lead time, weekday, month, fare per km, night departure.
3. Trains and compares two models (Logistic Regression, Random Forest) with 5-fold cross-validation.
4. Evaluates the best model on a held-out test set (ROC-AUC, precision, recall, confusion matrix) against a majority-class baseline.
5. Explains the main drivers of cancellation (feature importance chart).
6. Serves predictions in a Streamlit app.

## Run it
```bash
pip install -r requirements.txt
python generate_data.py      # creates bus_booking.db (skip if you use your own database)
python train_model.py        # trains, evaluates, saves model.joblib + charts
streamlit run app.py         # opens the prediction app
```

## Using your own database
Set `DB_PATH` in `train_model.py`. The `QUERY` expects these columns:
`bookings(booking_id, schedule_id, fare, status, booking_date)`,
`schedules(schedule_id, route_id, travel_date, departure_hour)`,
`routes(route_id, distance_km)`. Cancelled bookings must have `status = 'cancelled'`.

## Results (simulated data, 27,594 bookings, 23.5% cancelled)
| Metric | Value |
|---|---|
| Best model | Logistic Regression |
| Test ROC-AUC | 0.611 |
| Recall (cancelled) | 0.49 |
| Precision (cancelled) | 0.30 |

Key finding: booking lead time and fare are the strongest drivers of cancellation.

## Honest notes and limitations
- The data is **simulated**, with a noisy cancellation rule, so the modest score (ROC-AUC ~0.61) reflects the noise built into the data, not a production-ready model. Real data with richer features (user history, payment method, weather) would be needed.
- Accuracy (0.62) is below the majority-class baseline (0.77) because the model uses `class_weight="balanced"` to catch more cancellations. For this problem recall and ROC-AUC matter more than raw accuracy.
- Possible next steps: hyperparameter tuning, gradient boosting, threshold tuning for a business cost, more features.
