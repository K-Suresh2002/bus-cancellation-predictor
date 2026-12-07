"""Train and evaluate a model that predicts whether a bus booking will be cancelled.

Run:  python train_model.py
Output: model.joblib, metrics.json, feature_importance.png, confusion_matrix.png
"""
import json
import sqlite3

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DB_PATH = "bus_booking.db"  # change to your own database if you have one

# 1. LOAD: join the 3 tables with SQL -------------------------------------
QUERY = """
SELECT b.booking_id, b.fare, b.status, b.booking_date,
       s.travel_date, s.departure_hour, s.route_id,
       r.distance_km
FROM bookings b
JOIN schedules s ON s.schedule_id = b.schedule_id
JOIN routes    r ON r.route_id    = s.route_id
"""
con = sqlite3.connect(DB_PATH)
df = pd.read_sql_query(QUERY, con, parse_dates=["booking_date", "travel_date"])
con.close()
print(f"Loaded {len(df):,} bookings")

# 2. CLEAN + FEATURE ENGINEERING ------------------------------------------
assert df["booking_id"].is_unique, "duplicate booking ids"
df = df.dropna()
df["lead_days"] = (df["travel_date"] - df["booking_date"]).dt.days
df = df[df["lead_days"] >= 0]  # booking cannot happen after travel
df["travel_weekday"] = df["travel_date"].dt.dayofweek
df["travel_month"] = df["travel_date"].dt.month
df["is_weekday"] = (df["travel_weekday"] < 5).astype(int)
df["is_night"] = (df["departure_hour"] >= 21).astype(int)
df["fare_per_km"] = df["fare"] / df["distance_km"]
df["target"] = (df["status"] == "cancelled").astype(int)
print(f"Cancellation rate: {df['target'].mean():.1%}")

CATEGORICAL = ["route_id", "travel_weekday"]
NUMERIC = ["lead_days", "fare", "fare_per_km", "departure_hour",
           "is_weekday", "is_night", "travel_month"]
X, y = df[CATEGORICAL + NUMERIC], df["target"]

# 3. SPLIT (stratified so both sets keep the same cancellation rate) -----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ("num", StandardScaler(), NUMERIC),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=20,
        class_weight="balanced", random_state=42, n_jobs=-1),
}

# 4. TRAIN + COMPARE with 5-fold cross-validation (ROC-AUC) ---------------
pipes, cv_scores = {}, {}
for name, clf in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc")
    cv_scores[name] = float(cv.mean())
    pipes[name] = pipe.fit(X_train, y_train)
    print(f"{name}: CV ROC-AUC = {cv.mean():.3f} (+/- {cv.std():.3f})")

best_name = max(cv_scores, key=cv_scores.get)
best = pipes[best_name]
print(f"\nBest model: {best_name}")

# 5. EVALUATE on held-out test set ----------------------------------------
proba = best.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
test_auc = roc_auc_score(y_test, proba)
print(f"Test ROC-AUC: {test_auc:.3f}\n")
print(classification_report(y_test, pred, target_names=["confirmed", "cancelled"]))

# baseline: always predict the majority class
baseline_acc = max(y_test.mean(), 1 - y_test.mean())
print(f"Baseline accuracy (majority class): {baseline_acc:.3f}")

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["confirmed", "cancelled"], cmap="Blues")
plt.title(f"{best_name}: confusion matrix (test set)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

# 6. EXPLAIN: which features matter? --------------------------------------
names = best.named_steps["prep"].get_feature_names_out()
clf = best.named_steps["clf"]
if hasattr(clf, "feature_importances_"):
    imp = pd.Series(clf.feature_importances_, index=names)
else:
    imp = pd.Series(abs(clf.coef_[0]), index=names)
top = imp.sort_values().tail(10)
top.plot.barh(figsize=(7, 4), color="#1F3A5F")
plt.title(f"Top drivers of cancellation ({best_name})")
plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.close()
print("\nTop drivers:\n", imp.sort_values(ascending=False).head(5).round(3))

# 7. SAVE ------------------------------------------------------------------
joblib.dump({"model": best, "features": CATEGORICAL + NUMERIC}, "model.joblib")
with open("metrics.json", "w") as f:
    json.dump({"best_model": best_name, "cv_roc_auc": cv_scores,
               "test_roc_auc": float(test_auc),
               "baseline_accuracy": float(baseline_acc),
               "n_bookings": int(len(df)),
               "cancellation_rate": float(df["target"].mean())}, f, indent=2)
print("\nSaved model.joblib, metrics.json, confusion_matrix.png, feature_importance.png")
