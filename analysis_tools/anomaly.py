import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(frame, contamination=0.05):
    result = frame.copy()
    result['anomaly'] = False
    result['anomaly_score'] = np.nan
    expenses = result[result['amount'] > 0].copy()
    if len(expenses) < 20:
        return result, 'Anomaly detection needs at least 20 outgoing transactions.'
    category_median = expenses.groupby('category')['amount'].transform('median').clip(lower=1)
    frequency = expenses['merchant'].map(expenses['merchant'].value_counts(normalize=True))
    weekday = expenses['date'].dt.dayofweek
    features = pd.DataFrame({
        'log_amount': np.log1p(expenses['amount']),
        'relative_amount': np.log1p(expenses['amount'] / category_median),
        'merchant_frequency': frequency,
        'weekend': (weekday >= 5).astype(int),
    }, index=expenses.index)
    model = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    predictions = model.fit_predict(features)
    result.loc[expenses.index, 'anomaly'] = predictions == -1
    result.loc[expenses.index, 'anomaly_score'] = (-model.decision_function(features)).round(4)
    return result, None
