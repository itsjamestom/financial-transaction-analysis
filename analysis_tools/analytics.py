from analysis_tools.anomaly import detect_anomalies
from analysis_tools.classifier import categorize
from analysis_tools.merchants import identify_merchant
from analysis_tools.recurring import detect_recurring


def analyze(frame, model, threshold=0.45, contamination=0.05):
    result = frame.copy()
    result['merchant'] = result['description'].map(identify_merchant)
    result = categorize(result, model, threshold)
    result, warning = detect_anomalies(result, contamination)
    result = detect_recurring(result)
    return result, warning


def summary(frame):
    expenses = frame[frame['amount'] > 0]
    credits = frame[frame['amount'] < 0]
    return {
        'expenses': expenses['amount'].sum(),
        'credits': -credits['amount'].sum(),
        'anomalies': int(expenses['anomaly'].sum()),
        'recurring': int(expenses['recurring'].sum()),
    }


def monthly_totals(frame):
    data = frame.copy()
    data['month'] = data['date'].dt.to_period('M').astype(str)
    data['expenses'] = data['amount'].clip(lower=0)
    data['credits'] = -data['amount'].clip(upper=0)
    return data.groupby('month', as_index=False)[['expenses', 'credits']].sum()
