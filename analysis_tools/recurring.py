import numpy as np


def detect_recurring(frame):
    result = frame.copy()
    result['recurring'] = False
    result['payment_cycle'] = ''
    expenses = result[(result['amount'] > 0) & (result['merchant'] != 'Unknown')]
    for _, group in expenses.groupby('merchant'):
        group = group.sort_values('date')
        buckets = []
        for idx, row in group.iterrows():
            amount = row['amount']
            for bucket in buckets:
                center = float(np.median([result.at[i, 'amount'] for i in bucket]))
                if abs(amount - center) <= max(2, center * 0.08):
                    bucket.append(idx)
                    break
            else:
                buckets.append([idx])
        for bucket in buckets:
            if len(bucket) < 3:
                continue
            rows = result.loc[bucket].sort_values('date')
            gaps = rows['date'].diff().dt.days.dropna().to_numpy()
            for label, days, tolerance in [('Weekly', 7, 2), ('Fortnightly', 14, 3), ('Monthly', 30, 5)]:
                if np.all(np.abs(gaps - days) <= tolerance):
                    result.loc[bucket, 'recurring'] = True
                    result.loc[bucket, 'payment_cycle'] = label
                    break
    return result
