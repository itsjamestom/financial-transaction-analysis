import io
import re
from pathlib import Path

import pandas as pd
import pdfplumber

DATE = r'(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}[- ](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[- ]\d{2,4})'
MONEY = r'(?:[₹$]\s*)?\(?[+-]?\d[\d,]*(?:\.\d{1,2})?\)?'
LINE = re.compile(rf'^\s*({DATE})\s+(.+?)\s+({MONEY})\s*(DR|CR|DEBIT|CREDIT)\s*(?:{MONEY})?\s*$', re.I)

ALIASES = {
    'date': ['date', 'transaction date', 'txn date', 'value date', 'posting date'],
    'description': ['description', 'narration', 'particulars', 'transaction details', 'details', 'remarks', 'merchant'],
    'amount': ['amount', 'transaction amount', 'txn amount'],
    'debit': ['debit', 'debit amount', 'withdrawal', 'withdrawals', 'withdrawal amount', 'paid out'],
    'credit': ['credit', 'credit amount', 'deposit', 'deposits', 'deposit amount', 'paid in'],
    'type': ['type', 'transaction type', 'dr cr', 'debit credit', 'direction'],
}


def column_name(value):
    return re.sub(r'[^a-z0-9]+', ' ', str(value).lower()).strip()


def money(value):
    if pd.isna(value) or str(value).strip() in ('', '-', '—'):
        return None
    text = re.sub(r'(?i)\b(?:INR|Rs\.?|USD)\s*', '', str(value)).strip()
    text = text.replace(',', '').replace('₹', '').replace('$', '').strip()
    suffix = re.search(r'\s*(DR|CR)$', text, re.I)
    if suffix:
        text = text[:suffix.start()].strip()
    if text.startswith('(') and text.endswith(')'):
        text = '-' + text[1:-1]
    try:
        number = float(text)
        if not pd.notna(number) or abs(number) == float('inf'):
            return None
        return number
    except ValueError:
        return None


def parse_date(value):
    text = str(value).strip()
    if re.match(r'^\d{4}[-/]', text):
        return pd.to_datetime(text, errors='coerce', yearfirst=True)
    return pd.to_datetime(text, errors='coerce', dayfirst=True)


def normalize(frame, positive_is_expense=True):
    names = {column_name(c): c for c in frame.columns}
    cols = {key: next((names[a] for a in options if a in names), None) for key, options in ALIASES.items()}
    if cols['date'] is None or cols['description'] is None:
        raise ValueError('Missing date or description column.')
    if all(cols[k] is None for k in ('amount', 'debit', 'credit')):
        raise ValueError('Provide an amount column or separate debit and credit columns.')
    records, skipped = [], 0
    for _, row in frame.iterrows():
        date = parse_date(row[cols['date']])
        desc = row[cols['description']]
        if pd.isna(date) or pd.isna(desc) or not str(desc).strip():
            skipped += 1
            continue
        if cols['debit'] is not None or cols['credit'] is not None:
            debit = money(row[cols['debit']]) if cols['debit'] is not None else None
            credit = money(row[cols['credit']]) if cols['credit'] is not None else None
            if (debit or 0) and (credit or 0):
                skipped += 1
                continue
            if not (debit or credit):
                skipped += 1
                continue
            amount = abs(debit or 0) - abs(credit or 0)
        else:
            raw = row[cols['amount']]
            amount = money(raw)
            if amount is None or amount == 0:
                skipped += 1
                continue
            direction = str(row[cols['type']]).strip().lower() if cols['type'] is not None else ''
            suffix = re.search(r'(DR|CR)\s*$', str(raw), re.I)
            if not direction and suffix:
                direction = suffix.group(1).lower()
            if direction in ('dr', 'debit', 'expense', 'withdrawal', 'out', 'payment'):
                amount = abs(amount)
            elif direction in ('cr', 'credit', 'income', 'deposit', 'in', 'refund'):
                amount = -abs(amount)
            elif not positive_is_expense:
                amount = -amount
        records.append((date.normalize(), str(desc).strip(), round(amount, 2)))
    result = pd.DataFrame(records, columns=['date', 'description', 'amount'])
    if result.empty:
        raise ValueError('No valid transactions found. Check statement layout and column values.')
    result['date'] = pd.to_datetime(result['date'])
    return result.sort_values('date', kind='stable').reset_index(drop=True), skipped


def read_statement(content, filename, positive_is_expense=True):
    extension = Path(filename).suffix.lower()
    if extension == '.csv':
        try:
            frame = pd.read_csv(io.BytesIO(content), sep=None, engine='python', encoding='utf-8-sig')
        except UnicodeDecodeError:
            frame = pd.read_csv(io.BytesIO(content), sep=None, engine='python', encoding='cp1252')
        result, skipped = normalize(frame, positive_is_expense)
        return result, [f'{skipped} invalid or zero-amount CSV rows skipped.'] if skipped else []
    if extension != '.pdf':
        raise ValueError('Only CSV and PDF files are supported.')
    rows, unmatched, pages_without_text = [], 0, 0
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ''
            if not text.strip():
                pages_without_text += 1
                continue
            for line in text.splitlines():
                match = LINE.fullmatch(line.strip())
                if match:
                    rows.append(match.groups())
                elif re.match(DATE, line.strip(), re.I):
                    unmatched += 1
    if not rows:
        raise ValueError('No supported PDF rows found. Use a text-based PDF with Date, Description, Amount, DR/CR (optional balance), or export a CSV. Scanned PDFs are not supported.')
    frame = pd.DataFrame(rows, columns=['date', 'description', 'amount', 'type'])
    result, skipped = normalize(frame)
    warnings = []
    if unmatched or skipped:
        warnings.append(f'{unmatched + skipped} date-like PDF rows could not be parsed. Verify totals against your statement.')
    if pages_without_text:
        warnings.append(f'{pages_without_text} PDF pages had no extractable text.')
    warnings.append('PDF import supports single-line transactions with explicit DR/CR markers. Verify extracted totals before use.')
    return result, warnings
