import re

from rapidfuzz import fuzz, process

MERCHANTS = {
    'Swiggy': ['swiggy', 'swgy'], 'Zomato': ['zomato', 'zomto'],
    'Amazon': ['amazon', 'amzn', 'amzn mktp'], 'Flipkart': ['flipkart', 'flpkrt'],
    'Uber': ['uber', 'uber trip'], 'Ola': ['ola', 'ola cabs'],
    'Netflix': ['netflix', 'netflx'], 'Spotify': ['spotify', 'sptfy'],
    'Jio': ['jio', 'reliance jio'], 'Airtel': ['airtel', 'bharti airtel'],
    'Indian Oil': ['indian oil', 'iocl'], 'HP Petrol': ['hp petrol', 'hindustan petroleum'],
    'DMart': ['dmart', 'd mart'], 'Reliance Fresh': ['reliance fresh', 'reliance smart'],
    'Apollo Pharmacy': ['apollo pharmacy', 'apollo'], 'MedPlus': ['medplus', 'med plus'],
    'IRCTC': ['irctc', 'indian railway'], 'BookMyShow': ['bookmyshow', 'bms'],
    'Google Play': ['google play', 'google storage'], 'Microsoft': ['microsoft', 'msft'],
    'Coursera': ['coursera'], 'Udemy': ['udemy'], 'Decathlon': ['decathlon'],
    'Electricity Board': ['kseb', 'electricity board', 'electricity bill'],
}
ALIASES = {alias: name for name, aliases in MERCHANTS.items() for alias in aliases}


def clean_text(description):
    text = str(description).lower()
    text = re.sub(r'\b[\w.%-]+@[\w.-]+\b', ' ', text)
    text = re.sub(r'\b\d+[a-z]+\d*\b|\b\d+\b', ' ', text)
    text = re.sub(r'[^a-z]+', ' ', text)
    text = re.sub(r'\b(upi|neft|imps|rtgs|pos|ach|txn|ref|payment|debit|credit|dr|cr|vpa)\b', ' ', text)
    return ' '.join(text.split())


def identify_merchant(description):
    cleaned = clean_text(description)
    for alias in sorted(ALIASES, key=len, reverse=True):
        if re.search(r'\b' + re.escape(alias) + r'\b', cleaned):
            return ALIASES[alias]
    if cleaned:
        match = process.extractOne(cleaned, list(ALIASES), scorer=fuzz.ratio, score_cutoff=85)
        if match and len(cleaned) >= 4:
            return ALIASES[match[0]]
    return cleaned.title()[:65] if cleaned else 'Unknown'
