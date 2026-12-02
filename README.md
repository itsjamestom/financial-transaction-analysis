# Financial Transaction Analysis

A financial transaction analysis system that uses machine learning and natural language processing to categorize bank transactions, identify merchants, detect unusual spending patterns and track recurring payments.

The application supports PDF and CSV bank statements and provides an interactive dashboard for spending analysis.

## Features

- Automatic transaction categorization using TF-IDF and Logistic Regression
- Merchant identification using fuzzy matching
- Anomaly detection using Isolation Forest
- Recurring payment detection
- Interactive spending and cash flow visualizations
- Export processed transactions as CSV

## Technologies Used

Python, Pandas, NumPy, scikit-learn, RapidFuzz, pdfplumber, Streamlit and Plotly.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/itsjamestom/financial-transaction-analysis.git
cd financial-transaction-analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment:

Windows (PowerShell):
```powershell
.\venv\Scripts\Activate.ps1
```

Linux/macOS:
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train.py
```

### 5. Run the application

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

Sample transaction data is included for testing the application.

## Limitations

The model is trained on synthetic transaction data. PDF extraction currently supports selected text-based bank statement formats. Flagged transactions indicate unusual spending patterns, not confirmed fraud.
