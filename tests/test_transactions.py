import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from analysis_tools.analytics import analyze, summary
from analysis_tools.classifier import train_model, load_model
from analysis_tools.merchants import identify_merchant
from analysis_tools.parser import read_statement, normalize, LINE
from analysis_tools.recurring import detect_recurring

ROOT = Path(__file__).resolve().parents[1]


class TransactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        path = Path(cls.temp.name) / 'classifier.joblib'
        train_model(model_path=path)
        cls.model = load_model(path)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_csv_direction(self):
        data = b'date,description,amount,type\n2026-07-01,Salary,50000,CR\n2026-07-02,Swiggy,450,DR\n'
        frame, notices = read_statement(data, 'sample.csv')
        self.assertEqual(frame.amount.tolist(), [-50000, 450])
        self.assertEqual(notices, [])

    def test_debit_credit_columns(self):
        data = pd.DataFrame({'Date':['01/07/2026','02/07/2026'], 'Narration':['Shop','Refund'], 'Debit':['1,250.50',''], 'Credit':['','250']})
        frame, skipped = normalize(data)
        self.assertEqual(frame.amount.tolist(), [1250.5,-250])
        self.assertEqual(skipped, 0)

    def test_pdf_line(self):
        match = LINE.fullmatch('18/10/2026 UPI UNKNOWN VENDOR 18,500.00 DR 22,000.00')
        self.assertEqual(match.groups(), ('18/10/2026','UPI UNKNOWN VENDOR','18,500.00','DR'))

    def test_pdf_import(self):
        file = ROOT / 'data' / 'sample_statement.pdf'
        frame, notices = read_statement(file.read_bytes(), file.name)
        self.assertEqual(len(frame), 20)
        self.assertTrue(notices)

    def test_merchant_matching(self):
        self.assertEqual(identify_merchant('UPI/AMZN MKTP/123456'), 'Amazon')
        self.assertEqual(identify_merchant('NETFLX'), 'Netflix')

    def test_recurring(self):
        frame = pd.DataFrame({'date':pd.to_datetime(['2026-07-03','2026-08-03','2026-09-03']), 'merchant':['Netflix']*3,'amount':[649]*3})
        result = detect_recurring(frame)
        self.assertTrue(result.recurring.all())
        self.assertEqual(result.payment_cycle.tolist(), ['Monthly']*3)

    def test_demo_pipeline(self):
        frame, _ = read_statement((ROOT/'data'/'transactions.csv').read_bytes(), 'transactions.csv')
        result, warning = analyze(frame, self.model)
        self.assertIsNone(warning)
        self.assertEqual(len(result), len(frame))
        self.assertGreater(summary(result)['anomalies'], 0)
        self.assertGreater(summary(result)['recurring'], 0)
        self.assertTrue((result.loc[result.amount < 0, 'category']=='Credit / refund').all())
        self.assertTrue(result.loc[result.description.str.contains('UNKNOWN VENDOR'),'anomaly'].all())

    def test_small_statement(self):
        frame, _ = read_statement(b'date,description,amount\n2026-07-01,Swiggy,500\n', 'one.csv')
        result, warning = analyze(frame, self.model)
        self.assertIsNotNone(warning)
        self.assertFalse(result.anomaly.any())


if __name__ == '__main__':
    unittest.main()
