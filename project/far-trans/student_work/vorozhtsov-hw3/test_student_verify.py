import unittest
from student_verify import sample_rows,window_metrics,classify
class SpotCheckTests(unittest.TestCase):
    def test_seed_and_exact_size(self):
        rows=[{'transactionID':str(i)} for i in range(100)]
        self.assertEqual(sample_rows(rows),sample_rows(rows));self.assertEqual(len(sample_rows(rows)),20)
        self.assertNotEqual(sample_rows(rows,seed=42),sample_rows(rows,seed=43))
    def test_no_future_or_initial_filter(self):
        rows=[{'transactionID':'-1','timestamp':'2000-01-01'},{'transactionID':'1','timestamp':'2022-01-01'}]
        self.assertEqual([r for _,r in sample_rows(rows,2)],rows)
    def test_future_extreme_price(self):
        obs=[('2021-05-01',10.),('2021-05-03',8.)]
        before=window_metrics(obs,'2021-06-01')
        self.assertEqual(before,window_metrics(obs+[('2021-06-01',10000.),('2021-06-02',.01)],'2021-06-01'))
        self.assertAlmostEqual(before['independent_drawdown'],.2)
    def test_policy_boundaries(self):
        r={'transactionID':'1','transactionType':'Buy','ISIN':'A','timestamp':'2021-06-01'}
        self.assertEqual(classify(r,'2021-06-01','2021-07-01',{'A'}),'evaluation_Buy')
        self.assertEqual(classify(dict(r,timestamp='2021-07-01'),'2021-06-01','2021-07-01',{'A'}),'outside_window')
        self.assertEqual(classify(dict(r,transactionID='-1'),'2021-06-01','2021-07-01',{'A'}),'excluded_initial_position')
if __name__=='__main__':unittest.main()
