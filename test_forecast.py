import unittest
import numpy as np
from forecast import backtest, demo, metrics


class ForecastTests(unittest.TestCase):
    def test_no_future_demand_leakage(self):
        data = demo()
        original = backtest(data)
        data[84:,2] += 1000
        np.testing.assert_allclose(backtest(data)[:7,2:],original[:7,2:])

    def test_missing_day(self):
        with self.assertRaises(ValueError):
            backtest(np.delete(demo(),10,axis=0))

    def test_partial_week(self):
        self.assertEqual(len(backtest(demo()[:97])),7)

    def test_weekly_baseline(self):
        data = demo()
        data[:,2] = data[:,0] % 7
        np.testing.assert_allclose(metrics(backtest(data))[0],0,atol=1e-10)

    def test_signed_error(self):
        mae,bias = metrics(np.array([[0,10,8,13],[1,10,12,13]]))
        np.testing.assert_allclose(mae,[2,3])
        np.testing.assert_allclose(bias,[0,3])
