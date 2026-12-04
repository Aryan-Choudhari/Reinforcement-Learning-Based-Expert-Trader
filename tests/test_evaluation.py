from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import TradingConfig
from data_handler_universal import UniversalDataHandler
from trading_environment import AdvancedTradingEnvironment
from universal_trainer import UniversalMultiStockTrainer


def sample_bars(size):
    index = np.arange(size)
    close = 100 + index / 10 + np.sin(index / 3)
    return pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=size),
        "open": close - 0.25,
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "volume": 1_000 + 2 * index,
    })


class EvaluationTests(unittest.TestCase):
    def test_feature_prefix_is_unchanged_by_future_bars(self):
        data = sample_bars(240)
        handler = UniversalDataHandler(TradingConfig())
        prefix = handler.perform_feature_engineering(data.iloc[:180].copy())
        full = handler.perform_feature_engineering(data.copy())
        pd.testing.assert_frame_equal(prefix, full.iloc[:len(prefix)])
        self.assertTrue(full["in_sideways"].isin([0, 1]).all())
        self.assertTrue(full["vol_regime_medium"].isin([0, 1]).all())

    def test_baseline_and_benchmark_share_start_and_end_dates(self):
        data = sample_bars(4)
        config = TradingConfig()
        cols = ["open"]
        scaler = StandardScaler().fit(data[cols])
        with TemporaryDirectory() as output:
            trainer = UniversalMultiStockTrainer(config, save_dir=output)
            result = trainer._evaluate_on_all_stocks(None, {"stock": data}, cols, scaler)["stock"]
            env = result["env"]
            self.assertEqual(result["actions"], {1: len(data) - 1})
            shares = config.INITIAL_CASH / (data["open"].iloc[1] * (1 + config.TRANSACTION_COST))
            expected = [config.INITIAL_CASH, *list(shares * data["close"].iloc[1:])]
            expected[-1] *= 1 - config.TRANSACTION_COST
            np.testing.assert_allclose(env.benchmark_values, expected)
            self.assertEqual(len(result["portfolio"]), len(env.benchmark_values))
            self.assertEqual(result["final_value"], env.cash)
            self.assertEqual(env.positions, [])
            self.assertTrue(any(trade["type"] == "LIQUIDATE_LONG" for trade in env.trades))
            trainer.universal_models["example"] = {"feature_columns": cols, "scaler": scaler}
            trainer.save_policy_audit([{"model_name": "example", "stock_results": {"stock": result}}], {"stock": data})
            audit = pd.read_csv(Path(output) / "policy_audit.csv")
        self.assertEqual(set(audit["policy"]), {"example", "always_long_entry"})
        self.assertTrue((audit["long_entry_signals"] == len(data) - 1).all())
        self.assertAlmostEqual(audit["buy_and_hold_return"].iloc[0], expected[-1] / config.INITIAL_CASH - 1)

    def test_terminal_short_liability_is_settled_even_if_cash_is_insufficient(self):
        data = sample_bars(4)
        config = TradingConfig()
        scaler = StandardScaler().fit(data[["open"]])
        env = AdvancedTradingEnvironment(data, ["open"], scaler, config)
        env.current_step = len(data) - 1
        env.cash = 10
        env.short_positions = [{"shares": 1, "entry_price": 90, "entry_step": 0}]
        last_price = data["close"].iloc[-1]
        env.liquidate_at_close()
        self.assertAlmostEqual(env.cash, 10 - last_price * (1 + config.TRANSACTION_COST))
        self.assertEqual(env.trades[-1]["type"], "LIQUIDATE_SHORT")
        self.assertEqual(env.positions, [])


    def test_entry_uses_next_open_and_only_signal_bar_data(self):
        data = sample_bars(5)
        data.loc[1, "open"] = 112
        modified = data.copy()
        modified.loc[1, ["high", "low", "close"]] = [200, 80, 170]
        config = TradingConfig()
        scaler = StandardScaler().fit(data[["open"]])
        first = AdvancedTradingEnvironment(data, ["open"], scaler, config)
        second = AdvancedTradingEnvironment(modified, ["open"], scaler, config)
        first.step(1)
        second.step(1)
        self.assertEqual(first.trades[0]["price"], 112)
        self.assertEqual(first.trades[0]["step"], 1)
        self.assertEqual(first.trades[0], second.trades[0])
        self.assertEqual(first.long_positions[0]["stop_loss_price"], second.long_positions[0]["stop_loss_price"])

    def test_exit_signals_fill_at_the_following_open(self):
        data = sample_bars(5)
        data.loc[1, "close"] = 80
        data.loc[2, "open"] = 78
        config = TradingConfig()
        scaler = StandardScaler().fit(data[["open"]])
        env = AdvancedTradingEnvironment(data, ["open"], scaler, config)
        env.step(1)
        self.assertEqual(len(env.trades), 1)
        env.step(0)
        self.assertEqual(env.trades[-1]["price"], 78)
        self.assertEqual(env.trades[-1]["step"], 2)
        self.assertEqual(env.positions, [])
