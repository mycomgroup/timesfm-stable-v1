from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from timesfm_stable_v1.eval_live import evaluate_live_runs
from timesfm_stable_v1.risk import select_candidates_with_risk, tag_risk_flags
from timesfm_stable_v1.universe import clear_dynamic_group_cache, get_stock_universe


class LiveLoopTests(unittest.TestCase):
    def test_universe_dynamic_group_index_cache(self) -> None:
        clear_dynamic_group_cache()
        with tempfile.TemporaryDirectory(prefix="stable_v1_uni_") as tmp_dir:
            gdir = Path(tmp_dir)
            (gdir / "g1.json").write_text(
                json.dumps({"groups": [{"name": "seed_000001_v1", "symbols": ["1", "000002"]}]}),
                encoding="utf-8",
            )
            (gdir / "g2.json").write_text(
                json.dumps({"seed_600519_v1": ["600519", "600000"]}),
                encoding="utf-8",
            )

            s1 = get_stock_universe("seed_000001_v1", duckdb_path="/nonexistent.db", group_definitions_dir=str(gdir))
            s2 = get_stock_universe("seed_600519_v1", duckdb_path="/nonexistent.db", group_definitions_dir=str(gdir))
            self.assertEqual(s1, ["000001", "000002"])
            self.assertEqual(s2, ["600519", "600000"])
        clear_dynamic_group_cache()

    def test_risk_tagging_and_optional_filtering(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "symbol": "000001",
                    "best_group": "gA",
                    "final_score": 0.95,
                    "expected_return": 3.0,
                    "trade_score": 1.0,
                    "recent20_avg_ret": 0.5,
                    "last_history_date": "2026-04-20",
                    "last_volume": 10000.0,
                    "last_pct_chg": 10.0,
                    "is_one_word_bar": True,
                },
                {
                    "symbol": "000002",
                    "best_group": "gA",
                    "final_score": 0.90,
                    "expected_return": 2.5,
                    "trade_score": 1.0,
                    "recent20_avg_ret": 0.4,
                    "last_history_date": "2026-04-20",
                    "last_volume": 50000.0,
                    "last_pct_chg": 2.1,
                    "is_one_word_bar": False,
                },
                {
                    "symbol": "000003",
                    "best_group": "gA",
                    "final_score": 0.85,
                    "expected_return": 2.0,
                    "trade_score": 1.0,
                    "recent20_avg_ret": 0.3,
                    "last_history_date": "2026-04-20",
                    "last_volume": 50000.0,
                    "last_pct_chg": 1.5,
                    "is_one_word_bar": False,
                },
                {
                    "symbol": "000004",
                    "best_group": "gB",
                    "final_score": 0.80,
                    "expected_return": 1.8,
                    "trade_score": 1.0,
                    "recent20_avg_ret": 0.2,
                    "last_history_date": "2026-04-15",
                    "last_volume": 0.0,
                    "last_pct_chg": 0.0,
                    "is_one_word_bar": False,
                },
                {
                    "symbol": "000005",
                    "best_group": "gB",
                    "final_score": 0.75,
                    "expected_return": 1.5,
                    "trade_score": 1.0,
                    "recent20_avg_ret": 0.2,
                    "last_history_date": "2026-04-20",
                    "last_volume": 40000.0,
                    "last_pct_chg": 1.0,
                    "is_one_word_bar": False,
                },
            ]
        )
        tagged = tag_risk_flags(df, data_cutoff_date="2026-04-20")
        self.assertEqual(tagged.loc[0, "risk_flags"], "one_word_limit_up")
        self.assertFalse(bool(tagged.loc[0, "tradable"]))
        self.assertEqual(tagged.loc[3, "risk_flags"], "stale_data,zero_volume")
        self.assertFalse(bool(tagged.loc[3, "tradable"]))
        self.assertTrue(bool(tagged.loc[1, "tradable"]))

        # tag_only preserves original top order
        top_tag_only = select_candidates_with_risk(tagged, top_k=2, risk_mode="tag_only")
        self.assertEqual(top_tag_only["symbol"].tolist(), ["000001", "000002"])

        # filter drops non-tradable and enforces max_per_group=1
        top_filtered = select_candidates_with_risk(tagged, top_k=2, risk_mode="filter", max_per_group=1)
        self.assertEqual(top_filtered["symbol"].tolist(), ["000002", "000005"])

    def test_eval_live_backfills_t1_and_t5_from_duckdb(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stable_v1_eval_") as tmp_dir:
            root = Path(tmp_dir)
            db_path = root / "market.duckdb"
            con = duckdb.connect(str(db_path))
            con.execute(
                """
                CREATE TABLE daily_data (
                    symbol VARCHAR,
                    date DATE,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    volume DOUBLE,
                    amount DOUBLE,
                    adjust VARCHAR
                )
                """
            )
            dates = pd.bdate_range("2026-04-01", periods=15)
            rows = []
            for idx, d in enumerate(dates):
                # 000001 rises +1% per day, 000002 falls -1% per day
                c1 = 10.0 * (1.01 ** idx)
                c2 = 10.0 * (0.99 ** idx)
                rows.append(("sz000001", d.date(), c1, c1, c1, c1, 10000.0, c1 * 10000.0, "qfq"))
                rows.append(("sz000002", d.date(), c2, c2, c2, c2, 10000.0, c2 * 10000.0, "qfq"))
            con.executemany("INSERT INTO daily_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            con.close()

            runs_dir = root / "runs"
            # Run 1: horizon=1 on day 2 (2026-04-03) -> matured
            run1 = runs_dir / "20260403_180000"
            run1.mkdir(parents=True)
            (run1 / "summary.json").write_text(
                json.dumps(
                    {
                        "run_name": "20260403_180000",
                        "horizon": 1,
                        "data_cutoff_date": str(dates[2].date()),
                        "config_json": "seed_stage2_final28_config.json",
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {
                        "symbol": "000001",
                        "seed": "000001",
                        "best_group": "seed_000001_v1",
                        "expected_return": 1.2,
                        "final_score": 0.9,
                        "last_history_date": str(dates[2].date()),
                    },
                    {
                        "symbol": "000002",
                        "seed": "000002",
                        "best_group": "seed_000002_v1",
                        "expected_return": 0.8,
                        "final_score": 0.7,
                        "last_history_date": str(dates[2].date()),
                    },
                ]
            ).to_csv(run1 / "top_candidates.csv", index=False)

            # Run 2: horizon=5 on day 2 -> matured (exit on day 7)
            run2 = runs_dir / "20260403_weekly"
            run2.mkdir(parents=True)
            (run2 / "summary.json").write_text(
                json.dumps(
                    {
                        "run_name": "20260403_weekly",
                        "horizon": 5,
                        "data_cutoff_date": str(dates[2].date()),
                        "config_json": "weekly_eval_config.json",
                    }
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {
                        "symbol": "000001",
                        "seed": "000001",
                        "best_group": "seed_000001_v1",
                        "expected_return": 4.0,
                        "final_score": 0.95,
                        "last_history_date": str(dates[2].date()),
                    }
                ]
            ).to_csv(run2 / "top_candidates.csv", index=False)

            detail, by_run, by_seed, summary = evaluate_live_runs(
                runs_dir=runs_dir,
                provider="duckdb",
                market_duckdb=str(db_path),
                akshare_adjust="qfq",
                round_trip_cost_pct=0.2,
            )

            self.assertEqual(summary["runs_scanned"], 2)
            self.assertEqual(summary["matured_rows"], 3)
            self.assertEqual(len(by_run), 2)
            self.assertEqual(len(by_seed), 3)

            r_h1_up = detail[(detail["run_name"] == "20260403_180000") & (detail["symbol"] == "000001")].iloc[0]
            self.assertAlmostEqual(float(r_h1_up["actual_return"]), 1.0, places=4)
            self.assertAlmostEqual(float(r_h1_up["net_actual_return"]), 0.8, places=4)
            self.assertTrue(bool(r_h1_up["hit"]))

            r_h5_up = detail[detail["run_name"] == "20260403_weekly"].iloc[0]
            expected_h5 = (1.01**5 - 1.0) * 100.0
            self.assertAlmostEqual(float(r_h5_up["actual_return"]), expected_h5, places=3)
            self.assertEqual(str(r_h5_up["exit_date"]), str(dates[7].date()))

    def test_advisory_pool_ma20_and_traffic_light(self) -> None:
        from timesfm_stable_v1.advisory import build_regime_advisory, compute_pool_ma20_signal

        dates = pd.bdate_range("2026-04-01", periods=25)
        up_hist = {
            "000001": pd.Series([10.0 * (1.01**i) for i in range(25)], index=dates),
            "000002": pd.Series([20.0 * (1.005**i) for i in range(25)], index=dates),
        }
        sig_up = compute_pool_ma20_signal(up_hist, window=20)
        self.assertEqual(sig_up["status"], "GREEN")
        self.assertGreater(sig_up["diff_pct"], 0.0)
        self.assertEqual(sig_up["symbol_count"], 2)

        down_hist = {
            "000001": pd.Series([10.0 * (0.99**i) for i in range(25)], index=dates),
            "000002": pd.Series([20.0 * (0.992**i) for i in range(25)], index=dates),
        }
        sig_dn = compute_pool_ma20_signal(down_hist, window=20)
        self.assertEqual(sig_dn["status"], "RED")
        self.assertLess(sig_dn["diff_pct"], 0.0)

        reg_green = build_regime_advisory(sig_up, {"status": "GREEN"})
        self.assertEqual(reg_green["light"], "GREEN")
        reg_yellow = build_regime_advisory(sig_dn, {"status": "GREEN"})
        self.assertEqual(reg_yellow["light"], "YELLOW")
        reg_red = build_regime_advisory(sig_dn, {"status": "RED"})
        self.assertEqual(reg_red["light"], "RED")

        # Zero / negative qfq prices must not produce Infinity or NaN
        dirty_hist = {
            "000001": pd.Series([0.0, -1.5] + [10.0 * (1.005**i) for i in range(23)], index=dates),
            "000002": pd.Series([20.0 * (1.005**i) for i in range(25)], index=dates),
        }
        sig_dirty = compute_pool_ma20_signal(dirty_hist, window=20)
        self.assertEqual(sig_dirty["status"], "GREEN")
        self.assertTrue(pd.notna(sig_dirty["nav"]) and pd.notna(sig_dirty["ma20"]))

    def test_advisory_holdings_loader_and_buffered_rebalance(self) -> None:
        from timesfm_stable_v1.advisory import (
            build_rebalance_plan,
            load_holdings_file,
            render_daily_report_md,
        )

        with tempfile.TemporaryDirectory(prefix="stable_v1_hold_") as tmp_dir:
            txt_path = Path(tmp_dir) / "holdings.txt"
            txt_path.write_text("# my positions\n1\n000004, 000006\n000006\n", encoding="utf-8")
            loaded_txt = load_holdings_file(txt_path)
            self.assertEqual(loaded_txt, ["000001", "000004", "000006"])

            csv_path = Path(tmp_dir) / "holdings.csv"
            csv_path.write_text("symbol,shares\n600519,100\n000001,200\n", encoding="utf-8")
            loaded_csv = load_holdings_file(csv_path)
            self.assertEqual(loaded_csv, ["600519", "000001"])

        rows = [
            # Rank 1: limit-up (non-tradable, must NOT be bought)
            {"symbol": "000010", "best_group": "gA", "final_score": 0.99, "expected_return": 4.0, "trade_score": 1.0, "recent20_avg_ret": 0.5, "last_price": 10.0, "last_history_date": "2026-04-20", "last_volume": 10000.0, "last_pct_chg": 10.0, "is_one_word_bar": True},
            # Tradable rank 1 (held -> KEEP, gA count=1)
            {"symbol": "000001", "best_group": "gA", "final_score": 0.95, "expected_return": 3.0, "trade_score": 1.0, "recent20_avg_ret": 0.4, "last_price": 11.0, "last_history_date": "2026-04-20", "last_volume": 10000.0, "last_pct_chg": 2.0, "is_one_word_bar": False},
            # Tradable rank 2 (gA -> should NOT be bought when max_per_group=1 because 000001 already occupies gA!)
            {"symbol": "000002", "best_group": "gA", "final_score": 0.90, "expected_return": 2.5, "trade_score": 1.0, "recent20_avg_ret": 0.4, "last_price": 12.0, "last_history_date": "2026-04-20", "last_volume": 10000.0, "last_pct_chg": 1.5, "is_one_word_bar": False},
            # Tradable rank 3 (gB -> BUY)
            {"symbol": "000003", "best_group": "gB", "final_score": 0.85, "expected_return": 2.2, "trade_score": 1.0, "recent20_avg_ret": 0.3, "last_price": 13.0, "last_history_date": "2026-04-20", "last_volume": 10000.0, "last_pct_chg": 1.0, "is_one_word_bar": False},
            # Suspended (held -> LOCKED KEEP)
            {"symbol": "000004", "best_group": "gC", "final_score": 0.50, "expected_return": 0.1, "trade_score": 1.0, "recent20_avg_ret": 0.1, "last_price": 14.0, "last_history_date": "2026-04-10", "last_volume": 0.0, "last_pct_chg": 0.0, "is_one_word_bar": False},
            # Tradable rank 4 (> hold_rank=3, held -> SELL)
            {"symbol": "000005", "best_group": "gD", "final_score": 0.40, "expected_return": -0.5, "trade_score": 1.0, "recent20_avg_ret": 0.0, "last_price": 15.0, "last_history_date": "2026-04-20", "last_volume": 10000.0, "last_pct_chg": -1.0, "is_one_word_bar": False},
        ]
        tagged = tag_risk_flags(pd.DataFrame(rows), data_cutoff_date="2026-04-20")
        regime = {"light": "RED", "action_hint": "红灯避险", "pool_ma20": {"status": "RED"}, "index_ma20": {"status": "RED"}}

        plan = build_rebalance_plan(
            tagged,
            holdings=["000001", "000004", "000005"],
            buy_k=3,
            hold_rank=3,
            max_per_group=1,
            regime=regime,
        )
        self.assertEqual([x["symbol"] for x in plan["keep"]], ["000001", "000004"])
        self.assertEqual([x["symbol"] for x in plan["sell"]], ["000005"])
        self.assertEqual([x["symbol"] for x in plan["buy"]], ["000003"])
        self.assertIn("红灯", plan["regime_override_warning"])

        md = render_daily_report_md(
            summary={"run_name": "test_run", "data_cutoff_date": "2026-04-20", "provider": "duckdb", "unique_symbols": 6, "stale_symbols_count": 1},
            regime=regime,
            rebalance_plan=plan,
            top_candidates=tagged.head(3),
        )
        self.assertIn("仓位红绿灯", md)
        self.assertIn("建议卖出", md)
        self.assertIn("`000003`", md)

    def test_board_aware_limit_up_and_portfolio_report_consistency(self) -> None:
        from timesfm_stable_v1.advisory import render_daily_report_md
        from timesfm_stable_v1.portfolio import compute_equal_weight_series

        # 300xxx up +11% is NOT limit-up (20% board); 300xxx up +19.8% IS limit-up; 600xxx up +10% IS limit-up
        df = pd.DataFrame(
            [
                {"symbol": "300001", "best_group": "g1", "final_score": 0.9, "expected_return": 2.0, "last_history_date": "2026-04-20", "last_volume": 1000.0, "last_pct_chg": 11.2, "is_one_word_bar": False},
                {"symbol": "300002", "best_group": "g1", "final_score": 0.8, "expected_return": 2.0, "last_history_date": "2026-04-20", "last_volume": 1000.0, "last_pct_chg": 19.9, "is_one_word_bar": True},
                {"symbol": "600001", "best_group": "g2", "final_score": 0.7, "expected_return": 2.0, "last_history_date": "2026-04-20", "last_volume": 1000.0, "last_pct_chg": 10.0, "is_one_word_bar": False},
                {"symbol": "688001", "best_group": "g2", "final_score": 0.6, "expected_return": 1.0, "last_history_date": "2026-04-20", "last_volume": 1000.0, "last_pct_chg": -19.8, "is_one_word_bar": True},
            ]
        )
        tagged = tag_risk_flags(df, data_cutoff_date="2026-04-20")
        self.assertTrue(bool(tagged.loc[0, "tradable"]))
        self.assertEqual(tagged.loc[1, "risk_flags"], "one_word_limit_up")
        self.assertEqual(tagged.loc[2, "risk_flags"], "limit_up")
        self.assertEqual(tagged.loc[3, "risk_flags"], "one_word_limit_down")

        # portfolio.compute_equal_weight_series ignores zero/negative prices safely
        dates = pd.bdate_range("2026-04-01", periods=10).strftime("%Y-%m-%d").tolist()
        ew = compute_equal_weight_series({"000001": pd.Series([0.0, -2.0] + [10.0 + i for i in range(8)], index=dates)})
        self.assertFalse(ew.empty)
        self.assertTrue(bool(ew["close"].notna().all()))

        # Portfolio-mode daily_report renders tranche orders instead of conflicting 10-buy-30-sell
        md_port = render_daily_report_md(
            summary={"run_name": "w_run", "stable_version": "weekly-lowturn", "data_cutoff_date": "2026-04-20", "provider": "duckdb", "unique_symbols": 187, "stale_symbols_count": 0},
            regime={"light": "GREEN", "action_hint": "绿灯", "pool_ma20": {"status": "GREEN"}, "index_ma20": {"symbol": "sh000906", "status": "GREEN"}},
            rebalance_plan={"buy_k": 10, "hold_rank": 30, "max_per_group": 2, "current_holdings_count": 0, "keep": [], "sell": [], "buy": [], "target_portfolio": []},
            top_candidates=tagged,
            portfolio_summary={"rebalance_period": 20, "target_exposure": 1.0, "cash_weight": 0.0, "est_one_way_turnover": 0.05, "step": 1, "active_slot": 1, "n_target_holdings": 20, "n_buy_orders": 1, "n_sell_orders": 1},
            target_weights=pd.DataFrame([{"symbol": "300001", "best_group": "g1", "target_weight": 0.05, "tranche_count": 1, "last_price": 10.0, "expected_return": 2.0}]),
            rebalance_orders=pd.DataFrame([{"action": "BUY", "symbol": "300001", "best_group": "g1", "prev_weight": 0.0, "target_weight": 0.05, "delta_weight": 0.05}]),
        )
        self.assertIn("低换手分批调仓指令", md_port)
        self.assertIn("中证800", md_port)
        self.assertNotIn("10买30卖", md_port)

        # Held suspended stock with negative expected_return must stay locked KEEP (not out_of_universe),
        # and <5 RMB stock must NOT be bought
        from timesfm_stable_v1.advisory import build_rebalance_plan

        neg_df = pd.DataFrame(
            [
                {"symbol": "600608", "best_group": "g1", "final_score": 0.99, "expected_return": 5.0, "last_price": 2.0, "last_history_date": "2026-04-20", "last_volume": 1000.0, "last_pct_chg": 1.0, "is_one_word_bar": False},
                {"symbol": "000001", "best_group": "g2", "final_score": 0.90, "expected_return": 2.0, "last_price": 10.0, "last_history_date": "2026-04-20", "last_volume": 1000.0, "last_pct_chg": 1.0, "is_one_word_bar": False},
                {"symbol": "000002", "best_group": "g3", "final_score": 0.20, "expected_return": -1.5, "last_price": 12.0, "last_history_date": "2026-04-10", "last_volume": 0.0, "last_pct_chg": 0.0, "is_one_word_bar": False},
            ]
        )
        neg_tagged = tag_risk_flags(neg_df, data_cutoff_date="2026-04-20")
        plan2 = build_rebalance_plan(neg_tagged, holdings=["000002"], buy_k=2, hold_rank=2, max_per_group=2, min_price=5.0)
        self.assertEqual([x["symbol"] for x in plan2["keep"]], ["000002"])
        self.assertEqual([x["symbol"] for x in plan2["buy"]], ["000001"])

    def test_liquidity_floor_and_100w_integer_lot_sizing(self) -> None:
        from timesfm_stable_v1.advisory import build_rebalance_plan, build_regime_advisory, render_daily_report_md

        rows = [
            # Rank 1: thin turnover 4.5M CNY (< 30M) -> MUST be filtered out of buys
            {"symbol": "000011", "best_group": "g1", "final_score": 0.99, "expected_return": 3.5, "last_price": 10.0, "avg_amount_20d": 4_500_000.0, "last_history_date": "2026-04-20", "last_volume": 10000.0, "last_pct_chg": 1.0, "is_one_word_bar": False},
            # Rank 2: liquid 50M CNY, price 12.34 -> 100W/10 = 100,000 => 8,100 shares (81 lots) at GREEN, 4,000 shares (40 lots) at YELLOW
            {"symbol": "000012", "best_group": "g1", "final_score": 0.95, "expected_return": 2.8, "last_price": 12.34, "avg_amount_20d": 50_000_000.0, "last_history_date": "2026-04-20", "last_volume": 50000.0, "last_pct_chg": 1.2, "is_one_word_bar": False},
            # Rank 3: liquid 80M CNY, price 25.00 -> 100W/10 = 100,000 => 4,000 shares (40 lots) at GREEN, 2,000 shares (20 lots) at YELLOW
            {"symbol": "000013", "best_group": "g2", "final_score": 0.90, "expected_return": 2.2, "last_price": 25.0, "avg_amount_20d": 80_000_000.0, "last_history_date": "2026-04-20", "last_volume": 40000.0, "last_pct_chg": 0.8, "is_one_word_bar": False},
        ]
        tagged = tag_risk_flags(pd.DataFrame(rows), data_cutoff_date="2026-04-20")

        reg_green = build_regime_advisory({"status": "GREEN"}, {"status": "GREEN", "symbol": "sh000906"})
        plan_g = build_rebalance_plan(
            tagged,
            holdings=[],
            buy_k=10,
            hold_rank=30,
            max_per_group=2,
            regime=reg_green,
            min_price=5.0,
            min_avg_amount_20d=30_000_000.0,
            capital=1_000_000.0,
        )
        self.assertEqual([x["symbol"] for x in plan_g["buy"]], ["000012", "000013"])
        b0, b1 = plan_g["buy"]
        self.assertEqual(b0["suggested_shares"], 8100)
        self.assertEqual(b0["suggested_lots"], 81)
        self.assertEqual(b0["full_shares"], 8100)
        self.assertAlmostEqual(b0["suggested_amount"], 8100 * 12.34, places=2)
        self.assertAlmostEqual(b0["avg_amount_20d_wan"], 5000.0, places=1)
        self.assertEqual(b1["suggested_shares"], 4000)
        self.assertEqual(b1["suggested_lots"], 40)

        # YELLOW -> 50% exposure (50,000 per stock)
        reg_yellow = build_regime_advisory({"status": "RED"}, {"status": "GREEN", "symbol": "sh000906"})
        plan_y = build_rebalance_plan(
            tagged,
            holdings=[],
            buy_k=10,
            hold_rank=30,
            max_per_group=2,
            regime=reg_yellow,
            min_price=5.0,
            min_avg_amount_20d=30_000_000.0,
            capital=1_000_000.0,
        )
        self.assertEqual(plan_y["buy"][0]["suggested_shares"], 4000)
        self.assertEqual(plan_y["buy"][0]["full_shares"], 8100)
        self.assertEqual(plan_y["buy"][1]["suggested_shares"], 2000)
        self.assertIn("50%", plan_y["regime_override_warning"])

        # RED -> 0% exposure (0 shares suggested, full_shares kept for reference)
        reg_red = build_regime_advisory({"status": "RED"}, {"status": "RED", "symbol": "sh000906"})
        plan_r = build_rebalance_plan(
            tagged,
            holdings=[],
            buy_k=10,
            hold_rank=30,
            max_per_group=2,
            regime=reg_red,
            min_price=5.0,
            min_avg_amount_20d=30_000_000.0,
            capital=1_000_000.0,
        )
        self.assertEqual(plan_r["buy"][0]["suggested_shares"], 0)
        self.assertEqual(plan_r["buy"][0]["suggested_lots"], 0)
        self.assertEqual(plan_r["buy"][0]["full_shares"], 8100)

        # Graceful fallback when avg_amount_20d column is missing -> should not drop all rows
        no_amt = tagged.drop(columns=["avg_amount_20d"])
        plan_no_amt = build_rebalance_plan(no_amt, holdings=[], buy_k=10, min_avg_amount_20d=30_000_000.0, capital=1_000_000.0)
        self.assertEqual([x["symbol"] for x in plan_no_amt["buy"]], ["000011", "000012", "000013"])

        # Markdown report renders integer-lot sizing table cleanly
        md = render_daily_report_md(
            summary={"run_name": "lot_test", "data_cutoff_date": "2026-04-20", "provider": "duckdb", "unique_symbols": 3, "stale_symbols_count": 0},
            regime=reg_yellow,
            rebalance_plan=plan_y,
            top_candidates=tagged,
        )
        self.assertIn("建议买股(手)", md)
        self.assertIn("4,000 (40手)", md)
        self.assertIn("5,000", md)

    def test_rebalance_plan_excludes_nonpositive_buys_star200_and_unaffordable_slots(self) -> None:
        from timesfm_stable_v1.advisory import build_rebalance_plan, build_regime_advisory

        rows = [
            # Negative expected_return held stock -> kept if within global hold_rank, NEVER bought as new entry
            {"symbol": "000001", "best_group": "g1", "final_score": 0.99, "expected_return": -1.5, "last_price": 12.0, "avg_amount_20d": 5e8, "last_history_date": "2026-12-11", "last_volume": 1e6, "last_pct_chg": -0.5, "is_one_word_bar": False},
            # Negative expected_return non-held stock -> MUST NOT be bought
            {"symbol": "000002", "best_group": "g1", "final_score": 0.98, "expected_return": -0.2, "last_price": 10.0, "avg_amount_20d": 5e8, "last_history_date": "2026-12-11", "last_volume": 1e6, "last_pct_chg": 0.1, "is_one_word_bar": False},
            # STAR 688xxx at 300 RMB under 50k half-position budget -> only 166 shares (< 200 min) -> skipped as unaffordable
            {"symbol": "688001", "best_group": "g2", "final_score": 0.97, "expected_return": 3.0, "last_price": 300.0, "avg_amount_20d": 5e8, "last_history_date": "2026-12-11", "last_volume": 1e6, "last_pct_chg": 1.0, "is_one_word_bar": False},
            # High-price 600519 at 1542 RMB under 50k/100k budget -> 0 lots -> skipped as unaffordable
            {"symbol": "600519", "best_group": "g2", "final_score": 0.96, "expected_return": 2.5, "last_price": 1542.0, "avg_amount_20d": 7e9, "last_history_date": "2026-12-11", "last_volume": 4e6, "last_pct_chg": 0.5, "is_one_word_bar": False},
            # STAR 688xxx at 200 RMB under 50k budget -> 200 shares (2 lots) -> valid STAR buy
            {"symbol": "688002", "best_group": "g3", "final_score": 0.95, "expected_return": 2.0, "last_price": 200.0, "avg_amount_20d": 5e8, "last_history_date": "2026-12-11", "last_volume": 1e6, "last_pct_chg": 1.0, "is_one_word_bar": False},
            # Normal valid buy
            {"symbol": "000003", "best_group": "g4", "final_score": 0.90, "expected_return": 1.8, "last_price": 20.0, "avg_amount_20d": 5e8, "last_history_date": "2026-12-11", "last_volume": 1e6, "last_pct_chg": 1.0, "is_one_word_bar": False},
        ]
        tagged = tag_risk_flags(pd.DataFrame(rows), data_cutoff_date="2026-12-11")
        reg_yellow = build_regime_advisory({"status": "RED"}, {"status": "GREEN", "symbol": "sh000906"})
        plan = build_rebalance_plan(
            tagged,
            holdings=["000001"],
            buy_k=10,
            hold_rank=30,
            max_per_group=2,
            regime=reg_yellow,
            min_price=5.0,
            min_avg_amount_20d=30_000_000.0,
            capital=1_000_000.0,
        )
        # Held 000001 kept (global_rank=1 <= 30)
        self.assertEqual([x["symbol"] for x in plan["keep"]], ["000001"])
        # Only positive & affordable buys selected (000002 negative skipped; 688001 & 600519 unaffordable skipped)
        self.assertEqual([x["symbol"] for x in plan["buy"]], ["688002", "000003"])
        self.assertEqual(plan["skipped_unaffordable"], ["688001", "600519"])
        self.assertEqual(plan["buy"][0]["suggested_shares"], 200)
        self.assertEqual(plan["buy"][1]["suggested_shares"], 2500)

    def test_estimate_avg_amount_20d_no_100x_inflation_and_duckdb_schema_compat(self) -> None:
        import duckdb
        from timesfm_stable_v1.prediction import _estimate_avg_amount_20d
        from timesfm_stable_v1.providers import DataRequest, load_from_duckdb

        # Share-denominated volume fallback must NOT multiply by 100
        df_no_amt = pd.DataFrame({"close": [1542.0] * 20, "volume": [4_968_462.0] * 20})
        est = _estimate_avg_amount_20d(df_no_amt)
        self.assertAlmostEqual(est, 1542.0 * 4_968_462.0, places=1)

        # DuckDB table without amount/adjust columns loads cleanly
        with tempfile.TemporaryDirectory(prefix="duck_schema_") as td:
            db_path = Path(td) / "minimal.duckdb"
            con = duckdb.connect(str(db_path))
            con.execute("CREATE TABLE daily_data (symbol VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
            con.execute("INSERT INTO daily_data VALUES ('sh600519', DATE '2026-12-10', 1530, 1550, 1525, 1540, 4000000)")
            con.execute("INSERT INTO daily_data VALUES ('sh600519', DATE '2026-12-11', 1540, 1555, 1535, 1542, 4968462)")
            con.close()
            df = load_from_duckdb(DataRequest(provider="duckdb", symbol="600519", duckdb_path=str(db_path), akshare_adjust="qfq", kline=True))
            self.assertEqual(len(df), 2)
            self.assertAlmostEqual(float(df["close"].iloc[-1]), 1542.0)

    def test_features_sanitize_nan_ohlcv(self) -> None:
        import numpy as np
        from timesfm_stable_v1.features import FeatureExtractor, get_feature_names

        ctx = np.linspace(10.0, 12.0, 35, dtype=np.float32)
        ohlcv = np.column_stack([ctx, ctx * 1.01, ctx * 0.99, ctx, np.full(35, 1000.0, dtype=np.float32)])
        ohlcv[-1, 4] = np.nan  # corrupted latest volume
        feats = FeatureExtractor.compute(ctx, 12.1, ohlcv_context=ohlcv, feature_names=get_feature_names("full"))
        self.assertTrue(np.all(np.isfinite(feats)))

    def test_risk_filter_does_not_fallback_when_all_untradable(self) -> None:
        rows = [
            {"symbol": "000001", "best_group": "g1", "final_score": 0.95, "expected_return": 3.0, "last_history_date": "2026-12-11", "last_volume": 0.0, "last_pct_chg": 0.0, "is_one_word_bar": False},
            {"symbol": "000002", "best_group": "g1", "final_score": 0.90, "expected_return": 2.0, "last_history_date": "2026-12-11", "last_volume": 1000.0, "last_pct_chg": 10.0, "is_one_word_bar": True},
        ]
        tagged = tag_risk_flags(pd.DataFrame(rows), data_cutoff_date="2026-12-11")
        filtered = select_candidates_with_risk(tagged, top_k=5, risk_mode="filter")
        self.assertTrue(filtered.empty)

    def test_pool_ma20_clips_split_outlier_and_matches_portfolio_ew(self) -> None:
        from timesfm_stable_v1.advisory import compute_pool_ma20_signal
        from timesfm_stable_v1.portfolio import compute_equal_weight_series

        dates = pd.date_range("2026-10-01", periods=30, freq="B")
        s1 = pd.Series([10.0 * (1.005 ** i) for i in range(30)], index=dates)
        s2 = pd.Series([20.0] * 15 + [200.0] * 15, index=dates)  # 10x corrupted split jump
        sig = compute_pool_ma20_signal({"000001": s1, "000002": s2}, window=20)
        ew_df = compute_equal_weight_series({"000001": s1, "000002": s2})
        self.assertEqual(sig["status"], "GREEN")
        # Clipped EW NAV should stay well below 2.0 (unclipped 10x jump would push NAV > 5.0)
        self.assertLess(sig["nav"], 2.0)
        self.assertAlmostEqual(sig["nav"] * 1000.0, float(ew_df["close"].iloc[-1]), places=2)

    def test_bse_920_symbol_routing(self) -> None:
        from timesfm_stable_v1.providers import _to_eastmoney_secid, normalize_symbol

        self.assertEqual(normalize_symbol("920001", "akshare"), "bj920001")
        self.assertEqual(normalize_symbol("920001", "tushare"), "920001.BJ")
        self.assertEqual(_to_eastmoney_secid("920001"), "0.920001")
        self.assertEqual(_to_eastmoney_secid("900901"), "1.900901")

    def test_eval_live_handles_nan_last_history_date(self) -> None:
        import duckdb
        from timesfm_stable_v1.eval_live import evaluate_live_runs

        with tempfile.TemporaryDirectory(prefix="eval_nan_date_") as td:
            root_d = Path(td)
            db_path = root_d / "market.duckdb"
            con = duckdb.connect(str(db_path))
            con.execute("CREATE TABLE daily_data (symbol VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
            con.execute("INSERT INTO daily_data VALUES ('sh600519', DATE '2026-12-10', 100, 101, 99, 100, 10000)")
            con.execute("INSERT INTO daily_data VALUES ('sh600519', DATE '2026-12-11', 100, 106, 100, 105, 10000)")
            con.close()

            run_d = root_d / "runs" / "20261210_180000"
            run_d.mkdir(parents=True)
            pd.DataFrame([{"symbol": "600519", "expected_return": 2.0, "last_history_date": float("nan")}]).to_csv(
                run_d / "top_candidates.csv", index=False
            )
            (run_d / "summary.json").write_text(
                json.dumps({"run_name": "20261210_180000", "horizon": 1, "data_cutoff_date": "2026-12-10"}),
                encoding="utf-8",
            )
            detail_df, _, _, summary = evaluate_live_runs(root_d / "runs", provider="duckdb", market_duckdb=str(db_path))
            self.assertEqual(summary["matured_rows"], 1)
            self.assertAlmostEqual(float(detail_df["actual_return"].iloc[0]), 5.0, places=3)

    def test_load_holdings_file_ignores_share_counts_and_names(self) -> None:
        from timesfm_stable_v1.advisory import load_holdings_file

        with tempfile.TemporaryDirectory(prefix="hold_parse_") as td:
            p = Path(td) / "holdings.txt"
            p.write_text(
                "# broker paste\n"
                "600519 贵州茅台 100股\n"
                "sh000001, 200\n"
                "300750.SZ 500\n"
                "1\n",
                encoding="utf-8",
            )
            self.assertEqual(load_holdings_file(p), ["600519", "000001", "300750", "000001"][:3])

    def test_eval_live_cli_accepts_eastmoney_provider(self) -> None:
        from timesfm_stable_v1.cli import build_parser

        args = build_parser().parse_args(["eval-live", "--provider", "eastmoney"])
        self.assertEqual(args.provider, "eastmoney")

    def test_freeze_artifacts_script_preserves_manifest(self) -> None:
        script_text = (Path(__file__).resolve().parents[1] / "scripts" / "freeze_artifacts.sh").read_text(encoding="utf-8")
        self.assertIn('manifest.json', script_text)


    def test_akshare_adjust_empty_string_preserved_end_to_end(self) -> None:
        from unittest.mock import patch
        from timesfm_stable_v1.cli import build_parser
        from timesfm_stable_v1.config import build_runtime_config
        from timesfm_stable_v1.providers import DataRequest, load_from_eastmoney

        args = build_parser().parse_args(["run-live", "--akshare-adjust", ""])
        cfg = build_runtime_config(args, Path(__file__).resolve().parents[1])
        self.assertEqual(cfg.akshare_adjust, "")

        captured: dict[str, int] = {}

        def _fake_kline(secid, beg="20200101", end="20991231", fqt=1, **kw):
            captured["fqt"] = fqt
            return ["2026-12-11,10.0,10.5,10.6,9.9,1000,1050000"]

        with patch("timesfm_stable_v1.providers._fetch_eastmoney_kline", side_effect=_fake_kline):
            load_from_eastmoney(DataRequest(provider="eastmoney", symbol="600519", akshare_adjust=""))
        self.assertEqual(captured["fqt"], 0)

        with patch("timesfm_stable_v1.providers._fetch_eastmoney_kline", side_effect=_fake_kline):
            load_from_eastmoney(DataRequest(provider="eastmoney", symbol="600519"))
        self.assertEqual(captured["fqt"], 1)

    def test_index_ma20_uses_gte_boundary_and_report_handles_nan_flags_and_custom_index(self) -> None:
        from unittest.mock import patch
        from timesfm_stable_v1.advisory import compute_index_ma20_signal, render_daily_report_md

        flat_dates = pd.date_range("2026-11-01", periods=25, freq="B").strftime("%Y-%m-%d").tolist()
        flat_df = pd.DataFrame({"date": flat_dates, "close": [4000.0] * 25})
        with patch("timesfm_stable_v1.providers.load_index_history", return_value=flat_df):
            sig = compute_index_ma20_signal(index_symbol="sh000906", provider="akshare", window=20)
        self.assertEqual(sig["status"], "GREEN")

        top = pd.DataFrame(
            [{"symbol": "600519", "best_group": "g1", "final_score": 0.9, "expected_return": 2.5, "last_price": 1500.0, "risk_flags": float("nan")}],
            index=["custom_idx"],
        )
        regime = {"light": "GREEN", "action_hint": "ok", "pool_ma20": {}, "index_ma20": {}}
        plan = {
            "buy_k": 10, "hold_rank": 30, "max_per_group": 2, "min_price": 5.0,
            "min_avg_amount_20d": 30_000_000.0, "capital": 1_000_000.0, "target_exposure": 1.0,
            "per_stock_budget_suggested": 100_000.0, "current_holdings_count": 0,
            "keep": [], "sell": [], "buy": [], "target_portfolio": [], "regime_override_warning": "",
        }
        md = render_daily_report_md({"data_cutoff_date": "2026-12-11"}, regime, plan, top)
        self.assertIn("| 1 | `600519` |", md)
        self.assertNotIn("| nan |", md)
        self.assertIn("| 正常 |", md)
