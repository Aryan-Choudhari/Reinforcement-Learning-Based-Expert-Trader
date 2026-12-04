# What nine DQN traders actually learned

**Aryan Choudhari** · MS Financial Engineering, NYU Tandon · [aryanchoudhari09@gmail.com](mailto:aryanchoudhari09@gmail.com)

I started with agents trained separately on each stock, then trained one agent per architecture across multiple US stocks. I wanted to see whether sharing experience across stocks would produce different trading decisions on later dates. The most useful result came when I replayed the three models tied for first place. All three made the same decision throughout the test.

> **Disclaimer**  
> This project is strictly for research and educational purposes. It is not financial advice. Always use paper trading and proper risk controls before any real-world deployment.

## Results at a glance

| Question | What I found |
|---|---|
| Did three models tie? | Yes. The archived checkpoints for `simple_residual`, `deep_dueling`, and `attention` each reproduced **+37.87% average return** and **4,624 trade events** across the 18 test stocks under the original simulator. |
| What did those policies learn? | Each model requested a long entry on all **8,694** decisions. A fixed always-long-entry policy reproduced their actions, trades, and portfolio paths on every stock under the same execution rules. |
| Was the test on unseen stocks? | I tested on the final 20% of each of the same 18 stocks, from **September 12, 2023 to August 15, 2025**. This was a chronological holdout of rows for known stocks. |
| Did the fresh next-open runs show an edge? | Buy and hold returned **+42.33%**. The fixed long-entry policy returned **+37.62%**. All nine DQN runs fell below buy and hold. The best single run was attention at **+37.96%**, and its advantage over the fixed policy appeared in only one seed. |

## Contents

- [1. Starting with separate agents](#1-starting-with-separate-agents)
- [2. Sharing training across stocks](#2-sharing-training-across-stocks)
- [3. Replaying the identical results](#3-replaying-the-identical-results)
- [4. Fixing the evaluation](#4-fixing-the-evaluation)
- [Re-evaluate the three architectures](#re-evaluate-the-three-architectures)
- [Run locally](#run-locally)
- [Archived benchmark results](#archived-benchmark-results)
- [What I would test next](#what-i-would-test-next)

## 1. Starting with separate agents

My early experiments trained and evaluated models one stock at a time. The archived sequential version kept separate checkpoints for each stock. That made it possible to inspect individual runs, but it left open whether the behavior depended on the stock I trained on. I moved to a shared agent to test performance on later data after training on different price histories.

## 2. Sharing training across stocks

The universal version trains one agent per architecture. Each training episode revisits the available stocks and feeds their transitions into the same replay buffer. I split each stock chronologically into 60% training, 20% validation, and 20% testing. Each model's scaler is fitted on the training rows. The validation and training results inform checkpoint selection, and the test rows are evaluated afterward.

I compared nine architectures across six feature groups. The agents chose among hold, request a long entry, and request a short entry. The environment handled exits, position limits, cash availability, and stops. That distinction matters because repeated long-entry requests can still produce many opens and closes. The simulator charges `TRANSACTION_COST = 0.0006` (0.06% per side). A separate slippage assumption is [OWNER TO FILL].

I parallelized training by architecture. The architecture and feature set varied together, so the ranking alone could not tell me which accounted for a difference between models. And because the same stocks appear in training and testing, this experiment did not measure generalization to unseen securities.

## 3. Replaying the identical results

The aggregate rows for the three top models matched much more closely than I expected. I checked how evaluation selected actions and loaded checkpoints. Each model loaded a separate checkpoint, and test actions came from the model's highest Q-value with exploration disabled.

The original output log and per-stock reports showed the same returns and trade counts on every test stock for those models. I reloaded the three checkpoints on CPU and compared per-stock action sequences, trades, and portfolio paths. Each model always requested a long entry. I then replaced the network with a fixed long-entry request and matched all three traces. The environment's exit and sizing rules explain how the same request generated an active trading path. The replay verifies the historical tie and gives me no evidence that learned action selection added value in that run.

The LSTM was different. Its saved aggregate figures were close, but the CPU replay diverged on two stocks. Rechecking those stocks on CUDA matched one of them. I also could not reproduce the reported risk table from the archived per-stock averages, so I leave those figures below as a record of what I originally reported.

## 4. Fixing the evaluation

Two archived reports gave different buy-and-hold returns. One computed a return on rolling-normalized prices. The other omitted the first test close when measuring benchmark returns. The original evaluator also counted terminal liquidations without reflecting their closing fees in the final portfolio value.

- **Trade after the decision bar.** Entries and rule-based exits decided at the close fill at the next open. Stop distances use only data available at decision time. The final open is executable, and any positions still open are settled at the final close.
- **Align buy and hold and settle terminal trades.** The benchmark starts with the same cash, buys at the first executable open, and sells at the final close with the same fee rate on both sides. It uses fractional shares. The simulator also pays short liabilities even if the final cash balance becomes negative.
- **Keep the comparison visible.** Each fresh run writes `policy_audit.csv` with the actual test dates, counts for each requested action, trade events, and per-stock metrics for the trained models and the always-long-entry policy. The benchmark columns report the same buy-and-hold calculation for each policy.
- **Remove known sources of future information.** The regime threshold uses volatility observed before the current row. Missing feature values use earlier values or a fixed warm-up fill instead of taking values from later rows. The default workflow writes a separate feature cache and results directory so that archived features and reports are preserved.

A next-open fill is still a simulation. Orders are sized at the opening print and assume that price is available to trade. The simulator makes no separate allowance for market impact or borrow fees. Stops are checked at the close and can fill through their trigger. The test stocks and dates were already used in the earlier project, so this is a historical re-evaluation of the same period.

## Re-evaluate the three architectures

I use the same comprehensive feature set for all three architectures in this comparison. The three seeds and equal training budget are fixed before evaluation. This is a short training study across the full available daily history. I retain the outcome of every seed and compare each policy with the same-execution always-long-entry rule and buy and hold.

```bash
CUDA_VISIBLE_DEVICES="" python research_run.py --raw-data Raw_Data --output study-output --episodes 6 --seeds 11 23 47
```

The comparison command requires common training, validation, and test windows across stocks. It records input hashes, dependency versions, settings, and stock order in `protocol.json`. It writes per-stock action counts and benchmark comparisons in `policy_audit.csv` and per-seed means in `summary.csv`. These are arithmetic means across separately simulated stock accounts, with each stock weighted equally.

### Full-window results

I trained three architectures for six episodes per seed on the complete archive for 18 stocks. I used data from January 2016 to October 2021 for training, October 2021 to September 2023 for validation, and September 12, 2023 to August 15, 2025 for testing. I used the existing training and validation score to select each checkpoint before replaying the test segment.

| Policy | Seed 11 | Seed 23 | Seed 47 |
|---|---:|---:|---:|
| Buy and hold | +42.33% | +42.33% | +42.33% |
| Always request a long entry | +37.62% | +37.62% | +37.62% |
| `simple_residual` | +36.39% | +17.14% | +6.14% |
| `deep_dueling` | +37.62% | +37.62% | +37.62% |
| `attention` | +37.96% | +29.68% | +37.62% |

Every `deep_dueling` run and one `attention` run requested a long entry at every decision. Changing the seed moved `simple_residual` from +6.14% to +36.39%. The attention run that beat the fixed policy improved its average return by **0.33 percentage points** and still trailed buy and hold by **4.37 points**. In this short study I found no consistent benefit from learned action selection across seeds, and none of the nine runs beat the passive benchmark on average return. The results use one already-inspected test period, the same stock universe across seeds, and six training episodes per model. I treat them as a diagnostic of this setup.

[Run protocol and input fingerprints](research/next_open_protocol.json) · [Full seed summary](research/next_open_summary.csv) · [Per-stock returns, risk metrics, and action counts](research/next_open_per_stock.csv)

## Run locally

The feature and evaluation checks were run with Python 3.12.14. Training all architectures can take substantially longer than the smoke test. A CUDA-capable GPU and at least 16 GB of RAM are recommended for a full run.

```bash
git clone https://github.com/Aryan-Choudhari/Reinforcement-Learning-Based-Expert-Trader.git
cd Reinforcement-Learning-Based-Expert-Trader
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

For a run on your own market data, create `Raw_Data/` and put one CSV per stock in it. Include `timestamp`, `open`, `high`, `low`, `close`, and `volume`. The loader requires at least 300 rows per stock and the workflow needs at least two stocks. The original data and checkpoints are local archive artifacts.

```bash
python main_universal.py
```

The workflow creates `Featured_Data_Causal/` and writes `universal_model_comparison.csv`, `policy_audit.csv`, per-stock reports, model checkpoints, and charts under `Universal_Trading_Results_Audited/`. Use a fresh feature directory if you replace the raw inputs. Configuration, including the model list and training budget, lives in [config.py](config.py).

| Code | Role |
|---|---|
| [data_handler_universal.py](data_handler_universal.py) | Features, regime measures, and prepared stock data |
| [models.py](models.py) and [trading_agent.py](trading_agent.py) | DQN architectures, action selection, and replay |
| [trading_environment.py](trading_environment.py), [reward_function.py](reward_function.py), and [risk_manager.py](risk_manager.py) | Simulator accounting and execution rules, reward, and stop estimates |
| [universal_trainer.py](universal_trainer.py) and [main_universal.py](main_universal.py) | Training, held-out evaluation, and benchmark reporting |

## Archived benchmark results

Original test window field: [OWNER TO FILL: start date to end date]

Original best model versus benchmark: [OWNER TO FILL: best model and benchmark comparison]

| Benchmark | Return | Sharpe | Maximum drawdown |
|---|---|---|---|
| Buy & Hold (same test window) | [OWNER TO FILL: return] | [OWNER TO FILL: Sharpe] | [OWNER TO FILL: max drawdown] |

<details>
<summary>Original reported model tables</summary>

The return and trade-count ranking comes from the archived 18-stock run and uses $100,000 starting cash per stock. The risk table and trade diagnostics are historical reporting and should be treated as unverified. The original aggregate trade count includes entry and exit events.

**Top Performing Models:**

| Rank | Model | Feature Group | Avg Return | Final Value | Trades | Trades/Stock |
|------|-------|---------------|------------|-------------|--------|--------------|
| 1 | simple_residual | volume_microstructure | +37.87% | $137,871 | 4,624 | 256.9 |
| 2 | deep_dueling | comprehensive | +37.87% | $137,871 | 4,624 | 256.9 |
| 3 | attention | comprehensive | +37.87% | $137,871 | 4,624 | 256.9 |
| 4 | lstm | multi_timeframe | +37.87% | $137,866 | 4,638 | 257.7 |
| 5 | dueling | mean_reversion | +36.70% | $136,698 | 4,670 | 259.4 |
| 6 | hybrid_cnn_lstm | trend_volatility | +34.91% | $134,913 | 4,538 | 252.1 |
| 7 | simple_dropout | trend_volatility | +31.53% | $131,525 | 4,888 | 271.6 |
| 8 | simple_dqn | price_momentum | +22.86% | $122,865 | 5,098 | 283.2 |
| 9 | transformer | multi_timeframe | +17.69% | $117,691 | 5,186 | 288.1 |

**Risk-Adjusted Performance:**

| Metric | simple_residual | deep_dueling | attention | lstm | transformer |
|--------|-----------------|--------------|-----------|------|-------------|
| Avg Sharpe Ratio | 0.523 | 0.523 | 0.523 | 0.522 | 0.289 |
| Avg Sortino Ratio | 0.745 | 0.745 | 0.745 | 0.744 | 0.416 |
| Avg Max Drawdown | 29.8% | 29.8% | 29.8% | 29.8% | 32.1% |
| Consistency Score | 0.87 | 0.87 | 0.87 | 0.87 | 0.73 |

**Trade Performance Analysis:**

| Model | Total Trades | Avg Trade/Stock | Win Rate | Profit Factor | Avg Hold Period |
|-------|--------------|-----------------|----------|---------------|-----------------|
| simple_residual | 4,624 | 256.9 | 58.3% | 1.42 | 12.4 days |
| deep_dueling | 4,624 | 256.9 | 58.3% | 1.42 | 12.4 days |
| attention | 4,624 | 256.9 | 58.3% | 1.42 | 12.4 days |
| lstm | 4,638 | 257.7 | 58.2% | 1.41 | 12.5 days |
| transformer | 5,186 | 288.1 | 52.1% | 1.18 | 14.8 days |

</details>

## What I would test next

I would freeze the benchmark, feature set, costs, and checkpoint-selection rule before opening a new holdout. I would run the same next-open and benchmark protocol on a separate group of stocks and on later data. I would test a longer training budget using validation results, then freeze it for the new holdout. Then I would consider the earlier higher-frequency idea with a slower signal schedule and its own fill assumptions. I would want paper-trading evidence before treating a historical result as actionable. Past performance does not guarantee future results.

## License

[MIT](LICENSE). The authors are not responsible for financial losses incurred from the use of this software.
