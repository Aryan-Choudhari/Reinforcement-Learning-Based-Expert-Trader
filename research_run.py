"""Run a seeded daily-bar comparison without generating per-model chart galleries."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch

from config import TradingConfig
from data_handler_universal import UniversalDataHandler
from main_universal import ensure_featured_data_exists, load_all_featured_data, prepare_environment_data
from universal_trainer import UniversalMultiStockTrainer


def run(raw_dir, output, seeds, episodes):
    sources = sorted(raw_dir.glob("*.csv"))
    if len(sources) < 2:
        raise ValueError("Supply at least two raw daily-bar CSV files.")

    output.mkdir(parents=True, exist_ok=False)
    features = output / "features"
    if not ensure_featured_data_exists(str(raw_dir), str(features)):
        raise RuntimeError("Feature generation failed.")
    stocks = load_all_featured_data(str(features))
    if not stocks or len(stocks) != len(sources):
        raise RuntimeError("Some raw files were omitted during preparation.")

    config = TradingConfig()
    config.EPISODES = episodes
    config.MODELS_TO_TRAIN = ["simple_residual", "deep_dueling", "attention"]
    config.FEATURE_GROUP = "comprehensive"
    config.MEMORY_SIZE = 8192
    config.REPLAY_INTERVAL = 16
    config.EPS_DECAY_STEPS = 50_000

    handler = UniversalDataHandler(config)
    prepared = handler.prepare_all_stocks_for_universal_training(stocks)
    data, columns = prepare_environment_data(prepared, handler)
    if len(data) != len(sources):
        raise RuntimeError("Some stocks were omitted before the chronological split.")

    manifest = {
        "seeds": seeds,
        "episodes": episodes,
        "models": config.MODELS_TO_TRAIN,
        "feature_group": config.FEATURE_GROUP,
        "replay_capacity": config.MEMORY_SIZE,
        "replay_interval": config.REPLAY_INTERVAL,
        "epsilon_decay_steps": config.EPS_DECAY_STEPS,
        "transaction_cost_per_side": config.TRANSACTION_COST,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "dependencies": {name: version(name) for name in ("torch", "pandas", "numpy", "scikit-learn", "pandas-ta")},
        "stock_order": list(data),
        "inputs": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }
    splitter = UniversalMultiStockTrainer(config, save_dir=str(output))
    train, validation, test = splitter.prepare_universal_dataset(data, columns)
    for label, split in (("training", train), ("validation", validation), ("test", test)):
        windows = {(frame.timestamp.iloc[0], frame.timestamp.iloc[-1]) for frame in split.values()}
        if len(windows) != 1:
            raise ValueError(f"Supply stocks with a shared {label} window for this study.")
        start, end = windows.pop()
        manifest[f"{label}_window"] = [str(start), str(end)]
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")

    audits = []
    for seed in seeds:
        config.SEED = seed
        trainer = UniversalMultiStockTrainer(config, save_dir=str(output / f"seed-{seed}"))
        trainer.common_features = columns
        trainer.train_all_universal_models_parallel(train, validation)
        results = trainer.evaluate_universal_models_on_test(test, charts=False)
        if {result["model_name"] for result in results} != set(config.MODELS_TO_TRAIN):
            raise RuntimeError(f"Missing model results for seed {seed}.")
        audits.append(trainer.save_policy_audit(results, test).assign(seed=seed))

    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(output / "policy_audit.csv", index=False)
    baseline = audit[audit.policy == "always_long_entry"][["seed", "stock", "return"]]
    paired = audit.merge(baseline.rename(columns={"return": "fixed_return"}), on=["seed", "stock"],
                         validate="many_to_one")
    paired["excess_vs_fixed"] = paired["return"] - paired["fixed_return"]
    paired["excess_vs_buy_and_hold"] = paired["return"] - paired["buy_and_hold_return"]
    summary = paired.groupby(["policy", "seed"])[
        ["return", "buy_and_hold_return", "excess_vs_fixed", "excess_vs_buy_and_hold",
         "hold_signals", "long_entry_signals", "short_entry_signals"]
    ].mean().reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    args = parser.parse_args()
    if args.episodes < 1 or len(set(args.seeds)) != len(args.seeds) or any(not 0 <= n < 2**32 for n in args.seeds):
        parser.error("Use at least one episode and distinct unsigned 32-bit seeds.")
    run(args.raw_data, args.output, args.seeds, args.episodes)
