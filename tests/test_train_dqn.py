"""Exercise the training entry point on a standard Gymnasium environment."""
import csv
import json

from scripts.train import train


def test_cartpole_training(tmp_path):
    config = {"seed": 0, "reward": {"beta": 0}, "env": {"id": "CartPole-v1"},
              "agent": {"capacity": 128, "batch_size": 8, "warmup": 8,
                        "hidden": [16, 16], "target_interval": 20},
              "eval_interval": 100, "eval_episodes": 1}
    train(config, seed=0, steps=200, output=tmp_path)
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "last.pt").exists()
    assert json.loads((tmp_path / "eval.json").read_text())["mean_return"] > 0
    with (tmp_path / "train.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert int(rows[-1]["step"]) == 200
