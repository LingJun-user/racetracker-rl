"""Tests for replay, targets, training and checkpoints."""
import numpy as np
import pytest
import torch

from racetrack_rl.agents.dqn import DQNAgent, DQNConfig, td_targets
from racetrack_rl.agents.replay_buffer import ReplayBuffer, Transition
from racetrack_rl.utils.seed import seed_everything


def transition(i: int) -> Transition:
    return Transition(np.array([i, 0], dtype=np.float32), i % 2, float(i),
                      np.array([i + 1, 0], dtype=np.float32), False, i % 2 == 1)


def test_replay_wrap_and_seed():
    a, b = ReplayBuffer(3, 2, 12), ReplayBuffer(3, 2, 12)
    for i in range(5):
        a.add(transition(i))
        b.add(transition(i))
    assert len(a) == 3
    batch = a.sample(3)
    assert set(batch["rewards"]) == {2, 3, 4}
    np.testing.assert_array_equal(batch["obs"], b.sample(3)["obs"])
    with pytest.raises(ValueError):
        a.sample(4)
    with pytest.raises(ValueError):
        a.add(Transition(np.zeros(3), 0, 0, np.zeros(2), False))


def test_bootstrap_only_masks_termination():
    actual = td_targets(torch.tensor([1., 1.]), torch.tensor([True, False]),
                        torch.tensor([10., 10.]), 0.9)
    torch.testing.assert_close(actual, torch.tensor([1., 10.]))


def test_update_and_checkpoint(tmp_path):
    seed_everything(2)
    config = DQNConfig(batch_size=2, capacity=4, warmup=2, target_interval=2)
    agent = DQNAgent(2, 2, config, seed=2)
    assert agent.update() is None
    agent.observe(transition(0))
    agent.observe(transition(1))
    metrics = agent.update()
    assert np.isfinite(metrics["loss"])
    assert agent.target_syncs == 1
    path = tmp_path / "model.pt"
    agent.save(path)
    restored = DQNAgent(2, 2, config)
    restored.load(path)
    x = np.array([1, 2], dtype=np.float32)
    torch.testing.assert_close(agent.online(torch.from_numpy(x)), restored.online(torch.from_numpy(x)))
    assert agent.act(x) == restored.act(x)
    assert restored.steps == agent.steps


def test_seed_reproducibility():
    seed_everything(17)
    a = DQNAgent(2, 2, DQNConfig(capacity=64))
    seed_everything(17)
    b = DQNAgent(2, 2, DQNConfig(capacity=64))
    for x, y in zip(a.online.parameters(), b.online.parameters()):
        torch.testing.assert_close(x, y)

def test_numpy_action_dimension_checkpoint(tmp_path):
    agent = DQNAgent(2, np.int64(2), DQNConfig(capacity=64))
    path = tmp_path / "numpy-dimension.pt"
    agent.save(path)
    restored = DQNAgent(2, 2, DQNConfig(capacity=64))
    restored.load(path)
    assert restored.action_dim == 2
