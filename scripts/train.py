"""Train a discrete DQN on Gymnasium or an injected race environment factory."""
import argparse
import csv
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import yaml

from racetrack_rl.agents.dqn import DQNAgent, DQNConfig
from racetrack_rl.agents.replay_buffer import Transition
from racetrack_rl.utils.seed import seed_everything


def resolve(name: str):
    module, symbol = name.split(":", 1)
    return getattr(importlib.import_module(module), symbol)


def make_env(config: dict, evaluation: bool = False):
    """Factories receive the environment config and evaluation flag."""
    if "factory" in config:
        return resolve(config["factory"])(config, evaluation=evaluation)
    return gym.make(config.get("id", "CartPole-v1"))


def evaluate(env, agent: DQNAgent, episodes: int, seed: int) -> dict:
    returns, successes = [], []
    for i in range(episodes):
        obs, info = env.reset(seed=seed + i)
        total = 0.0
        while True:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs, explore=False))
            total += reward
            if terminated or truncated:
                break
        returns.append(total)
        if "success" in info:
            successes.append(float(info["success"]))
    result = {"mean_return": sum(returns) / episodes}
    if successes:
        result["success_rate"] = sum(successes) / len(successes)
    return result


def train(config: dict, seed: int, steps: int, output: Path) -> None:
    for key in ("seed", "reward", "env", "agent"):
        if key not in config:
            raise ValueError(f"Missing configuration section: {key}")
    if steps <= 0:
        raise ValueError("steps must be positive")
    seed_everything(seed)
    env_config = {**config["env"], "reward": config["reward"]}
    env = make_env(env_config)
    eval_env = make_env(env_config, evaluation=True)
    try:
        if not isinstance(env.action_space, gym.spaces.Discrete) or len(env.observation_space.shape) != 1:
            raise ValueError("DQN requires vector observations and discrete actions")
        agent = DQNAgent(env.observation_space.shape[0], env.action_space.n,
                         DQNConfig(**config["agent"]), seed=seed)
        curriculum = None
        if config["env"].get("curriculum_factory"):
            curriculum = resolve(config["env"]["curriculum_factory"])(config["env"])
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.yaml").write_text(yaml.safe_dump({**config, "seed": seed}, allow_unicode=True), encoding="utf-8")
        interval = int(config.get("eval_interval", 10_000))
        episodes = int(config.get("eval_episodes", 20))
        if interval <= 0 or episodes <= 0:
            raise ValueError("Evaluation interval and episodes must be positive")
        eval_stats = {}
        def reset(episode: int):
            options = None
            if curriculum is not None:
                options = {"track_id": curriculum.select(episode, eval_stats)}
            return env.reset(seed=seed if episode == 0 else None, options=options)[0]
        obs = reset(0)
        episode, total = 0, 0.0
        metrics = {}
        best = float("-inf")
        fields = ["episode", "step", "return", "success", "epsilon", "loss", "q_mean",
                  "target_syncs", "eval_success_rate", "eval_return", "track_id", "seed"]
        with (output / "train.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for step in range(1, steps + 1):
                action = agent.act(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                agent.observe(Transition(obs, action, reward, next_obs, terminated, truncated))
                update = agent.update()
                if update is not None:
                    metrics = update
                total += reward
                obs = next_obs
                done = terminated or truncated
                if step % interval == 0 or step == steps:
                    eval_stats = evaluate(eval_env, agent, episodes, seed + 100_000)
                    if curriculum is not None:
                        curriculum.update(eval_stats)
                    score = eval_stats.get("success_rate", eval_stats["mean_return"])
                    if score > best:
                        best = score
                        agent.save(output / "best.pt")
                    (output / "eval.json").write_text(json.dumps(eval_stats, indent=2), encoding="utf-8")
                if done or step % interval == 0 or step == steps:
                    writer.writerow({"episode": episode, "step": step, "return": total,
                                     "success": info.get("success", "") if done else "",
                                     "epsilon": agent.epsilon, **metrics,
                                     "eval_success_rate": eval_stats.get("success_rate", ""),
                                     "eval_return": eval_stats.get("mean_return", ""),
                                     "track_id": info.get("track_id", ""), "seed": seed})
                    stream.flush()
                if done:
                    episode += 1
                    total = 0.0
                    if step < steps:
                        obs = reset(episode)
        agent.save(output / "last.pt")
    finally:
        env.close()
        eval_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--output", type=Path, default=Path("runs/dqn"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    train(config, config["seed"] if args.seed is None else args.seed, args.steps, args.output)


if __name__ == "__main__":
    main()
