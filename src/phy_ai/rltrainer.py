'''
main rl trainer for the drone
'''

import os
import sys
import time
import argparse
from pathlib import Path

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

import worldconfig as cfg
from phy_ai.rlenv import EmdenRedTeamEnv


def make_env_fn(curriculum_stage: int, seed: int):
    """Top-level picklable factory for Windows SubprocVecEnv."""
    def _init():
        env = EmdenRedTeamEnv(curriculum_stage=curriculum_stage, max_steps=450, seed=seed)
        return Monitor(env)
    return _init


class CombatStatsCallback(BaseCallback):
    """Logs live 3D kamikaze direct-hit rate, intercept rate, and closest approach during PPO training."""

    def __init__(self, log_every: int = 25000):
        super().__init__()
        self.log_every = log_every
        self.last_log = 0
        self.ep_hits = []
        self.ep_kills = []
        self.ep_min_dist = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.ep_hits.append(1.0 if info.get("kamikaze_hit", False) else 0.0)
                self.ep_kills.append(1.0 if info.get("killed", False) else 0.0)
                self.ep_min_dist.append(float(info.get("min_dist", 20.0)))

        if (self.num_timesteps - self.last_log) >= self.log_every and self.ep_hits:
            self.last_log = self.num_timesteps
            n = min(100, len(self.ep_hits))
            hr = 100.0 * float(np.mean(self.ep_hits[-n:]))
            kr = 100.0 * float(np.mean(self.ep_kills[-n:]))
            md = float(np.mean(self.ep_min_dist[-n:]))
            print(
                f"  [Steps {self.num_timesteps:7d}] Last {n:3d} sorties -> "
                f"Direct Hit: {hr:5.1f}% | Shot Down: {kr:5.1f}% | Avg Closest 3D: {md:4.2f}m"
            )
        return True


class RedPolicyONNX(nn.Module):
    """Deterministic actor MLP matching SB3 PPO predict(deterministic=True)."""

    def __init__(self, policy_net: nn.Module, action_net: nn.Module):
        super().__init__()
        self.policy_net = policy_net
        self.action_net = action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.action_net(self.policy_net(obs)), -1.0, 1.0)


def export_ppo_to_onnx(model: PPO, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    actor = RedPolicyONNX(
        model.policy.mlp_extractor.policy_net.eval().cpu(),
        model.policy.action_net.eval().cpu(),
    ).eval()

    dummy = torch.zeros((1, cfg.RL_OBS_DIM), dtype=torch.float32)
    export_kwargs = dict(
        input_names=["obs"],
        output_names=["action"],
        opset_version=14,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(actor, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(actor, dummy, str(out_path), **export_kwargs)

    onnx.checker.check_model(onnx.load(str(out_path)))

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    test_obs = np.random.uniform(-1.0, 1.0, size=(1, cfg.RL_OBS_DIM)).astype(np.float32)
    with torch.no_grad():
        pt_out = actor(torch.from_numpy(test_obs)).numpy()
    ort_out = sess.run(None, {"obs": test_obs})[0]
    max_err = float(np.max(np.abs(pt_out - ort_out)))
    print(
        f"Exported Kamikaze RL ONNX -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB) "
        f"| max_diff={max_err:.2e}"
    )


def evaluate_onnx_policy(onnx_path: Path, n_episodes: int = 40) -> None:
    """Evaluates the exported ONNX Kamikaze Red-Team attacker against full-strength Emden."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    env = EmdenRedTeamEnv(curriculum_stage=1, max_steps=450, seed=9999)

    direct_hits, kills, timeouts = 0, 0, 0
    closest_dists = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=9000 + ep)
        done = False
        info = {}
        while not done:
            act = sess.run(None, {"obs": obs[None, :]})[0][0]
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        closest_dists.append(float(info.get("min_dist", 20.0)))
        if info.get("kamikaze_hit"):
            direct_hits += 1
        elif info.get("killed"):
            kills += 1
        else:
            timeouts += 1

    print(
        f"\n=== FINAL KAMIKAZE RED-TEAM EVALUATION ({n_episodes} sorties vs full Emden) ===\n"
        f"  Direct 3D Hits on Emden (<=0.85m) : {direct_hits}/{n_episodes} ({100.0*direct_hits/n_episodes:.1f}%)\n"
        f"  Intercepted by Emden              : {kills}/{n_episodes} ({100.0*kills/n_episodes:.1f}%)\n"
        f"  Timeout                           : {timeouts}/{n_episodes} ({100.0*timeouts/n_episodes:.1f}%)\n"
        f"  Mean Closest 3D Approach          : {float(np.mean(closest_dists)):.2f} m"
    )


def train_red_team(stage0_steps: int = 100_000, stage1_steps: int = 350_000, n_envs: int = 6) -> None:
    t0 = time.perf_counter()
    save_dir = cfg.DATASETS_DIR / "runs" / "ppo_redteam_v2"
    save_dir.mkdir(parents=True, exist_ok=True)
    onnx_out = Path(cfg.RL_RED_ONNX_PATH)

    print(f"=== STAGE 4.5.2: KAMIKAZE PPO RED-TEAM TRAINING ({stage0_steps + stage1_steps:,} steps, {n_envs} workers) ===")
    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv

    print(f"\n--- Curriculum Stage 0: Terminal Dive & Impact Warmup ({stage0_steps:,} steps) ---")
    env0 = vec_cls([make_env_fn(0, 100 + i) for i in range(n_envs)])
    model = PPO(
        "MlpPolicy",
        env0,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=nn.Tanh),
        device="cpu",
        verbose=0,
        seed=42,
    )
    model.learn(total_timesteps=stage0_steps, callback=CombatStatsCallback(25_000), progress_bar=False)
    env0.close()

    print(f"\n--- Curriculum Stage 1: Full-Strength Emden Evasion & Strike ({stage1_steps:,} steps) ---")
    env1 = vec_cls([make_env_fn(1, 500 + i) for i in range(n_envs)])
    model.set_env(env1)
    model.ent_coef = 0.005
    model.learn(
        total_timesteps=stage1_steps,
        reset_num_timesteps=False,
        callback=CombatStatsCallback(25_000),
        progress_bar=False,
    )
    env1.close()

    model.save(str(save_dir / "ppo_kamikaze_final.zip"))
    export_ppo_to_onnx(model, onnx_out)
    print(f"Total PPO training time: {(time.perf_counter() - t0) / 60.0:.1f} min")

    evaluate_onnx_policy(onnx_out, n_episodes=40)


def main():
    parser = argparse.ArgumentParser(description="Emden Stage 4.5.2: Kamikaze PPO Red-Team Trainer")
    parser.add_argument("--stage0", type=int, default=100_000, help="Stage 0 warmup steps")
    parser.add_argument("--stage1", type=int, default=350_000, help="Stage 1 full-combat steps")
    parser.add_argument("--envs", type=int, default=6, help="Parallel CPU workers (default: 6)")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing ONNX policy only")
    args = parser.parse_args()

    if args.eval_only:
        evaluate_onnx_policy(Path(cfg.RL_RED_ONNX_PATH), n_episodes=40)
    else:
        train_red_team(stage0_steps=args.stage0, stage1_steps=args.stage1, n_envs=args.envs)


if __name__ == "__main__":
    main()