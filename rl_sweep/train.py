"""Train PPO on SweepEnv with one reward function, eval success logged every --eval_every steps (2026-12-03).

  python train.py --reward pbrs --steps 1200000 --out runs/pbrs
  python train.py --reward pbrs_smooth --init runs/pbrs/model_200000 --rmax 0.22 --az 55 --out runs/ft
  python export_policy.py runs/ft/model_300000 policy.npz
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_env import SweepEnv  # noqa: E402


def evaluate(policy_fn, n=60, seed0=10_000, line_frac=0.0):
    env = SweepEnv(reward='sparse', line_frac=line_frac)
    ok, steps, jerk = 0, [], []
    for k in range(n):
        obs, _ = env.reset(seed=seed0 + k)
        prev = np.zeros(3)
        for t in range(env.max_steps):
            a = policy_fn(obs)
            jerk.append(float(np.sum((a - prev) ** 2)))
            prev = a
            obs, r, te, tr, info = env.step(a)
            if te or tr:
                break
        ok += info['success']
        if info['success']:
            steps.append(t + 1)
    return ok / n, (float(np.mean(steps)) if steps else float('nan')), float(np.mean(jerk))


class EvalLog(BaseCallback):
    def __init__(self, path, every, line=False):
        super().__init__()
        self.line = line
        self.path, self.every, self.next = path, every, every
        self.t0 = time.time()
        with open(path, 'w', newline='') as f:
            csv.writer(f).writerow(['steps', 'success', 'steps_to_success', 'action_rate', 'wall_s',
                                    'ep_reward', 'ep_len', 'line_success'])

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            fn = lambda o: self.model.predict(o, deterministic=True)[0]
            s, n, j = evaluate(fn)
            sl = float('nan')
            if self.line:
                sl, _, _ = evaluate(fn, line_frac=1.0)
                print('%8d  line success %.2f' % (self.num_timesteps, sl), flush=True)
            buf = self.model.ep_info_buffer
            er = float(np.mean([e['r'] for e in buf])) if buf else float('nan')
            el = float(np.mean([e['l'] for e in buf])) if buf else float('nan')
            with open(self.path, 'a', newline='') as f:
                csv.writer(f).writerow([self.num_timesteps, s, n, j, round(time.time() - self.t0), er, el, sl])
            print('%8d  success %.2f  steps %.1f  action_rate %.3f' % (self.num_timesteps, s, n, j), flush=True)
            self.model.save(os.path.join(os.path.dirname(self.path), 'model_%d' % self.num_timesteps))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reward', default='staged')
    ap.add_argument('--steps', type=int, default=1_200_000)
    ap.add_argument('--envs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init', default=None, help='fine-tune from this model zip')
    ap.add_argument('--out', required=True)
    ap.add_argument('--eval_every', type=int, default=100_000)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--rmax', type=float, default=0.210, help='spawn radius max, m')
    ap.add_argument('--az', type=float, default=40.0, help='spawn half angle, deg')
    ap.add_argument('--line_frac', type=float, default=0.0, help='share of free-goal episodes')
    ap.add_argument('--subproc', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    rmin = 0.150 if a.rmax == 0.210 else 0.130                 # wider spawn band once rmax is changed
    VE = SubprocVecEnv if a.subproc else DummyVecEnv
    venv = VE([lambda: SweepEnv(reward=a.reward, spawn_r=(rmin, a.rmax), spawn_az_deg=a.az, line_frac=a.line_frac)
               for _ in range(a.envs)])
    venv.seed(a.seed)
    venv = VecNormalize(VecMonitor(venv), norm_obs=False, norm_reward=True, gamma=0.99)
    if a.init:
        model = PPO.load(a.init, env=venv, device=a.device)
    else:
        model = PPO('MlpPolicy', venv, n_steps=256, batch_size=256, n_epochs=10, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=[256, 256]), seed=a.seed, device=a.device, verbose=0)
    model.learn(a.steps, callback=EvalLog(os.path.join(a.out, 'eval.csv'), a.eval_every, a.line_frac > 0))
    model.save(os.path.join(a.out, 'final'))


if __name__ == '__main__':
    main()
