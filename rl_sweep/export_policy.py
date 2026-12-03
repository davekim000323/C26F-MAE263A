"""SB3 PPO MlpPolicy to npz so the twin runs it with numpy only. Usage: python export_policy.py runs/x/model_300000 policy.npz"""
import sys
import numpy as np
from stable_baselines3 import PPO

model = PPO.load(sys.argv[1], device='cpu')
sd = {k: v.cpu().numpy() for k, v in model.policy.state_dict().items()}
out = {}
layers = sorted({k.split('.')[2] for k in sd if k.startswith('mlp_extractor.policy_net.')}, key=int)
for i, l in enumerate(layers):
    out['W%d' % i] = sd['mlp_extractor.policy_net.%s.weight' % l]
    out['b%d' % i] = sd['mlp_extractor.policy_net.%s.bias' % l]
out['Wout'], out['bout'] = sd['action_net.weight'], sd['action_net.bias']
out['log_std'] = sd['log_std']
np.savez(sys.argv[2], **out)
print('wrote', sys.argv[2], {k: v.shape for k, v in out.items()})
