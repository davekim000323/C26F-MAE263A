# MAE 263A squeegee arm

Code for the MAE 263A (UCLA, Fall 2026) 4-DOF squeegee arm. Base yaw plus three pitch joints, Dynamixel MX-28AR motors on a U2D2, Protocol 2.0 at 57600 baud.

![Digital twin in simulation](digital_twin/twin_sim.png)

| Folder | Content |
| --- | --- |
| `digital_twin/` | Browser GUI and local server. Click the table to move the blade, sweep and square demos, auto sweep, cube mode, calibration wizard |
| `rl_sweep/` | MuJoCo environment, PPO training, exported policies for the cube sweep and cube push |
| `motor_control_squeegee/` | Driver, kinematics, Protocol 2.0 motor simulator, CLI (`arm.py`), wiring guide (`GUIDE.md`) |
| `cad-meshes/arm/` | Fusion CAD bodies (STL) the twin draws, `manifest.json` gives the frame and joint points |
| `launch/` | Windows shortcut for the twin in simulation |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows .venv\Scripts\pip install -r requirements.txt
```

`requirements.txt` covers the twin, the hardware and the tests. `mujoco` and `numpy` are needed only for the RL cube mode. Without them, Cube mode still runs the scripted IK path.

## Run the twin in simulation

```bash
cd digital_twin
../.venv/bin/python twin_server.py
```

The browser opens http://127.0.0.1:8263. Nothing on the motor bus is touched. three.js is vendored in `web/vendor`, so no internet is needed.

- Click the table (3D view or Top View plot) to move the blade there. Shift-click adds waypoints.
- Hop, Line, Joint pick the path. Hop lifts 25 mm, crosses, lowers. Line keeps the blade on a straight line. Joint is a quintic in joint space.
- Cube mode. Click a cube spot, then an optional end point toward the base, then Run. RL policy or Scripted IK.
- Sweep, Square, Auto sweep in the Motion panel. Space is STOP, Esc is E-STOP.

`python twin_server.py --lan` serves the simulation to other devices on the same Wi-Fi and prints the link. `--lan` refuses `--hardware`. On Windows, `launch/arm_twin_sim.bat` does the same on port 8264.

## Run the twin on the real arm

1. Wire the arm and set motor IDs as in `motor_control_squeegee/GUIDE.md`. Close any other program that holds the U2D2 port.
2. Check `motor_control_squeegee/config.json`. IDs (base 3, shoulder 5, elbow 2, wrist 1), `d1` 107.92 mm, `G` 90 mm, `wrist_axis` parallel.
3. Start with the hardware flag.

   ```bash
   cd digital_twin
   ../.venv/bin/python twin_server.py --hardware
   ```

   At startup the server switches torque OFF on every motor if any was still holding from an earlier run. Hold the arm before you start it.
4. Calibrate once per arm with Calibrate the real arm (type CALIBRATE). Torque stays off. Hold every link straight up with the base facing forward, Capture, check the GUI follows the real arm, Save. This writes `motor_control_squeegee/calibration.json`. `calibration.example.json` is the demo arm of 2026-12-03 and is valid only for that arm and that horn mounting.
5. Real arm, type HARDWARE. The twin now mirrors the real joints with torque off.
6. Hold the arm near straight up, Torque on, type ON. Start with small slider moves at 5 deg/s, then single clicks in Hop mode.

| Safety rule | How |
| --- | --- |
| Hardware is opt-in | `--hardware` at launch, typed HARDWARE to connect, typed ON for torque |
| Torque off at startup | With `--hardware`, any motor still holding is switched off before anything else |
| Plan before move | The full path is planned and every sample checked (limits, blade floor 0.5 mm, joints 3 and 4 above 30 mm) before anything moves |
| Speed | 5 deg/s at connect, capped at `max_speed_deg_s` (45) |
| Lag and faults | A joint more than 12 deg behind for 0.4 s, or a motor hardware error, stops the move and holds |
| Dead-man | During a hardware move the arm holds if the browser stops polling for 1 s |
| STOP and E-STOP | STOP holds the present pose. E-STOP is torque off, the arm falls, so hold it |
| Other web pages | Bound to 127.0.0.1, every command needs a custom header other sites cannot send |

The sim runs the real `driver.Arm` code against `sim.py` motors that speak Protocol 2.0 bytes. It does not model gravity, torque, cable drag or collisions between links.

## RL cube sweep

`rl_sweep/sweep_env.py` is a MuJoCo model built from the exact kinematics. The blade (100 mm across the arm, 45 mm along the tool) is a mocap body placed by forward kinematics, so it pushes a 25 mm cube with real contact. Action is a blade-edge Cartesian step of up to 12 mm per 0.1 s, IK picks the pitch nearest -90 deg, and the step shrinks until every joint moves at most 6 deg.

| Policy | Task | Result |
| --- | --- | --- |
| `policy.npz` | Sweep the cube home (centre within 120 mm of the base), spawn r 130 to 220 mm, az within 55 deg | 119 of 126 grid cubes home |
| `policy_line.npz` | Push the cube to a clicked end point toward the base | 91.3 % of 300 held-out pairs (cube within 15 mm of the end point) |

Both are PPO (Stable-Baselines3, MLP 256 x 256) with potential-based shaping (Ng, Harada and Russell 1999) plus action-rate and joint-speed penalties. In the comparison PBRS reached 95 % success at 200k steps, while the ManiSkill PullCube staged reward stayed at 0 because its 1 cm reach gate is too strict for a blade. The twin rolls the policy out in MuJoCo from the clicked cube, then plays the joint path open loop through the same checks as every other move. If the policy misses in the model, the scripted IK path runs instead. The policies run with numpy only.

Train and export (CPU is enough).

```bash
cd rl_sweep
pip install -r requirements-train.txt
python train.py --reward pbrs --steps 1200000 --out runs/pbrs
python plot_compare.py                                   # learning curves of runs/*/eval.csv
python export_policy.py runs/pbrs/model_300000 policy.npz
```

`--line_frac` sets the share of episodes with a push end point, and the `LINE_INWARD_P` environment variable the share of those that push toward the base. `policy_line.npz` was trained on inward pushes only (`LINE_INWARD_P=1.0`, reward `pbrs_goal`).

## Tests

```bash
cd motor_control_squeegee && ../.venv/bin/python -m pytest -q     # 44 tests, driver, kinematics, sim motors
cd digital_twin && ../.venv/bin/python -m pytest -q               # 16 tests, twin safety, planning, CAD
```

No hardware is needed. Each suite takes about a minute.

## Kinematics

Craig modified DH, servo 0 on every joint = all links vertical. `d1` 107.92 mm (shoulder axis above the table), `a1` 37.4, `a2` 75, `a3` 80, tool `G` 90 mm (45 mm holder plus 45 mm blade). With joint limits of 0 +-90 deg, the blade straight down and joints 3 and 4 above 30 mm, the edge reaches the table from r 146 to 190 mm. The driver tilts the blade as little as needed outside that band, which the GUI shows as the orange band. Closed form FK and IK are in `motor_control_squeegee/kinematics.py`.
