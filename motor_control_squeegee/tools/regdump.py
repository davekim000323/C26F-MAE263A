"""Read-only register dump of the arm motors. Torque is not touched."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from driver import MX, Bus, find_port, signed
cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.json")))
bus = Bus(find_port(cfg["port"]), cfg["baud"])
try:
    for name in ("joint1", "joint2", "joint3", "joint4"):
        i = cfg["joints"][name]["id"]
        r = {k: bus.read(i, getattr(MX, k)) for k in ("TORQUE", "OP_MODE", "DRIVE_MODE", "HOMING", "MIN_POS", "MAX_POS", "GOAL", "POS", "HW_ERROR")}
        for k in ("HOMING", "GOAL", "POS"):
            r[k] = signed(r[k], 4)
        print(name, "ID", i, r)
finally:
    bus.close()
