"""Run with: python -m pytest -q test_twin.py   (no hardware needed)"""
import os, sys, threading, time
import pytest
import twin_server as ts
from driver import ArmError

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture
def twin():
    t = ts.Twin(allow_hardware=False)       # twin_config.json, rotated (parallel) wrist. test_old_arm_* covers lateral
    t.arm.speed = 45
    threading.Thread(target=t.run, daemon=True).start()
    yield t


def wait(t, timeout=40):
    end = time.monotonic() + timeout
    while t.busy() and time.monotonic() < end:
        t.state()  # keeps the dead-man fed, like the browser does
        time.sleep(0.05)
    assert not t.busy()


def test_tip_move_reaches_target(twin):
    twin.move(dict(kind='tip', x=170, y=20, z=1, pitch=-90))
    wait(twin)
    s = twin.state()
    assert s['tip'] == pytest.approx([170, 20, 1], abs=0.5)  # one encoder count is ~0.4 mm at full reach
    assert s['pitch'] == pytest.approx(-90, abs=0.3)


def test_sweep_and_square_stay_above_floor(twin):
    for kind in ('sweep', 'square'):
        twin.move(dict(kind=kind))
        low = 1e9
        while twin.busy():
            s = twin.state()
            low = min(low, s['tip_height'])
            time.sleep(0.02)
        assert low >= twin.settings['table_clearance_mm'] - 0.15  # 4096-count rounding
        assert not twin.error


def test_floor_and_reach_refused(twin):
    # Below the table: the blade comes to rest on it instead (floor contact constraint).
    twin.move(dict(kind='tip', x=170, y=0, z=-20, pitch=-90))
    wait(twin)
    assert twin.state()['tip'][2] == pytest.approx(twin.settings['table_clearance_mm'], abs=0.3)
    with pytest.raises(ArmError, match='out of reach'):
        twin.move(dict(kind='tip', x=400, y=0, z=1, pitch=-90))
    with pytest.raises(ArmError, match='outside its limits'):
        twin.move(dict(kind='joints', joints=[0, 0, 120, 0]))
    assert not twin.busy()


def test_speed_capped(twin):
    with pytest.raises(ArmError):
        twin.set_speed(twin.arm.cfg['max_speed_deg_s'] + 1)


def test_stop_holds_and_estop_cuts_torque(twin):
    twin.move(dict(kind='sweep'))
    time.sleep(1.0)
    twin.stop()
    assert not twin.busy() and twin.arm.goal is not None
    twin.move(dict(kind='home'))
    time.sleep(0.5)
    twin.estop()
    assert twin.arm.goal is None and not twin.busy()
    with pytest.raises(ArmError, match='Torque is off'):
        twin.move(dict(kind='home'))
    twin.torque_on('ON')
    assert twin.arm.goal is not None


def test_hardware_needs_flag_and_word(twin):
    with pytest.raises(ArmError, match='--hardware'):
        twin.start_hardware('HARDWARE')
    twin.allow_hardware = True
    with pytest.raises(ArmError, match='Type HARDWARE'):
        twin.start_hardware('yes')
    assert twin.mode == 'sim'


def test_hardware_torque_needs_word(twin):
    twin.estop()
    twin.mode = 'hardware'  # pretend, still sim motors underneath
    with pytest.raises(ArmError, match='Type ON'):
        twin.torque_on('on please')
    twin.torque_on('ON')
    assert twin.arm.goal is not None


def test_deadman_holds_when_gui_goes_quiet(twin):
    twin.move(dict(kind='sweep'))
    twin.mode = 'hardware'  # pretend, still sim motors underneath
    time.sleep(twin.settings['deadman_s'] + 0.5)  # no state() polls
    assert not twin.busy()
    assert 'dead-man' in twin.state()['log'][-1]


def test_geometry_edit_sim_only(twin):
    twin.set_geometry(dict(a2=90))
    assert twin.arm.cfg['geometry_mm']['a2'] == 90
    with pytest.raises(ArmError):
        twin.set_geometry(dict(a2=-5))
    twin.mode = 'hardware'
    with pytest.raises(ArmError, match='simulation only'):
        twin.set_geometry(dict(a2=75))


@pytest.mark.parametrize('mode', ['joint', 'line', 'hop'])
def test_click_plan_then_run(twin, mode):
    twin.plan(dict(mode='hop', points=[[150, 0]], z=1.0))  # start on the table
    twin.run_pending()
    wait(twin)
    r = twin.plan(dict(mode=mode, points=[[150, -30], [165, 40]], z=1.0))
    assert r['duration'] > 0 and twin.pending and not twin.busy()  # nothing moves on plan
    twin.run_pending()
    wait(twin)
    s = twin.state()
    assert s['tip'] == pytest.approx([165, 40, 1], abs=0.3)
    assert s['pitch'] == pytest.approx(-90, abs=0.3)


def test_click_outside_reach_refused(twin):
    with pytest.raises(ArmError):
        twin.plan(dict(mode='hop', points=[[300, 0]]))
    assert twin.pending is None


def test_quintic_plan_peaks_at_speed(twin):
    import twin_traj
    steps = twin_traj.plan(twin.arm, twin.arm.goal, [[160, 0, 1]], 'joint', -90, 25)
    tl = twin_traj.timeline(twin.arm, steps, every=1)
    peak = max(abs(b[j] - a[j]) / (b[0] - a[0]) for a, b in zip(tl, tl[1:]) for j in range(1, 5))
    # sampled finite differences overshoot the analytic quintic peak by a few percent
    assert peak == pytest.approx(twin.arm.speed, rel=0.05)


def test_cad_meshes_listed(twin):
    info = twin.cad_info()
    assert len(info['files']) >= 20
    assert {f['link'] for f in info['files']} == {0, 1, 2, 3, 4}


def test_old_arm_lateral_wrist_squeegee():
    """Old arm profile. Joint 4 perpendicular, blade edge is the IK target, wrist held at 0."""
    st = ts.load_json(os.path.join(HERE, 'twin_config.json'))
    st.update(wrist_axis='lateral', square=dict(st['square'], center=[225, 0]), sweep=dict(st['sweep'], radius=225))
    st['cad'] = dict(st['cad'], wrist='lateral')
    t = ts.Twin(allow_hardware=False, settings=st)
    assert ts.kin.WRIST == 'lateral'
    t.arm.speed = 45
    threading.Thread(target=t.run, daemon=True).start()
    t.move(dict(kind='tip', x=225, y=20, z=1, pitch=-90))
    wait(t)
    s = t.state()
    assert s['tip'] == pytest.approx([225, 20, 1], abs=0.3)
    assert abs(s['measured'][3]) < 0.3
    for kind in ('sweep', 'square'):
        t.move(dict(kind=kind))
        low = 1e9
        while t.busy():
            s = t.state()
            low = min(low, s['tip'][2])
            time.sleep(0.05)
        assert low > -0.5
    ts.kin.set_wrist('parallel')
