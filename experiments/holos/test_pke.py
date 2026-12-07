"""Tests for the Holos-Quad point kinetics model in pke.py. Run with pytest experiments/holos/test_pke.py"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from pke import HolosPK


@pytest.fixture
def reactor():
    return HolosPK()


def steady_drums(reactor, time=1):
    # all eight drums held at the full power steady state angle
    angles = np.full(8, reactor.u0)
    return reactor.drum_forcing(angles, angles, time=time)


def test_steady_state_derivatives_zero(reactor):
    state = reactor.get_initial_conditions()
    derivatives = np.array(reactor.reactor_dae(0, state, *steady_drums(reactor)))
    # scale by the state so the tiny (normalized) and large (temperatures, concentrations) entries are compared alike
    assert np.allclose(derivatives / np.abs(state), 0, atol=1e-9)


def test_energy_balance(reactor):
    r = reactor
    # at steady state, all of the power flows fuel -> moderator -> coolant -> out
    assert r.K_fm * (r.Tf0 - r.Tm0) == pytest.approx(r.heat_f * r.P_r)
    assert r.K_mc * (r.Tm0 - r.Tc0) == pytest.approx(r.P_r)
    assert 2 * r.M_dot * r.cp_c * (r.Tc0 - r.T_in) == pytest.approx(r.P_r)


def test_steady_state_holds(reactor):
    state = reactor.get_initial_conditions()
    # tight tolerances, since the default (rtol=1e-3) solver error on the stiff kinetics alone is ~1e-3 over 100 s
    sol = solve_ivp(
        reactor.reactor_dae,
        [0, 100],
        state,
        args=steady_drums(reactor, time=100),
        rtol=1e-10,
        atol=1e-12,
    )
    assert np.allclose(sol.y[:, -1], state, rtol=1e-8)


def test_inlet_offset(reactor):
    # a hotter inlet heats the coolant first; fuel and moderator only respond once the coolant has warmed
    state = reactor.get_initial_conditions()
    reactor.dT_in = 10.0
    d = reactor.reactor_dae(0, state, *steady_drums(reactor))
    expected_d_Tc = 2 * reactor.M_dot * reactor.cp_c * 10.0 / (reactor.M_c * reactor.cp_c)
    assert d[9] == pytest.approx(expected_d_Tc)
    assert d[7] == pytest.approx(0, abs=1e-9)
    assert d[8] == pytest.approx(0, abs=1e-9)


def test_env_inlet_snapshot():
    import env
    import profiles
    from veery.fuzzing import Disturbance

    def disturbance(xs_extra):
        xs = {"nr": 0.0, "precursors": np.zeros(6), "Tf": 0.0, "Tm": 0.0, "Tc": 0.0, "xe": 0.0, "i": 0.0}
        return Disturbance(
            xo={"p": 0.0, "drum_angles": np.zeros(8)},
            xa={"dtheta": np.zeros(8)},
            xs={**xs, **xs_extra},
        )

    _, kw = profiles.get_profile(name="test", max_failed_drums=0)
    e = env.HolosMulti(**kw)
    e.reset(seed=0)
    assert e.pke.dT_in == 0.0
    e.step(np.zeros(8), disturbance({"T_in": 5.0}))
    assert e.pke.dT_in == 5.0
    snap = e.get_snapshot()
    # a disturbance without a T_in entry steps fine and sets the offset back to 0
    e.step(np.zeros(8), disturbance({}))
    assert e.pke.dT_in == 0.0
    e.set_snapshot(snap)
    assert e.pke.dT_in == 5.0


def test_env_obs_drift_snapshot():
    import env
    import profiles
    from veery.fuzzing import Disturbance

    def disturbance(p):
        xs = {"nr": 0.0, "precursors": np.zeros(6), "Tf": 0.0, "Tm": 0.0, "Tc": 0.0, "xe": 0.0, "i": 0.0}
        return Disturbance(xo={"p": p, "drum_angles": np.zeros(8)}, xa={"dtheta": np.zeros(8)}, xs=xs)

    _, kw = profiles.get_profile(name="test", max_failed_drums=0)
    e = env.HolosMulti(**kw, obs_drift=True)
    e.reset(seed=0)
    # the observed power is off by the running sum of the p disturbances
    obs, *_ = e.step(np.zeros(8), disturbance(0.01))
    obs, *_ = e.step(np.zeros(8), disturbance(0.02))
    assert e._p_bias == pytest.approx(0.03)
    assert obs["p"].item() == pytest.approx(e._p + 0.03, abs=1e-6)
    snap = e.get_snapshot()
    e.step(np.zeros(8), disturbance(0.05))
    e.set_snapshot(snap)
    assert e._p_bias == pytest.approx(0.03)
    # a new episode starts without drift
    e.reset(seed=0)
    assert e._p_bias == 0.0


def test_outlet_temperature(reactor):
    # Kochunas et al. 2020 Table 3 reports a 849.1 C (1122.25 K) outlet from SAM. The lumped model's flow
    # parameters give a ~17 K lower outlet, so only check that it's close
    assert reactor.T_out == pytest.approx(1122.25, abs=25)
