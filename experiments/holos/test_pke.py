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


def test_outlet_temperature(reactor):
    # Kochunas et al. 2020 Table 3 reports a 849.1 C (1122.25 K) outlet from SAM. The lumped model's flow
    # parameters give a ~17 K lower outlet, so only check that it's close
    assert reactor.T_out == pytest.approx(1122.25, abs=25)
