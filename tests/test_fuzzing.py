import pytest
from veery.fuzzing import *
import numpy as np


def test_zerodist_sampling():
    X = ZeroDist()
    assert X.rvs() == float(0)
    assert X.rvs(2).shape == (2,)


def test_zerodist_logpdf():
    X = ZeroDist()
    assert np.all(X.logpdf(0.92) == 0)


def test_gaussian():
    X = gaussian(0.01, 0)
    assert X.mean() == 0
    assert X.std() == 0.01


def test_zero_gaussian():
    X = gaussian(0, 0)
    assert type(X) == ZeroDist
    Y = gaussian(0, 100)
    assert type(Y) == ZeroDist


@pytest.fixture
def angles():
    return DisturbedVariable(gaussian(0.01, 0), 8)


@pytest.fixture
def power():
    return DisturbedVariable(gaussian(0.05, 0), 1)


@pytest.fixture
def temp():
    return DisturbedVariable(ZeroDist(), 1)


@pytest.fixture
def obs_variables(angles, power):
    return {"angles": angles, "power": power}


@pytest.fixture
def Do(obs_variables):
    return ComponentDistribution(obs_variables)


@pytest.fixture
def Da(temp):
    return ComponentDistribution({"temp": temp})


@pytest.fixture
def Ds(temp):
    return ComponentDistribution({"temp": temp})


def test_DisturbedVariable(angles):
    assert angles.size == 8


def test_ComponentDistribution(Do):
    assert Do.sample()["angles"].shape == (8,)
    x = {"angles": np.zeros(8), "power": np.zeros(1)}
    assert type(Do.logpdf(x)) == np.float64


def test_DisturbanceDistribution(Do, Da, Ds):
    D = DisturbanceDistribution(Do, Da, Ds)
    x = D.sample()
    assert type(x) == Disturbance
    assert type(D.logpdf(x)) == tuple


def test_DisturbanceDistribution_seed(Do, Da, Ds):
    # same seed gives the same disturbances, and reseeding restarts the sequence
    D1 = DisturbanceDistribution(Do, Da, Ds, seed=0)
    D2 = DisturbanceDistribution(Do, Da, Ds, seed=0)
    first = [D1.sample().xo["angles"] for i in range(3)]
    assert all(np.array_equal(a, D2.sample().xo["angles"]) for a in first)
    D1.seed(0)
    assert np.array_equal(D1.sample().xo["angles"], first[0])


def test_DisturbanceDistribution_different_seeds(Do, Da, Ds):
    D1 = DisturbanceDistribution(Do, Da, Ds, seed=0)
    D2 = DisturbanceDistribution(Do, Da, Ds, seed=1)
    assert not np.array_equal(D1.sample().xo["angles"], D2.sample().xo["angles"])


@pytest.mark.parametrize("size", [None, 8])
def test_zerodist_uses_same_draws_as_gaussian(size):
    # a zero-sigma variable advances the generator exactly as a Gaussian one would
    rng_zero, rng_gauss = np.random.default_rng(0), np.random.default_rng(0)
    ZeroDist().rvs(size=size, random_state=rng_zero)
    gaussian(3.0).rvs(size=size, random_state=rng_gauss)
    assert rng_zero.bit_generator.state == rng_gauss.bit_generator.state


@pytest.mark.parametrize("sigma", [1e-9, 5.0])
def test_turning_on_a_disturbance_keeps_other_draws(Do, Da, sigma):
    # the same seed gives the same observation draws whether a state disturbance is off or on
    off = DisturbanceDistribution(Do, Da, ComponentDistribution({"temp": DisturbedVariable(gaussian(0), 1)}), seed=0)
    on = DisturbanceDistribution(Do, Da, ComponentDistribution({"temp": DisturbedVariable(gaussian(sigma), 1)}), seed=0)
    for _ in range(5):
        x_off, x_on = off.sample(), on.sample()
        assert np.array_equal(x_off.xo["angles"], x_on.xo["angles"])
        assert np.array_equal(x_off.xo["power"], x_on.xo["power"])
        assert np.all(x_off.xs["temp"] == 0)
        assert np.all(x_on.xs["temp"] != 0)


@pytest.fixture(scope="session")
def save_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("results")
    return path


def test_plot_samples(Do, Da, Ds, save_path):
    D = DisturbanceDistribution(Do, Da, Ds)
    D.plot_samples(Do, "angles", 100, save_path)
    assert (save_path / "angles_sample_dist.png").exists()
