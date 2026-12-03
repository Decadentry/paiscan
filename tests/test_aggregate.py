import numpy as np
import pytest

from paiscan.aggregate import aggregate, ensemble, expected_pai, p_disease


def test_p_disease_sums_pai_3_to_5():
    p = np.array([[0.1, 0.2, 0.3, 0.25, 0.15]])
    assert p_disease(p)[0] == pytest.approx(0.7)
    assert p_disease(p, 4)[0] == pytest.approx(0.4)


def test_p_disease_validates():
    with pytest.raises(ValueError):
        p_disease(np.ones((2, 4)) / 4)
    with pytest.raises(ValueError):
        p_disease(np.ones((1, 5)) / 5, 1)


def test_expected_pai_bounds():
    assert expected_pai(np.eye(5)).tolist() == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("how,val", [("max", 0.9), ("mean", 0.5), ("top2", 0.75)])
def test_aggregators(how, val):
    assert aggregate(np.array([0.1, 0.5, 0.6, 0.9, 0.4]), how) == pytest.approx(val)


def test_noisy_or():
    assert aggregate(np.array([0.5, 0.5]), "noisy_or") == pytest.approx(0.75)
    assert aggregate(np.array([1.0, 0.2]), "noisy_or") == pytest.approx(1.0, abs=1e-9)


def test_aggregate_errors():
    with pytest.raises(KeyError):
        aggregate(np.array([0.1]), "median")
    with pytest.raises(ValueError):
        aggregate(np.array([]), "max")


def test_ensemble_is_mean():
    a, b = np.array([[1.0, 0, 0, 0, 0]]), np.array([[0, 0, 1.0, 0, 0]])
    assert ensemble([a, b]).tolist() == [[0.5, 0, 0.5, 0, 0]]
