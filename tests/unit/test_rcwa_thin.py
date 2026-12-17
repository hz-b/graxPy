"""Accuracy checks for direct RCWA boundary matrices."""

import numpy as np
import pytest

from grax.solvers import rcwa, res0, res1, res2


@pytest.mark.unit
@pytest.mark.parametrize("scale", [0.0, 0.01, 0.0101, 1.0, 1.01])
def test_direct_matrix_thresholds(scale):
    # A non-normal triangular matrix with a cutoff mode and complex absorption.
    operator = np.diag([0, -0.75, 0.5 + 0.5j])
    operator[1, 2] = 0.25
    operator *= scale
    result = rcwa._thin_layer_matrices(operator, 1.0)
    if scale > 1:
        assert result is None
        return
    eigenvalues, modes = np.linalg.eig(operator)
    q = np.sqrt(eigenvalues)
    for actual, function in zip(result, (rcwa._modal_q_coth, rcwa._modal_q_csch)):
        expected = rcwa._modal_function_matrix(modes, function(q, 1.0))
        np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=2e-15)


@pytest.mark.unit
@pytest.mark.parametrize("polarization", [1, -1])
@pytest.mark.parametrize("orders", [20, 50])
def test_direct_layers_match_full_eigensolve(monkeypatch, polarization, orders):
    parm = res0(polarization)
    textures = [1.0, 0.99 + 0.002j, [[10, 290], [1.0, 0.98 + 0.001j]]]
    aa = res1(4.0, 1500, textures, orders, 0.995, parm)
    profile = ([0, 0.05, 0.3, 0.7, 0.2, 4, 0], [0, 2, 1, 2, 1, 2, 1])
    direct = res2(aa, profile, parm)
    monkeypatch.setattr(rcwa, "_thin_layer_matrices", lambda *args: None)
    reference = res2(aa, profile, parm)
    for field in ("inc_top_reflected", "inc_top_transmitted"):
        for quantity in ("amplitude", "efficiency"):
            actual = getattr(getattr(direct, field), quantity)
            expected = getattr(getattr(reference, field), quantity)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)


@pytest.mark.unit
@pytest.mark.parametrize("energy,angle,pol", [(574, 11.62562, -1), (4000, 0.76936, 1)])
def test_fine_multilayer_matches_modal_solver(monkeypatch, energy, angle, pol):
    from tests.unit.test_neviere import _multilayer_grating

    grating = _multilayer_grating()
    grating.x_resolution_nm = 0.5
    grating.z_resolution_nm = 0.1
    textures, profile = grating.build_textures(energy)
    parm = res0(pol)
    aa = res1(1239.8 / energy, grating.period_nm, textures, 20, np.cos(np.deg2rad(angle)), parm)
    actual = res2(aa, profile, parm)
    monkeypatch.setattr(rcwa, "_thin_layer_matrices", lambda *args: None)
    reference = res2(aa, profile, parm)
    for side in ("inc_top_reflected", "inc_top_transmitted"):
        for field in ("amplitude", "efficiency"):
            np.testing.assert_allclose(
                getattr(getattr(actual, side), field),
                getattr(getattr(reference, side), field),
                rtol=1e-10, atol=1e-12,
            )
