"""Compare uniform RCWA slabs with the general Fourier calculation."""

from dataclasses import replace

import numpy as np
import pytest

from grax.solvers import res0, res1, res2


@pytest.mark.unit
@pytest.mark.parametrize("polarization", [1, -1])
def test_uniform_slab_matches_dense_modes(polarization):
    parm = res0(polarization)
    textures = [1.0, 0.98 + 0.001j, 0.99 + 0.002j]
    aa = res1(4.0, 200, textures, 5, 0.995, parm)
    profile = ([0, 2, 3, 4, 0], [0, 1, 2, 1, 0])
    actual = res2(aa, profile, parm)
    dense = list(aa.textures)
    dense.extend(replace(t, homogeneous_index=None) for t in aa.textures[1:])
    reference = res2(replace(aa, textures=dense), (profile[0], [0, 3, 4, 3, 0]), parm)
    for field in ("inc_top_reflected", "inc_top_transmitted"):
        np.testing.assert_allclose(
            getattr(actual, field).efficiency,
            getattr(reference, field).efficiency,
            rtol=1e-10,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            getattr(actual, field).amplitude,
            getattr(reference, field).amplitude,
            rtol=1e-10,
            atol=1e-12,
        )
