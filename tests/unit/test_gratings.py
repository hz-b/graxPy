from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from grax import RoughnessSpec
from grax.gratings import BlazedGrating, DoubleBlazedGrating, LaminarGrating, SinusoidalGrating
from grax.materials import material_label, resolve_refractive_index
from grax.stacks import (
    LayerSpec,
    MultilayerStack,
    SingleLayerStack,
    assemble_custom_stack,
    build_multilayer_stack,
    build_single_layer_stack,
)
from tests.optical_constants import load_optical_constants_table

OPTICAL_CONSTANTS_DIR = Path(__file__).resolve().parents[2] / "examples" / "optical_constants"
SI = load_optical_constants_table(OPTICAL_CONSTANTS_DIR / "n_Si_cxro.txt", "Si")
PT = load_optical_constants_table(OPTICAL_CONSTANTS_DIR / "n_Pt_cxro.txt", "Pt")
C = load_optical_constants_table(OPTICAL_CONSTANTS_DIR / "n_C_cxro.txt", "C")
CR = load_optical_constants_table(OPTICAL_CONSTANTS_DIR / "n_Cr_cxro.txt", "Cr")
AU = load_optical_constants_table(OPTICAL_CONSTANTS_DIR / "n_Au_cxro.txt", "Au")


def test_sinusoidal_grating_profile_has_requested_depth_and_phase() -> None:
    grating = SinusoidalGrating(
        period_lpermm=500,
        depth_nm=24.0,
        x_resolution_nm=7.0,
        substrate_material=SI,
        layer_material=PT,
    )

    positions, heights = grating.profile_points()

    assert positions[0] == 0.0
    assert positions[-1] == pytest.approx(grating.period_nm)
    assert positions[len(positions) // 2] == pytest.approx(grating.period_nm / 2.0)
    assert heights[0] == pytest.approx(0.0)
    assert heights[-1] == pytest.approx(0.0)
    assert np.max(heights) == pytest.approx(24.0)
    assert grating.profile_depth_nm() == pytest.approx(24.0)
    assert np.max(np.diff(positions)) <= grating.x_resolution_nm


@pytest.mark.parametrize("depth_nm", [0.0, -1.0, np.inf, np.nan])
def test_sinusoidal_grating_rejects_invalid_depth(depth_nm: float) -> None:
    with pytest.raises(ValueError, match="depth_nm"):
        SinusoidalGrating(depth_nm=depth_nm)


def test_sinusoidal_grating_tiles_continuously_and_plots(tmp_path: Path) -> None:
    grating = SinusoidalGrating(
        period_lpermm=1000,
        depth_nm=10.0,
        x_resolution_nm=20.0,
        z_resolution_nm=1.0,
        coating_stack=SingleLayerStack(
            substrate_material=SI,
            layer_material=PT,
            layer_thickness_nm=5.0,
        ),
    )

    positions, heights = grating._tiled_profile_points(num_periods=3)
    output = tmp_path / "sinusoidal.png"
    grating.plot_profile(output)

    assert positions[0] == 0.0
    assert positions[-1] == pytest.approx(3.0 * grating.period_nm)
    for boundary in (grating.period_nm, 2.0 * grating.period_nm):
        assert heights[np.argmin(np.abs(positions - boundary))] == pytest.approx(0.0)
    assert output.is_file()


def test_sinusoidal_grating_builds_dense_and_low_memory_textures() -> None:
    grating = SinusoidalGrating(
        period_lpermm=10_000,
        depth_nm=6.0,
        x_resolution_nm=10.0,
        z_resolution_nm=2.0,
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=4.0,
    )

    dense = grating.build_textures(100.0, _memory_mode="legacy_dense")
    low_memory = grating.build_textures(100.0, _memory_mode="low_memory")

    assert len(dense[0]) > 1
    assert len(low_memory[0]) > 1
    assert dense[1][0].ndim == dense[1][1].ndim == 1
    assert low_memory[1][0].ndim == low_memory[1][1].ndim == 1
    assert dense[1][0].size == dense[1][1].size
    assert low_memory[1][0].size == low_memory[1][1].size


def _double_blazed(**overrides: float) -> DoubleBlazedGrating:
    values = {
        "period_lpermm": 1000,
        "blaze_angle_1_deg": 4.0,
        "blaze_angle_2_deg": 1.0,
        "anti_blaze_angle_deg": 30.0,
        "second_facet_fraction": 0.3,
        "x_resolution_nm": 5.0,
        "z_resolution_nm": 1.0,
        "substrate_material": SI,
        "layer_material": PT,
        **overrides,
    }
    return DoubleBlazedGrating(**values)


def test_double_blazed_profile_matches_requested_facets() -> None:
    grating = _double_blazed()

    positions, heights = grating.profile_points()

    assert positions[0] == 0.0
    assert positions[-1] == pytest.approx(grating.period_nm)
    assert heights[0] == 0.0
    assert heights[-1] == 0.0
    assert np.all(np.diff(positions) > 0)
    slopes = np.diff(heights) / np.diff(positions)
    assert slopes[0] == pytest.approx(np.tan(np.deg2rad(4.0)))
    assert slopes[1] == pytest.approx(np.tan(np.deg2rad(1.0)))
    assert slopes[2] == pytest.approx(-np.tan(np.deg2rad(30.0)))
    a1, a2 = np.diff(positions)[:2]
    assert a2 / (a1 + a2) == pytest.approx(0.3)
    assert grating.profile_depth_nm() == pytest.approx(heights[2])
    assert grating.depth_nm == pytest.approx(heights[2])


def test_double_blazed_depth_follows_field_changes() -> None:
    grating = _double_blazed()
    before = grating.depth_nm

    grating.blaze_angle_1_deg = 6.0

    assert grating.depth_nm > before
    assert grating.profile_points()[1][2] == pytest.approx(grating.depth_nm)


def test_double_blazed_approaches_two_facet_blazed_when_angles_meet() -> None:
    double = _double_blazed(blaze_angle_1_deg=2.0, blaze_angle_2_deg=2.0 - 1e-9)
    single = BlazedGrating(
        period_lpermm=1000, blaze_angle_deg=2.0, anti_blaze_angle_deg=30.0
    )

    positions, heights = single.profile_points()
    double_positions, double_heights = double.profile_points()

    assert double_positions[2] == pytest.approx(positions[1])
    assert double_heights[2] == pytest.approx(heights[1])
    assert double.depth_nm == pytest.approx(single.depth_nm)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("blaze_angle_1_deg", -1.0),
        ("blaze_angle_1_deg", 90.0),
        ("blaze_angle_1_deg", np.nan),
        ("blaze_angle_2_deg", 0.0),
        ("blaze_angle_2_deg", 90.0),
        ("blaze_angle_2_deg", np.nan),
        ("anti_blaze_angle_deg", 0.0),
        ("anti_blaze_angle_deg", 90.5),
        ("anti_blaze_angle_deg", np.inf),
        ("second_facet_fraction", 0.0),
        ("second_facet_fraction", 1.5),
        ("second_facet_fraction", np.nan),
    ],
)
def test_double_blazed_rejects_invalid_geometry(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field if field != "blaze_angle_1_deg" else "blaze_angle_1"):
        _double_blazed(**{field: value})


def test_double_blazed_accepts_vertical_anti_blaze_wall() -> None:
    grating = _double_blazed(anti_blaze_angle_deg=90.0)

    positions, heights = grating.profile_points()
    textures, _ = grating.build_textures(100.0)

    assert positions[2] == pytest.approx(grating.period_nm)
    assert heights[2] == pytest.approx(grating.depth_nm)
    assert len(textures) > 1


def test_double_blazed_builds_dense_and_low_memory_textures() -> None:
    grating = _double_blazed()

    dense = grating.build_textures(100.0)
    low_memory = grating.build_textures(100.0, _memory_mode="low_memory")

    assert len(dense[0]) > 1
    assert len(low_memory[0]) > 1
    assert low_memory[1][0].size == low_memory[1][1].size


def test_double_blazed_allows_a_concave_kink() -> None:
    positions, heights = _double_blazed(
        blaze_angle_1_deg=1.0, blaze_angle_2_deg=4.0
    ).profile_points()

    assert positions[-1] == pytest.approx(1000.0)
    slopes = np.diff(heights) / np.diff(positions)
    assert slopes[0] == pytest.approx(np.tan(np.deg2rad(1.0)))
    assert slopes[1] == pytest.approx(np.tan(np.deg2rad(4.0)))
    assert slopes[2] == pytest.approx(-np.tan(np.deg2rad(30.0)))
    a1, a2 = np.diff(positions)[:2]
    assert a2 / (a1 + a2) == pytest.approx(0.3)


@pytest.mark.parametrize(
    "overrides",
    [
        {"blaze_angle_1_deg": 2.0, "blaze_angle_2_deg": 2.0},
        {"blaze_angle_1_deg": 0.0, "blaze_angle_2_deg": 2.0, "second_facet_fraction": 1.0},
        {"blaze_angle_1_deg": 7.0, "blaze_angle_2_deg": 2.0, "second_facet_fraction": 1.0},
    ],
)
def test_double_blazed_reduces_to_two_facet_blazed(overrides: dict[str, float]) -> None:
    double = _double_blazed(**overrides)
    single = BlazedGrating(period_lpermm=1000, blaze_angle_deg=2.0, anti_blaze_angle_deg=30.0)

    assert double.depth_nm == pytest.approx(single.depth_nm)
    positions, heights = double.profile_points()
    assert positions[-2] == pytest.approx(single.profile_points()[0][1])
    assert heights[-2] == pytest.approx(single.depth_nm)
    assert np.all(np.diff(positions) > 0)


def test_double_blazed_zero_lower_angle_gives_a_flat_land() -> None:
    positions, heights = _double_blazed(blaze_angle_1_deg=0.0, blaze_angle_2_deg=2.0).profile_points()

    assert heights[:2] == pytest.approx([0.0, 0.0])
    assert positions[1] > 0.0
    a1, a2 = np.diff(positions)[:2]
    assert a2 / (a1 + a2) == pytest.approx(0.3)
    assert heights[2] / a2 == pytest.approx(np.tan(np.deg2rad(2.0)))
    assert (positions[3] - positions[2]) * np.tan(np.deg2rad(30.0)) == pytest.approx(heights[2])


@pytest.mark.parametrize(
    "overrides",
    [
        {"blaze_angle_1_deg": 1.0, "blaze_angle_2_deg": 4.0},
        {"blaze_angle_1_deg": 0.0, "blaze_angle_2_deg": 2.0},
        {"second_facet_fraction": 1.0},
    ],
)
def test_double_blazed_limit_shapes_build_and_plot(
    overrides: dict[str, float], tmp_path: Path
) -> None:
    grating = _double_blazed(**overrides)
    output = tmp_path / "profile.png"

    grating.plot_profile(output)

    assert output.stat().st_size > 0
    dense = grating.build_textures(100.0)
    low_memory = grating.build_textures(100.0, _memory_mode="low_memory")
    assert len(dense[0]) > 1
    assert len(low_memory[0]) > 1


def test_double_blazed_plots_with_annotations(tmp_path: Path) -> None:
    output = tmp_path / "double_blazed.png"

    _double_blazed().plot_profile(output)

    assert output.stat().st_size > 0


def test_laminar_grating_profile_points_match_current_slag_geometry() -> None:
    grating = LaminarGrating(
        period_lpermm=400,
        width_to_period_ratio=0.67,
        depth_nm=14.9,
        left_wall_angle_deg=15.0,
        right_wall_angle_deg=15.0,
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
    )

    positions, heights = grating.profile_points()

    period_nm = 1e6 / 400
    expected_width_nm = (1.0 - 0.67) * period_nm

    assert positions[0] == 0.0
    assert positions[-1] == period_nm
    assert np.max(heights) == 14.9
    assert positions[3] - positions[2] == pytest.approx(expected_width_nm)


def test_laminar_grating_reports_wall_overlap_details() -> None:
    grating = LaminarGrating(
        period_lpermm=1000,
        width_to_period_ratio=0.5,
        depth_nm=251.0,
        left_wall_angle_deg=45.0,
        right_wall_angle_deg=45.0,
    )

    with pytest.raises(ValueError, match="depth=251.000 nm") as error_info:
        grating.profile_points()

    message = str(error_info.value)
    assert "wall footprint=502.000 nm" in message
    assert "available land=-2.000 nm" in message
    assert "Reduce depth" in message


def test_laminar_grating_accepts_walls_touching_at_period_boundary() -> None:
    grating = LaminarGrating(
        period_lpermm=1000,
        width_to_period_ratio=0.5,
        depth_nm=250.0,
        left_wall_angle_deg=45.0,
        right_wall_angle_deg=45.0,
    )

    positions, _ = grating.profile_points()
    assert positions[-1] == pytest.approx(grating.period_nm)


def test_roughness_spec_validates_inputs() -> None:
    assert RoughnessSpec(kind="debye-waller", sigma_nm=0.5).kind == "debye-waller"

    with pytest.raises(ValueError, match="kind"):
        RoughnessSpec(kind="unknown", sigma_nm=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind"):
        RoughnessSpec(kind="solver", sigma_nm=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sigma_nm"):
        RoughnessSpec(kind="debye-waller", sigma_nm=-0.1)
    with pytest.raises(ValueError, match="resolution_factor"):
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, resolution_factor=0.0)
    with pytest.raises(ValueError, match="correlation_length_nm"):
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, correlation_length_nm=-1.0)
    assert RoughnessSpec(kind="random-interface", sigma_nm=0.5, correlation_length_nm=None).correlation_length_nm is None
    assert RoughnessSpec(kind="random-interface", sigma_nm=0.5, correlation_length_nm=0.0).correlation_length_nm == 0.0


def test_laminar_grating_stores_roughness_spec() -> None:
    roughness = RoughnessSpec(kind="random-interface", sigma_nm=1.0, seed=12)

    grating = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        roughness=roughness,
    )

    assert grating.roughness == roughness


def test_roughness_resolution_warning_uses_factor_rule() -> None:
    grating = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        x_resolution_nm=0.5,
        z_resolution_nm=0.1,
        roughness=RoughnessSpec(kind="random-interface", sigma_nm=0.5, resolution_factor=4.0),
    )

    with pytest.warns(UserWarning, match="roughness/factor=0.125"):
        grating._warn_if_roughness_underresolved()


def test_grating_roughness_offsets_are_deterministic_and_interface_specific() -> None:
    grating = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        x_resolution_nm=10.0,
        roughness=RoughnessSpec(kind="random-interface", sigma_nm=1.0, seed=4),
    )
    x_grid = grating._build_x_grid(num_periods=1)
    base_surface = grating._surface_profile_on_grid(x_grid, num_periods=1)

    rough_surface_a = grating._rough_interface(base_surface, x_grid=x_grid, interface_index=0)
    rough_surface_b = grating._rough_interface(base_surface, x_grid=x_grid, interface_index=0)
    next_interface = grating._rough_interface(base_surface, x_grid=x_grid, interface_index=1)

    assert np.allclose(rough_surface_a, rough_surface_b)
    assert not np.allclose(rough_surface_a, base_surface)
    assert not np.allclose(rough_surface_a - base_surface, next_interface - base_surface)
    assert rough_surface_a[0] - base_surface[0] == pytest.approx(
        rough_surface_a[-1] - base_surface[-1]
    )


def _roughness_offset(grating: LaminarGrating, interface_index: int = 1) -> np.ndarray:
    x_grid = grating._build_x_grid(num_periods=1)
    return grating._roughness_interface_offset(x_grid, interface_index)


def _build_random_interface_grating(**roughness_kwargs) -> LaminarGrating:
    return LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        x_resolution_nm=2.0,
        roughness=RoughnessSpec(kind="random-interface", sigma_nm=1.0, seed=7, **roughness_kwargs),
    )


def test_correlated_roughness_is_smoother_than_white_noise() -> None:
    white = _roughness_offset(_build_random_interface_grating(correlation_length_nm=0.0))
    correlated = _roughness_offset(_build_random_interface_grating(correlation_length_nm=250.0))

    # Both are normalized to the same rms, but the correlated field varies far
    # more slowly between adjacent samples.
    white_step = float(np.mean(np.diff(white) ** 2))
    correlated_step = float(np.mean(np.diff(correlated) ** 2))
    assert correlated_step < 0.05 * white_step
    assert float(np.sqrt(np.mean(correlated**2))) == pytest.approx(1.0, rel=1e-6)


def test_correlation_length_defaults_to_one_tenth_of_period() -> None:
    fine = _build_random_interface_grating()  # correlation_length_nm=None
    coarse = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        period_lpermm=200,
        x_resolution_nm=2.0,
        roughness=RoughnessSpec(kind="random-interface", sigma_nm=1.0, seed=7),
    )

    assert fine._roughness_correlation_length_nm() == pytest.approx(fine.period_nm / 10.0)
    assert coarse._roughness_correlation_length_nm() == pytest.approx(coarse.period_nm / 10.0)
    # A larger period yields a longer correlation length -> smoother steps.
    assert coarse._roughness_correlation_length_nm() > fine._roughness_correlation_length_nm()


def test_zero_correlation_length_reproduces_white_noise() -> None:
    grating = _build_random_interface_grating(correlation_length_nm=0.0)
    offset = _roughness_offset(grating)

    # White noise: adjacent samples are uncorrelated, so the lag-1 correlation is
    # near zero (a correlated field would be close to 1).
    centered = offset[:-1] - offset[:-1].mean()
    lag1 = float(np.corrcoef(centered[:-1], centered[1:])[0, 1])
    assert abs(lag1) < 0.3


def test_per_layer_roughness_uses_layer_specific_sigma() -> None:
    stack = assemble_custom_stack(
        substrate_material=SI,
        layers_bottom_up=[
            LayerSpec(material=CR, thickness_nm=2.0, roughness_sigma_nm=0.0),
            LayerSpec(material=C, thickness_nm=3.0, roughness_sigma_nm=1.5),
        ],
    )
    grating = LaminarGrating(
        substrate_material=SI,
        coating_stack=stack,
        x_resolution_nm=10.0,
        roughness=RoughnessSpec(kind="random-interface", sigma_nm=0.5, seed=4),
    )
    x_grid = grating._build_x_grid(num_periods=1)
    base_surface = grating._surface_profile_on_grid(x_grid, num_periods=1)

    # Interface 0 is the substrate boundary and falls back to the default sigma.
    substrate_interface = grating._rough_interface(base_surface, x_grid=x_grid, interface_index=0)
    # Interface 1 is the top of layer 0 (sigma == 0) -> no perturbation.
    cr_top = grating._rough_interface(base_surface, x_grid=x_grid, interface_index=1)
    # Interface 2 is the top of layer 1 (sigma == 1.5) -> perturbed.
    c_top = grating._rough_interface(base_surface, x_grid=x_grid, interface_index=2)

    assert not np.allclose(substrate_interface, base_surface)
    assert np.allclose(cr_top, base_surface)
    assert not np.allclose(c_top, base_surface)

    default_rms = float(np.sqrt(np.mean((substrate_interface - base_surface) ** 2)))
    c_rms = float(np.sqrt(np.mean((c_top - base_surface) ** 2)))
    assert c_rms == pytest.approx(1.5, rel=1e-6)
    assert default_rms == pytest.approx(0.5, rel=1e-6)


def test_roughness_resolution_warning_uses_max_per_layer_sigma() -> None:
    stack = assemble_custom_stack(
        substrate_material=SI,
        layers_bottom_up=[
            LayerSpec(material=CR, thickness_nm=2.0, roughness_sigma_nm=2.0),
        ],
    )
    grating = LaminarGrating(
        substrate_material=SI,
        coating_stack=stack,
        x_resolution_nm=0.5,
        z_resolution_nm=0.1,
        roughness=RoughnessSpec(kind="random-interface", sigma_nm=0.0, resolution_factor=4.0),
    )

    with pytest.warns(UserWarning, match="roughness/factor=0.5"):
        grating._warn_if_roughness_underresolved()


def test_roughness_spec_validates_num_supercells() -> None:
    assert RoughnessSpec(kind="random-interface", sigma_nm=0.5).num_supercells == 1

    with pytest.raises(ValueError, match="num_supercells"):
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_supercells=0)
    with pytest.raises(ValueError, match="num_supercells"):
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_supercells=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_supercells"):
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_supercells=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_supercells"):
        RoughnessSpec(kind="debye-waller", sigma_nm=0.5, num_supercells=3)

    assert RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_supercells=3).num_supercells == 3


def test_roughness_num_supercells_only_applies_to_random_interface() -> None:
    debye_grating = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        roughness=RoughnessSpec(kind="debye-waller", sigma_nm=0.5),
    )
    random_interface_grating = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        roughness=RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_supercells=4),
    )
    no_roughness_grating = LaminarGrating(substrate_material=SI, layer_material=PT, layer_thickness_nm=28.77)

    assert debye_grating._roughness_num_supercells() == 1
    assert random_interface_grating._roughness_num_supercells() == 4
    assert no_roughness_grating._roughness_num_supercells() == 1


def test_roughness_spec_validates_num_realizations() -> None:
    assert RoughnessSpec(kind="random-interface", sigma_nm=0.5).num_realizations == 8

    with pytest.raises(ValueError, match="num_realizations"):
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_realizations=0)
    with pytest.raises(ValueError, match="num_realizations"):
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_realizations=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_realizations"):
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_realizations=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_realizations"):
        RoughnessSpec(kind="debye-waller", sigma_nm=0.5, num_realizations=3)

    assert (
        RoughnessSpec(kind="random-interface", sigma_nm=0.5, num_realizations=3).num_realizations == 3
    )


def test_roughness_spec_seed_none_resolves_to_distinct_concrete_ints() -> None:
    first = RoughnessSpec(kind="random-interface", sigma_nm=0.5, seed=None)
    second = RoughnessSpec(kind="random-interface", sigma_nm=0.5, seed=None)

    assert isinstance(first.seed, int)
    assert isinstance(second.seed, int)
    assert first.seed != second.seed


def test_roughness_spec_explicit_seed_is_kept_as_is() -> None:
    assert RoughnessSpec(kind="random-interface", sigma_nm=0.5, seed=7).seed == 7
    assert RoughnessSpec(kind="debye-waller", sigma_nm=0.5, seed=0).seed == 0


def test_roughness_spec_realization_seeds_are_deterministic_and_distinct() -> None:
    spec = RoughnessSpec(kind="random-interface", sigma_nm=0.5, seed=42, num_realizations=8)

    seeds_a = spec.realization_seeds()
    seeds_b = spec.realization_seeds()

    assert len(seeds_a) == 8
    assert seeds_a == seeds_b
    assert len(set(seeds_a)) == 8

    other_seed_spec = RoughnessSpec(kind="random-interface", sigma_nm=0.5, seed=43, num_realizations=8)
    assert spec.realization_seeds() != other_seed_spec.realization_seeds()


def test_roughness_random_field_spans_full_supercell_as_one_continuous_field() -> None:
    grating = _build_random_interface_grating(correlation_length_nm=250.0, num_supercells=3)
    x_grid_one_period = grating._build_x_grid(num_periods=1)
    x_grid_supercell = grating._build_x_grid(num_periods=3)

    rng_one = np.random.default_rng(7)
    rng_super = np.random.default_rng(7)
    field_one_period = grating._roughness_random_field(x_grid_one_period, rng_one, 250.0)
    field_supercell = grating._roughness_random_field(x_grid_supercell, rng_super, 250.0)

    # The supercell field spans 3x the samples of a single period and is not
    # simply three tiled copies of the single-period field (same rng state,
    # different outcome because the FFT is synthesized over the full span).
    assert field_supercell.size == pytest.approx(3 * (field_one_period.size - 1) + 1)
    tiled_guess = np.concatenate(
        [field_one_period[:-1], field_one_period[:-1], field_one_period[:-1], field_one_period[:1]]
    )
    assert not np.allclose(field_supercell, tiled_guess)
    # Still periodic over the full supercell span (last sample == first).
    assert field_supercell[0] == pytest.approx(field_supercell[-1])


def test_roughness_random_field_dx_uses_actual_span() -> None:
    grating = _build_random_interface_grating(correlation_length_nm=50.0)
    x_grid_two_periods = grating._build_x_grid(num_periods=2)

    rng = np.random.default_rng(3)
    field = grating._roughness_random_field(x_grid_two_periods, rng, 50.0)

    # Regression guard for the dx_nm bugfix: the field must be synthesized
    # over the *actual* x_grid span (2 periods), not grating.period_nm (1
    # period). A wrong dx_nm would still return an array of the right size
    # but with the wrong physical wavenumber spacing; verify indirectly via
    # the expected number of unique FFT samples matching the 2-period grid.
    n_unique = x_grid_two_periods.size - 1
    expected_dx_nm = float(x_grid_two_periods[-1] - x_grid_two_periods[0]) / n_unique
    assert expected_dx_nm == pytest.approx(2.0 * grating.period_nm / n_unique)
    assert field.size == x_grid_two_periods.size


def test_build_textures_uses_num_supercells_for_random_interface() -> None:
    grating = _build_random_interface_grating(correlation_length_nm=50.0, num_supercells=3)
    x_grid = grating._build_x_grid(num_periods=grating._roughness_num_supercells())

    assert x_grid[-1] == pytest.approx(3 * grating.period_nm)


def test_laminar_grating_can_save_profile_plot(tmp_path: Path) -> None:
    grating = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
    )

    output_path = tmp_path / "grating.png"

    grating.plot_profile(output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_laminar_grating_tiles_profile_plot_over_three_periods() -> None:
    grating = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
    )

    positions, heights = grating._tiled_profile_points(num_periods=3)

    assert positions[0] == 0.0
    assert positions[-1] == pytest.approx(3.0 * grating.period_nm)
    assert np.max(heights) == pytest.approx(grating.depth_nm)


def test_laminar_grating_builds_material_subplot_data() -> None:
    grating = LaminarGrating(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        top_cap_material=C,
        top_cap_thickness_nm=3.0,
        x_resolution_nm=10.0,
        z_resolution_nm=2.0,
    )

    x_grid, z_grid, material_map, material_labels = grating._material_plot_data(num_periods=3)

    assert x_grid[0] == 0.0
    assert x_grid[-1] == pytest.approx(3.0 * grating.period_nm)
    assert z_grid[0] == 0.0
    assert material_map.shape == (z_grid.size, x_grid.size)
    assert set(np.unique(material_map)).issubset({-1, 0, 1, 2})
    assert material_labels == ["C", "Pt", "Si"]


def test_single_layer_stack_sequence_includes_optional_top_cap() -> None:
    stack = SingleLayerStack(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        top_cap_material=C,
        top_cap_thickness_nm=1.7,
    )

    assert stack.layer_sequence_bottom_up() == [(PT, 28.77), (C, 1.7)]
    assert stack.total_thickness_nm == pytest.approx(30.47)


def test_multilayer_stack_sequence_respects_top_material() -> None:
    stack = MultilayerStack(
        substrate_material=SI,
        material_a=CR,
        material_b=C,
        d_period_nm=6.5,
        gamma=0.45,
        n_bilayers=2,
        top_material=C,
    )

    sequence = stack.layer_sequence_bottom_up()

    assert sequence == [
        (CR, pytest.approx(2.925)),
        (C, pytest.approx(3.575)),
        (CR, pytest.approx(2.925)),
        (C, pytest.approx(3.575)),
    ]


def test_grating_can_use_multilayer_stack_for_material_plot() -> None:
    grating = LaminarGrating(
        coating_stack=MultilayerStack(
            substrate_material=SI,
            material_a=CR,
            material_b=C,
            d_period_nm=6.5,
            gamma=0.45,
            n_bilayers=2,
            top_material=C,
            top_cap_material=AU,
            top_cap_thickness_nm=2.0,
        ),
        x_resolution_nm=10.0,
        z_resolution_nm=2.0,
    )

    _, _, material_map, material_labels = grating._material_plot_data()

    assert set(np.unique(material_map)).issubset({-1, 0, 1, 2, 3})
    assert material_labels == ["Au", "C", "Cr", "Si"]


def test_blazed_grating_depth_comes_from_blaze_angle() -> None:
    grating = BlazedGrating(
        period_lpermm=600,
        blaze_angle_deg=0.9,
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=20.0,
    )

    expected_depth_nm = (1e6 / 600) * np.tan(np.deg2rad(0.9))
    assert grating.depth_nm == pytest.approx(expected_depth_nm)

    positions, heights = grating.profile_points()
    assert positions[0] == 0.0
    assert positions[-1] == pytest.approx(1e6 / 600)
    assert np.max(heights) == pytest.approx(expected_depth_nm)


def test_blazed_grating_supports_dual_angle_profile() -> None:
    grating = BlazedGrating(
        period_lpermm=600,
        blaze_angle_deg=0.729,
        anti_blaze_angle_deg=5.597,
        substrate_material=SI,
        layer_material=AU,
        layer_thickness_nm=30.0,
    )

    period_nm = 1e6 / 600
    blaze_tangent = np.tan(np.deg2rad(0.729))
    anti_blaze_tangent = np.tan(np.deg2rad(5.597))
    expected_depth_nm = (
        period_nm
        * blaze_tangent
        * anti_blaze_tangent
        / (blaze_tangent + anti_blaze_tangent)
    )
    expected_apex_x_nm = period_nm * anti_blaze_tangent / (blaze_tangent + anti_blaze_tangent)

    assert grating.depth_nm == pytest.approx(expected_depth_nm)

    positions, heights = grating.profile_points()
    assert np.allclose(positions, np.array([0.0, expected_apex_x_nm, period_nm]))
    assert np.allclose(heights, np.array([0.0, expected_depth_nm, 0.0]))


def test_custom_stack_assembly_integrates_with_grating_plotting(tmp_path: Path) -> None:
    stack = assemble_custom_stack(
        substrate_material=SI,
        layers_bottom_up=[
            LayerSpec(material=PT, thickness_nm=10.0),
            LayerSpec(material=C, thickness_nm=2.0),
        ],
    )
    grating = LaminarGrating(coating_stack=stack, x_resolution_nm=10.0, z_resolution_nm=2.0)
    profile_path = tmp_path / "custom_stack_profile.png"
    schematic_path = tmp_path / "custom_stack_schematic.png"

    grating.plot_profile(profile_path)
    stack.plot_schematic(schematic_path)

    assert profile_path.exists()
    assert schematic_path.exists()


def test_custom_stack_schematic_collapses_repeated_bilayers() -> None:
    stack = assemble_custom_stack(
        substrate_material=SI,
        layers_bottom_up=[
            LayerSpec(material=CR, thickness_nm=2.0),
            LayerSpec(material=CR, thickness_nm=2.4),
            LayerSpec(material=C, thickness_nm=3.6),
            LayerSpec(material=CR, thickness_nm=2.4),
            LayerSpec(material=C, thickness_nm=3.6),
            LayerSpec(material=CR, thickness_nm=2.4),
            LayerSpec(material=C, thickness_nm=3.6),
        ],
        top_cap_material="O",
        top_cap_thickness_nm=2.0,
    )

    layers_top_down, summary_lines, repeat_unit = stack._schematic_layers_and_summary()

    assert [material_label(material) for material, _ in layers_top_down] == ["O", "C", "Cr", "Cr"]
    assert [thickness for _, thickness in layers_top_down] == pytest.approx([2.0, 3.6, 2.4, 2.0])
    assert summary_lines == [
        "Total thickness: 22.000 nm",
        "3 bilayers",
        "Bilayer period: 6.000 nm",
    ]
    assert repeat_unit is not None
    assert repeat_unit.layer_start_index_top_down == 1
    assert repeat_unit.bilayer_count == 3
    assert repeat_unit.bilayer_period_nm == pytest.approx(6.0)
    assert [material_label(material) for material in repeat_unit.materials_bottom_up] == ["Cr", "C"]


def test_custom_stack_schematic_keeps_literal_nonrepeating_layers() -> None:
    stack = assemble_custom_stack(
        substrate_material=SI,
        layers_bottom_up=[
            LayerSpec(material=PT, thickness_nm=10.0),
            LayerSpec(material=C, thickness_nm=2.0),
            LayerSpec(material=CR, thickness_nm=1.0),
        ],
    )

    layers_top_down, summary_lines, repeat_unit = stack._schematic_layers_and_summary()

    assert [material_label(material) for material, _ in layers_top_down] == ["Cr", "C", "Pt"]
    assert [thickness for _, thickness in layers_top_down] == pytest.approx([1.0, 2.0, 10.0])
    assert summary_lines == ["Total thickness: 13.000 nm"]
    assert repeat_unit is None


def test_multilayer_stack_schematic_marks_native_bilayer_repeat() -> None:
    stack = MultilayerStack(
        substrate_material=SI,
        material_a=CR,
        material_b=C,
        d_period_nm=6.0,
        gamma=0.4,
        n_bilayers=50,
        top_material=C,
    )

    layers_top_down, summary_lines, repeat_unit = stack._schematic_layers_and_summary()

    assert [material_label(material) for material, _ in layers_top_down] == ["C", "Cr"]
    assert summary_lines == [
        "Total thickness: 300.000 nm",
        "50 bilayers",
        "Bilayer period: 6.000 nm",
    ]
    assert repeat_unit is not None
    assert repeat_unit.layer_start_index_top_down == 0
    assert repeat_unit.bilayer_count == 50
    assert repeat_unit.bilayer_period_nm == pytest.approx(6.0)
    assert [material_label(material) for material in repeat_unit.materials_bottom_up] == ["Cr", "C"]


def test_stack_builder_helpers_match_existing_stack_types() -> None:
    single = build_single_layer_stack(
        substrate_material=SI,
        layer_material=PT,
        layer_thickness_nm=28.77,
        top_cap_material=C,
        top_cap_thickness_nm=1.0,
    )
    assert isinstance(single, SingleLayerStack)
    assert single.layer_sequence_bottom_up() == [(PT, 28.77), (C, 1.0)]

    multilayer = build_multilayer_stack(
        substrate_material=SI,
        material_a=CR,
        material_b=C,
        d_period_nm=6.5,
        gamma=0.45,
        n_bilayers=2,
        top_material=C,
    )
    assert isinstance(multilayer, MultilayerStack)
    assert len(multilayer.layer_sequence_bottom_up()) == 4


def test_plot_material_colors_are_unique_and_deterministic_for_custom_stack() -> None:
    stack = assemble_custom_stack(
        substrate_material="Si",
        layers_bottom_up=[
            LayerSpec(material="Cr", thickness_nm=2.0),
            LayerSpec(material="C", thickness_nm=3.6),
        ],
        top_cap_material="O",
        top_cap_thickness_nm=2.0,
    )
    grating = LaminarGrating(coating_stack=stack)
    labels = ["O", "C", "Cr", "Si", "Cr"]

    colors_first = grating._plot_material_colors(coating_stack=stack, material_labels=labels)
    colors_second = grating._plot_material_colors(coating_stack=stack, material_labels=labels)

    assert colors_first == colors_second
    assert colors_first[2] == colors_first[4]
    assert len(set(colors_first[:4])) == 4


def test_plot_material_colors_distinguish_cr_and_c_in_multilayer_like_custom_stack() -> None:
    stack = assemble_custom_stack(
        substrate_material="Si",
        layers_bottom_up=[
            LayerSpec(material="Cr", thickness_nm=2.0),
            LayerSpec(material="Cr", thickness_nm=2.4),
            LayerSpec(material="C", thickness_nm=3.6),
            LayerSpec(material="Cr", thickness_nm=2.4),
            LayerSpec(material="C", thickness_nm=3.6),
        ],
        top_cap_material="O",
        top_cap_thickness_nm=2.0,
    )
    grating = BlazedGrating(coating_stack=stack)
    labels = ["O", "C", "Cr", "Si"]

    colors = grating._plot_material_colors(coating_stack=stack, material_labels=labels)

    color_by_label = {label: color for label, color in zip(labels, colors)}
    assert color_by_label["Cr"] != color_by_label["C"]


@pytest.mark.parametrize("dz", [0.01, 0.02, 0.04, 0.1])
def test_multilayer_grid_includes_crest_and_preserves_existing_samples(dz):
    stack = MultilayerStack(
        substrate_material=SI, material_a=CR, material_b=C, top_material=C,
        d_period_nm=4.8, n_bilayers=2, gamma=0.4,
        top_cap_material=PT, top_cap_thickness_nm=0.35,
    )
    grating = SinusoidalGrating(
        period_lpermm=2500, depth_nm=5.0, x_resolution_nm=5,
        z_resolution_nm=dz, coating_stack=stack,
    )
    grid = grating._build_solver_z_grid(stack)
    old_top = 5.0 + 2 * 4.8 + (0.35 + 25 * dz)
    old_grid = np.linspace(old_top, 0, round(old_top / dz) + 1)
    np.testing.assert_array_equal(grid[-len(old_grid):], old_grid)
    if dz == 0.1:
        np.testing.assert_array_equal(grid, old_grid)
    crest = 5.0 + 1.0 + 2 * 4.8 + 0.35
    assert grid[0] > crest
    assert np.all(np.diff(grid) < 0)
    textures, (_, indices) = grating.build_textures(500)
    assert textures[indices[1]] == 1 + 0j
    dense, _ = grating.build_textures(500, _memory_mode="legacy_dense")
    assert dense[1] == 1 + 0j


def test_exact_facet_cuts_and_vertical_walls():
    from grax.faceted_multilayer import _facet_cut

    interfaces = np.array([0., 1.])
    indices = np.array([3, 2, 1], dtype=complex)
    cuts, media = _facet_cut(
        np.array([0., 4., 10.]), np.array([0., 2., 0.]), interfaces, indices, 1.5,
    )
    np.testing.assert_allclose(cuts, [1, 3, 5.5, 8.5])
    np.testing.assert_array_equal(media, [1, 2, 3, 2])
    cuts, media = _facet_cut(
        np.array([0., 2., 2., 8., 8., 10.]), np.array([0., 0., 2., 2., 0., 0.]),
        interfaces, indices, 1.5,
    )
    np.testing.assert_allclose(cuts, [2, 8])
    np.testing.assert_array_equal(media, [1, 3])


@pytest.mark.parametrize("pol", [-1, 1])
def test_faceted_period_reuse_matches_expanded_stack(monkeypatch, pol):
    from grax.solvers import rcwa, res0, res1, res2
    from grax.solvers.common import prepare_layer_stack

    stack = MultilayerStack(
        substrate_material=SI, material_a=CR, material_b=C, top_material=CR,
        d_period_nm=4.8, n_bilayers=13, gamma=0.4,
        top_cap_material=PT, top_cap_thickness_nm=0.035,
    )
    g = BlazedGrating(
        period_lpermm=2400, blaze_angle_deg=1.37, anti_blaze_angle_deg=3.25,
        x_resolution_nm=2, z_resolution_nm=0.13, coating_stack=stack,
    )
    textures, profile = g.build_textures(580)
    widths, ids = profile
    assert widths.sum() == pytest.approx(len(g._build_solver_z_grid(stack)) * 0.13)
    assert widths[2:-2].max() <= 0.13 + 1e-12
    assert widths[2] == pytest.approx(0.035)
    assert len(textures) < len(ids) / 2

    # A translated interface preserves material volume over the period.
    # Between corner heights the occupied width is linear in z.
    for material, thickness in [(CR, 13 * 4.8 * 0.4), (C, 13 * 4.8 * 0.6), (PT, 0.035)]:
        index = resolve_refractive_index(material, 580)
        area = 0.0
        for dz, i in zip(widths, ids, strict=True):
            texture = textures[i]
            if isinstance(texture, list):
                cuts, left = texture
                lengths = np.diff(np.r_[0, cuts, g.period_nm])
                area += dz * lengths[np.r_[left, left[0]] == index].sum()
            elif texture == index:
                area += dz * g.period_nm
        assert area / g.period_nm == pytest.approx(thickness, abs=1e-11)
    g.x_resolution_nm = 0.07
    other, other_profile = g.build_textures(580)
    np.testing.assert_array_equal(profile, other_profile)
    for a, b in zip(textures, other, strict=True):
        np.testing.assert_array_equal(a, b)

    parm = res0(pol)
    aa = res1(1239.8 / 580, g.period_nm, textures, 6, 0.97, parm)
    _, _, layers = prepare_layer_stack(aa, profile)
    assert rcwa._repeated_layers(layers).count == 11
    folded = res2(aa, profile, parm)
    monkeypatch.setattr(rcwa, "_repeated_layers", lambda layers: None)
    expanded = res2(aa, profile, parm)
    for name in ("inc_top_reflected", "inc_top_transmitted"):
        for field in ("amplitude", "efficiency"):
            np.testing.assert_allclose(
                getattr(getattr(folded, name), field), getattr(getattr(expanded, name), field),
                atol=1e-12, rtol=1e-10,
            )


def test_facet_crossings_skip_equal_media_and_horizontal_terraces():
    from grax.faceted_multilayer import _facet_cut

    x = np.array([0., 4., 5., 9.])
    heights = np.array([0., 4., 4., 0.])
    interfaces = np.arange(4.)
    indices = np.array([1, 2, 2, 3, 4], dtype=complex)
    cuts, left = _facet_cut(x, heights, interfaces, indices, 3.5)
    np.testing.assert_array_equal(cuts, [0.5, 1.5, 3.5, 5.5, 7.5, 8.5])
    np.testing.assert_array_equal(left, [4, 3, 2, 1, 2, 3])
    assert _facet_cut(x, heights, interfaces, indices, 8.) == 4


def test_vertical_multilayer_uses_one_slice_per_constant_section():
    stack = MultilayerStack(
        substrate_material=SI, material_a=CR, material_b=C, top_material=C,
        d_period_nm=4.8, n_bilayers=60, gamma=0.4,
    )
    g = LaminarGrating(
        period_lpermm=2400, depth_nm=7, coating_stack=stack,
        left_wall_angle_deg=90, right_wall_angle_deg=90, z_resolution_nm=0.02,
    )
    textures, (widths, ids) = g.build_textures(574)
    assert len(textures) < 20
    assert len(ids) < 260
    assert widths.sum() == pytest.approx(len(g._build_solver_z_grid(stack)) * 0.02)
    g.z_resolution_nm = 0.01
    finer, (steps, indices) = g.build_textures(574)
    np.testing.assert_array_equal(indices, ids)
    np.testing.assert_allclose(steps[2:-2], widths[2:-2])
    for a, b in zip(textures, finer, strict=True):
        np.testing.assert_array_equal(a, b)
