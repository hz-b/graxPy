"""Variable line spacing geometry, quadrature and saved runs."""

import csv
import json
import time

import numpy as np
import pytest

import grax


def test_vls_geometry():
    """Check stationary points, blaze depth, duty cycle and stack preservation."""
    with pytest.raises(ValueError):
        grax.VLS(0.9, 6, -2, 1)
    model = grax.VLS(600, 100, 0.5)
    for base in (grax.BlazedGrating(), grax.LaminarGrating()):
        local = model.at_position(base, 1)
        assert local.period_lpermm == 600.5
        if isinstance(base, grax.BlazedGrating):
            assert local.depth_nm == pytest.approx(
                local.period_nm * np.tan(np.radians(base.blaze_angle_deg))
            )
        else:
            assert local.width_to_period_ratio == base.width_to_period_ratio
            assert local.depth_nm == base.depth_nm


def test_vls_sampling():
    """Integrate a quadratic, check profile weighting and reject clipped footprints."""
    model = grax.VLS(600, 100)
    x, w = model.samples("integrated", center=2, width=6, count=3)
    assert w @ (x**2) == pytest.approx(7)
    x, w = model.samples("integrated", illumination="custom", profile=([-50, 50], [0, 1]))
    assert w @ x == pytest.approx(50 / 3)
    for n in (15, 31):
        x, w = model.samples("integrated", illumination="gaussian", sigma=15, count=n)
        assert w @ x == pytest.approx(0)
        assert w @ (x**2) == pytest.approx(222.68, rel=1e-3)
    with pytest.raises(ValueError):
        model.samples("scan", center=1)


@pytest.mark.parametrize(
    "mode,stack",
    [("integrated", "multilayer"), ("scan", "single_layer"), ("single", "single_layer")],
)
def test_vls_web(tmp_path, mode, stack):
    """Run real diffraction cases through the job manager and check saved power."""
    from grax.web.app import create_app

    client = create_app(data_dir=tmp_path).test_client()
    data = dict(
        name="VLS",
        grating_type="blazed",
        period_lpermm=600.25,
        x_resolution_nm=10,
        z_resolution_nm=2,
        blaze_angle_deg=0.75,
        spacing="vls",
        vls_length=100,
        vls_definition="ray" if stack == "multilayer" else "normal",
        vls_n1=1 / 1200.5 if stack == "multilayer" else 1,
        stack_type=stack,
        substrate_material="Si",
        layer_material="Au",
        layer_thickness_nm=30,
        material_a="Cr",
        material_b="C",
        top_material="C",
        gamma=0.45,
        d_period_nm=6,
        n_bilayers=2,
    )
    saved = client.post("/gratings", data=data)
    assert saved.status_code == 302
    response = client.post(
        saved.location + "/runs",
        data=dict(
            workflow="energy_sweep",
            energy_start_ev=500,
            energy_stop_ev=510,
            energy_points=2,
            grazing_angle_deg=2,
            diffraction_order=1,
            fourier_orders=3,
            max_workers_mode="manual",
            max_workers=1,
            vls_mode=mode,
            vls_count=3,
        ),
    )
    assert response.status_code == 302, response.data
    path = next((tmp_path / "runs").iterdir())
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["status"] in ("failed", "completed"):
            break
        time.sleep(0.1)
    assert manifest["status"] == "completed", manifest.get("error_text")
    assert client.get(response.location).status_code == 200
    rows = list(csv.DictReader((path / "vls_local.csv").read_text().splitlines()))
    selected = [r for r in rows if float(r["order"]) == 1]
    assert len(selected) == (2 if mode == "single" else 6)
    if mode != "single":
        assert float(selected[0]["efficiency"]) != float(selected[2]["efficiency"])
        assert float(selected[0]["angle_deg"]) != float(selected[2]["angle_deg"])
        (path / "selected_efficiency.png").unlink()
        assert client.get(response.location).status_code == 200
        assert (path / "selected_efficiency.png").exists()
    assert float(selected[0]["lines_per_mm"]) == pytest.approx(600.25 + float(selected[0]["x_mm"]))
    if mode == "integrated":
        assert (path / "vls_map.png").exists()
        for row in csv.DictReader((path / "summary.csv").read_text().splitlines()):
            expected = sum(
                float(r["efficiency"]) * float(r["weight"])
                for r in selected
                if r["energy_ev"] == row["energy_ev"]
            )
            assert float(row["selected_efficiency"]) == pytest.approx(expected)


def test_constant_density_and_central_mount():
    """Compare every order with a periodic baseline and check fixed central CFF."""
    from grax import simulation

    grating = grax.LaminarGrating(period_lpermm=600, x_resolution_nm=10, z_resolution_nm=2)
    central = list(
        simulation.monochromator_cases(
            grating=grating, energies_ev=[500], diffraction_order=1, cff=2.25
        )
    )
    model = grax.VLS(600, 100)
    x, w = model.samples("integrated", count=3)
    runner = simulation.BatchSimulationRunner(
        diffraction_order=1, fourier_orders=3, max_workers=1, show_progress=False
    )
    baseline, *results = runner.run_cases(central + list(model.cases(central, x)))
    average = grax.integrate_orders(results, w)
    np.testing.assert_allclose(
        average.efficiency_all, baseline.efficiency_all, rtol=1e-10, atol=1e-13
    )
    for case in grax.VLS(600, 100, 1).cases(central, x):
        assert case["grazing_angle_deg"] == central[0]["grazing_angle_deg"]


def test_ray_standard_density():
    """Check the Ray-UI refocused_horizontal.rml example at signed local z."""
    model = grax.VLS.from_ray_standard(500, 100, 0.0001497477662167482, 7.723911306599255e-09)
    assert model.density(-50) == pytest.approx(492.54157635656236, abs=1e-12)
    assert model.density(50) == pytest.approx(507.51635297823714, abs=1e-12)


def test_ray_six_coefficients():
    """Convert all six slots and check a hidden interior minimum."""
    from grax.web.vls import law

    b = (1e-4, -2e-7, 3e-10, 4e-12, -5e-14, 6e-16)
    model = grax.VLS.from_ray_standard(500, 100, *b)
    assert model.ray_standard == pytest.approx(b, abs=1e-27)
    normal = grax.VLS(500, 100, 0.1, -3e-4, 6e-7, 1e-8, -1.5e-10, 2.1e-12)
    for x in (-50, -20, 0, 35, 50):
        assert model.density(x) == pytest.approx(normal.density(x), abs=1e-12)
    legacy = dict(period_lpermm=500, vls_length=100, vls_n1=1, vls_n2=0, vls_n3=0)
    assert law(legacy).density(-50) == 450
    with pytest.raises(ValueError, match="positive"):
        grax.VLS(0.9, 4, n3=-2, n6=1)


# Ray-UI macOS 161.1024, background mode (-b), Plane Grating, design
# selection 0, automatic vlsParameter1..6 from each saved RML file.
@pytest.mark.parametrize(
    "entrance,exit_arm,alpha,energy,order,density,definition,expected",
    [
        (
            22500.0,
            10100.0,
            88.35337176373832,
            1000.0,
            1,
            1000.0,
            "ray",
            [
                0.0001466763633425855,
                1.23780487984137e-08,
                1.316649679433816e-12,
                1.257513581775517e-16,
                1.258454768305357e-20,
                1.231571233555151e-24,
            ],
        ),
        (
            1000000000000.0,
            10100.0,
            88.35337176373832,
            1000.0,
            1,
            1000.0,
            "ray",
            [
                0.0001318768504911551,
                1.303553332674083e-08,
                1.287446246157245e-12,
                1.270482163916268e-16,
                1.252696906740596e-20,
                1.234127110759464e-24,
            ],
        ),
        (
            15000.0,
            6000.0,
            85.0,
            850.0,
            2,
            600.0,
            "ray",
            [
                0.0006721891739352174,
                7.782625621224823e-08,
                1.508750465373531e-11,
                2.3394805391806e-15,
                3.941729375510029e-19,
                6.395099443181285e-23,
            ],
        ),
        (
            15000.0,
            6000.0,
            85.0,
            850.0,
            2,
            600.0,
            "normal",
            [
                0.8066270087222609,
                0.0001400872611820468,
                3.621001116896475e-08,
                7.018441617541799e-12,
                1.419022575183611e-15,
                2.68594176613614e-19,
            ],
        ),
        (
            12000.0,
            5000.0,
            80.0,
            500.0,
            -1,
            1200.0,
            "ray",
            [
                -0.001238331318842123,
                -1.265742879226144e-07,
                -3.447469640301249e-11,
                -5.947029137955969e-15,
                -1.215059712188881e-18,
                -2.289486539840637e-22,
            ],
        ),
    ],
)
def test_ray_design(entrance, exit_arm, alpha, energy, order, density, definition, expected):
    """Check all six signed terms against Ray-UI without an absolute tolerance floor."""
    from grax.web.vls import configure, law

    spec = dict(grating_type="laminar", period_lpermm=density)
    configure(
        spec,
        dict(
            spacing="vls",
            vls_use_design="yes",
            vls_length=100,
            vls_definition=definition,
            vls_design_entrance_mm=entrance,
            vls_design_exit_mm=exit_arm,
            vls_design_alpha_deg=alpha,
            vls_design_energy_ev=energy,
            vls_design_order=order,
            vls_n1=12345,
        ),
    )
    np.testing.assert_allclose(
        [spec[f"vls_n{i}"] for i in range(1, 7)], expected, rtol=1e-11, atol=0
    )
    assert law(spec).density(0) == density


@pytest.mark.parametrize(
    "override",
    [
        dict(order=0),
        dict(order=1.5),
        dict(entrance_mm=0),
        dict(exit_mm=-1),
        dict(alpha_deg=90),
        dict(energy_ev=0),
        dict(order=-100),
    ],
)
def test_invalid_vls_design(override):
    """Reject invalid inputs and evanescent design orders."""
    inputs = dict(order=1, entrance_mm=15000, exit_mm=6000, alpha_deg=85, energy_ev=850)
    with pytest.raises(ValueError):
        grax.VLS.from_design(600, 100, **(inputs | override))
