"""Optical-data routes: the tables page and the check behind the run forms."""

from __future__ import annotations

from typing import Any

from flask import abort, jsonify, redirect, render_template, request, url_for
from grax.palik import (
    PALIK_CITATION,
    PALIK_DOI,
    PALIK_DOI_URL,
    PALIK_FILES,
    PALIK_NOTICE,
)

from ..context import WebContext
from ..energy_checks import (
    add_uploaded_table,
    check_inputs,
    deleted_included_tables,
    download_palik_tables,
    downloaded_palik,
    remove_workspace_table,
    report_payload,
    restore_workspace_table,
    table_values,
    workspace_tables,
)
from ..multilayer_design_studies import (
    MultilayerDesignStudyStore,
    MultilayerGratingStore,
    design_table_report,
    parse_study_config,
    study_config_defaults,
)
from ..persistence import PlaneMirrorStore, build_grating_from_spec
from ..pgm_jobs import (
    grating_from_form,
    mirror_from_form,
    parse_pgm_form,
    pgm_table_report,
    split_optics_form,
)
from ..plane_mirror_runs import plan_run
from ..plane_mirror_views import _plane_mirror_table_report
from ..plot_builder import _plotly_bundle_text, get_plotlyjs
from ..run_jobs import _plan_run_inputs


def register(app: Any, ctx: WebContext) -> None:
    """Add the optical-data routes."""

    def grating_run_report():
        spec = ctx.store().load(str(request.form.get("optical_object_id", "")))
        grating = build_grating_from_spec(spec)
        form, energies, _, custom_cases, sweep, sweep_cases = _plan_run_inputs(request.form, spec)
        cases = custom_cases or (sweep_cases if sweep is not None else None)
        data_dir = ctx.active_data_dir()
        if cases:
            return check_inputs(data_dir, form, cases)
        return check_inputs(data_dir, form, grating, energies)

    def mirror_run_report():
        store = PlaneMirrorStore(ctx.active_data_dir() / "saved_plane_mirrors")
        mirror = store.load(str(request.form.get("optical_object_id", "")))
        cases = plan_run(dict(mirror.get("stack_form", {})), request.form)[3]
        return _plane_mirror_table_report(ctx.active_data_dir(), request.form, cases)

    def pgm_report():
        data_dir = ctx.active_data_dir()
        grating_form, mirror_form = split_optics_form(request.form)
        return pgm_table_report(
            data_dir,
            request.form,
            grating_from_form(grating_form, data_dir),
            mirror_from_form(mirror_form),
            parse_pgm_form(request.form),
        )

    def design_report():
        data_dir = ctx.active_data_dir()
        study_id = str(request.form.get("optical_object_id", ""))
        grating_id = str(request.form.get("grating_id", ""))
        base = {**study_config_defaults()}
        if study_id:
            manifest = MultilayerDesignStudyStore(data_dir / "multilayer_designs").load(study_id)
            base = manifest["config"]
            grating_id = str(manifest.get("grating_id", ""))
        config = parse_study_config(request.form, base=base)
        if grating_id:
            gratings = MultilayerGratingStore(data_dir / "multilayer_gratings")
            config = {**config, **gratings.load(grating_id)["config"]}
        return design_table_report(data_dir / "multilayer_designs" / "_validate", config)

    reports = {
        "multilayer_design": design_report,
        "grating_run": grating_run_report,
        "mirror_run": mirror_run_report,
        "pgm": pgm_report,
    }

    def wants_json() -> bool:
        return request.accept_mimetypes.best == "application/json"

    @app.get("/materials")
    def optical_tables_page():
        return render_template(
            "materials.html",
            tables=workspace_tables(ctx.active_data_dir()),
            plotly_bundle=_plotly_bundle_text() if get_plotlyjs is not None else None,
            deleted=deleted_included_tables(ctx.active_data_dir()),
            palik={
                "files": PALIK_FILES,
                "downloaded": downloaded_palik(ctx.active_data_dir()),
                "notice": PALIK_NOTICE,
                "citation": PALIK_CITATION,
                "doi": PALIK_DOI,
                "doi_url": PALIK_DOI_URL,
            },
            message=str(request.args.get("message", "")).strip(),
            error=str(request.args.get("error", "")).strip(),
        )

    @app.post("/materials")
    def optical_table_add():
        try:
            table = add_uploaded_table(
                ctx.active_data_dir(),
                request.files.get("table_file"),
                material=str(request.form.get("material", "")),
                title=str(request.form.get("title", "")),
                source=str(request.form.get("source", "")),
            )
        except (ValueError, OSError) as error:
            if wants_json():
                return jsonify({"error": str(error)}), 422
            abort(422, str(error))
        if wants_json():  # Uploaded from a run form, which stays on its page.
            return jsonify(
                {"id": table.id, "title": table.title, "energy_range_ev": list(table.energy_range_ev)}
            )
        return redirect(url_for("optical_tables_page", message=f"Added {table.title}."))

    @app.get("/materials/<table_id>/data")
    def optical_table_data(table_id: str):
        try:
            return jsonify(table_values(ctx.active_data_dir(), table_id))
        except (ValueError, OSError) as error:
            abort(404, str(error))

    @app.post("/materials/palik")
    def optical_table_palik():
        tables, errors = download_palik_tables(
            ctx.active_data_dir(), request.form.getlist("names")
        )
        message = ""
        if tables:
            materials = ", ".join(dict.fromkeys(table.material for table in tables))
            message = f"Downloaded {len(tables)} Palik tables for {materials}."
        return redirect(url_for("optical_tables_page", message=message, error=" ".join(errors)))

    @app.post("/materials/<table_id>/delete")
    def optical_table_delete(table_id: str):
        try:
            remove_workspace_table(ctx.active_data_dir(), table_id)
        except (ValueError, OSError) as error:
            abort(404, str(error))
        return redirect(url_for("optical_tables_page", message="Table deleted."))

    @app.post("/materials/<table_id>/restore")
    def optical_table_restore(table_id: str):
        try:
            restore_workspace_table(ctx.active_data_dir(), table_id)
        except (ValueError, OSError) as error:
            abort(404, str(error))
        return redirect(url_for("optical_tables_page", message="Table restored."))

    @app.post("/_materials/check")
    def check_materials():
        """Say which tables the form's inputs would use and whether they fit."""
        build = reports.get(str(request.form.get("optical_context", "")))
        try:
            if build is None:
                raise ValueError("Unknown form.")
            report = build()
        except (TypeError, ValueError, OverflowError, KeyError, OSError):
            # Incomplete or invalid inputs are reported by the form's own checks.
            return jsonify({"ok": None})
        return jsonify(report_payload(report, request.form))
