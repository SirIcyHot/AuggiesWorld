"""What the Unit ops tab says about a vessel, and whether it is true.

Most of these guard a specific wrong claim the UI could make and that
nobody would catch by looking, because a wrong rate exponent or a
reference temperature 35 K out still reads like chemistry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))


# ----------------------------------------------------- the settings table
def test_every_unit_has_a_settings_table(built, ui):
    """The complaint that started this: only the two units whose
    settings_rows() takes nothing but a vessel had a table."""
    from ui import introspect

    info = introspect.unit_info(built, [])
    assert len(info) >= 8
    for name, detail in info.items():
        assert detail["built_rows"], f"{name} has no settings table"


def test_the_table_says_where_each_feed_comes_from(built, ui):
    """A StreamConnection has no name and no source; the links do."""
    from ui import introspect

    info = introspect.unit_info(built, [])
    feeds = {row["setting"] for row in info["D01R"]["built_rows"]
             if row["group"] == "Feeds"}
    assert any(name.startswith("from ") for name in feeds), feeds
    assert any("external" in name for name in feeds), feeds


def test_an_empty_phase_is_not_given_a_composition(built, ui):
    """PharmaPy fills an unused solid's mass_frac with 1/n. Printing
    that as a composition invents a charge nobody made."""
    from ui import introspect

    info = introspect.unit_info(built, list("ABCDEFGHIJKL"))
    for name, detail in info.items():
        rows = {(r["group"], r["setting"]): r["value"]
                for r in detail["built_rows"]}
        for group in ("Initial solid", "Initial liquid"):
            if rows.get((group, "Mass"), "1") == "0 kg":
                assert (group, "Composition") not in rows, name
                assert rows.get((group, "Charge")) == "empty at t = 0"


def test_the_table_does_not_report_an_outlet_flow_before_the_solve(
        built, ui):
    """At build time an outlet stream is a copy of the vessel's phase,
    so its "flow" is the holdup in kg wearing a kg/s label."""
    from ui import introspect

    info = introspect.unit_info(built, [])
    for name, detail in info.items():
        groups = {row["group"] for row in detail["built_rows"]}
        assert "Discharge" not in groups, name


# ------------------------------------------------------------- reactions
@pytest.fixture
def reactions(built):
    from ui import introspect

    return {name: introspect._reactions(vessel)
            for name, vessel in built.members.items()}


def test_the_rate_exponents_come_from_params_f_not_the_arrow(reactions):
    """CR01H's stoichiometry is 2 A + C -> B + F and its rate is first
    order in A. Kinetics.py line 537 passes params_f into elem_f_model
    as the exponent matrix, so params_f is what gets integrated; a panel
    that read the order off the arrow would state 2."""
    one = reactions["CR01H"]["reactions"][0]
    assert one["consumes"]["A"] == 2.0
    assert one["orders"]["A"] == 1.0
    assert one["rate_law"] == "r1 = k1 [A] [C]"
    assert one["non_elementary"], "the disagreement has to be flagged"


def test_the_orders_match_the_unit_script(reactions, ui):
    """CR02R's three reactions, against R02R.REACTION_ORDERS."""
    import R02R

    for i, declared in enumerate(R02R.REACTION_ORDERS):
        got = reactions["CR02R"]["reactions"][i]["orders"]
        for species, order in declared.items():
            if order:
                assert got[species] == pytest.approx(order), (i, species)


def test_the_rate_constants_come_from_phi_not_from_the_param_keys(
        reactions, ui):
    """With one reaction PharmaPy names them k_1 and E_{a, 1}; with
    three it names them k_1 and k_2, and the second is the activation
    energies. phi_1 and phi_2 are what temp_term uses."""
    import R02R

    got = reactions["CR02R"]["reactions"]
    assert [r["k_ref"] for r in got] == pytest.approx(
        list(R02R.RATE_CONSTANTS))
    assert [r["ea"] for r in got] == pytest.approx(
        list(R02R.ACTIVATION_ENERGIES))


def test_the_two_reference_temperatures_are_not_confused(reactions, ui):
    """temp_ref is where the rate constants are quoted; tref_hrxn is
    where the heat of reaction is. For CR02R they differ by 35 K."""
    import R02R

    detail = reactions["CR02R"]
    assert detail["temp_ref"] == pytest.approx(R02R.KINETICS_TEMP_REF)
    assert detail["heat_ref"] != detail["temp_ref"]


def test_the_arrhenius_form_is_the_one_pharmapy_evaluates(reactions):
    """Kinetics.temp_term: k = k_ref * exp(Ea/R * (1/T_ref - 1/T)), so
    the sign convention is stated, not left to the reader."""
    form = reactions["CR01H"]["arrhenius"]
    assert "1/T_ref - 1/T" in form
    assert "Ea/R" in form


def test_the_equation_is_balanced_as_written(reactions):
    for name, detail in reactions.items():
        if detail is None:
            continue
        for one in detail["reactions"]:
            assert "\u2192" in one["equation"]
            assert one["consumes"] and one["produces"], (name, one)


# ------------------------------------------------- the default model
def test_the_default_model_keeps_the_recycle_streams(ui):
    from ui import models, runner

    assert models.DEFAULT_MODEL == "lite_recycle"
    assert models.DEFAULT_MODEL in models.RUNNABLE
    assert runner.default_config()["model"] == models.DEFAULT_MODEL


def test_the_models_worth_recommending_say_why(ui):
    from ui import models

    flagged = {key: model.recommended
               for key, model in models.MODELS.items() if model.recommended}
    assert set(flagged) == {"lite_recycle", "full_recycle", "full",
                            "full_nutsche"}
    # full_recycle is the only runnable model with both population
    # balances and the recycle, which is what a CSD-driven filtration
    # calculation needs.
    assert "crystal size" in models.MODELS["full_recycle"].notes
    # full joined them when casadi turned it from an hour on CVode, and
    # unusable on scipy, into minutes with no Assimulo at all.
    assert "casadi" in models.MODELS["full"].notes
    assert models.MODELS["full"].scipy_impractical, \
        "still true of scipy; casadi is the way round it"


# ------------------------------------------- a flowsheet with a nutsche
@pytest.mark.slow
def test_the_unit_panel_reads_a_nutsche_flowsheet(ui):
    """The plant's filters are ContinuousFilters today, evaluated inside
    a link. A NutscheFilter is not: it has a cake, a cycle and a state,
    so it is a member of the ConcurrentVessel like any vessel. This runs
    the Unit ops introspection over Project work/NutscheDemo, the one
    flowsheet in the repository that already wires nutsches, to check
    that nothing in the panel assumes the class it is looking at.
    """
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[2]
    demo = root / "Project work" / "NutscheDemo" / "nutsche_switching.py"
    if not demo.is_file():
        pytest.skip("NutscheDemo is not in this checkout")
    sys.path.insert(0, str(root / "CustomUnitOps"))

    spec = importlib.util.spec_from_file_location("nutsche_switching", demo)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    from ui import introspect

    cv = module.build()
    info = introspect.unit_info(cv, ["A", "B", "C", "D", "solvent"])

    classes = {detail["class"] for detail in info.values()}
    assert "NutscheFilter" in classes, classes
    for name, detail in info.items():
        assert detail["built_rows"], f"{name} has no settings table"
        groups = {row["group"] for row in detail["built_rows"]}
        assert "Vessel" in groups, name
    # and the class is read, never assumed
    for name, detail in info.items():
        assert detail["class"] != "ContinuousFilter" or "F" in name


def test_a_filter_module_reports_the_class_it_builds(ui):
    """Today they all build ContinuousFilter. The point is that the
    exporter asks rather than hardcodes, so a nutsche swap needs no
    change here."""
    import importlib

    from ui import export, models

    models.on_path()
    for unit in ("F01H", "F01R"):
        built = export._filter_class(importlib.import_module(unit))
        assert built.endswith("Filter"), built


def test_the_models_scipy_cannot_carry_are_marked(ui):
    """Measured in this container, not inferred: full and full_recycle
    keep the stiff dissolution kinetics at ~1024 states, and scipy's
    implicit methods always do a direct linear solve, so they build a
    dense finite-difference Jacobian where the script asks for CVode
    with GMRES. full_recycle finished neither 300 s of plant in 69 min
    nor 10 s in 25 min.

    full_direct is the control: it asks for krylov too and has 965
    states, but its DirectTransfer removes the stiff kinetics and it
    solved 300 s in 1.3 min. So the flag tracks what was measured, not
    what a script requests.
    """
    from ui import models

    marked = {k for k, m in models.MODELS.items() if m.scipy_impractical}
    # full_nutsche joins them by measurement, not by family: SciPy was
    # still inside two of its cycles after 10 minutes, where casadi does
    # 10 h of plant in 105 min.
    assert marked == {"full", "full_recycle", "full_dae", "full_nutsche"}
    assert not models.MODELS["full_direct"].scipy_impractical
    assert not models.MODELS["full_mom"].scipy_impractical


def test_a_quoted_wall_time_says_what_it_was_measured_on(ui):
    from ui import models

    for key, model in models.MODELS.items():
        if model.wall_min:
            assert model.wall_on, f"{key} quotes a time with no integrator"
    assert models.MODELS["full_dae"].wall_on == "IDA"


# ------------------------------------------- imported reference runs
def test_an_import_whose_wall_time_disagrees_is_flagged(ui, tmp_path):
    """results_recycle/flowsheet_streams.json records wall_s = 191 s,
    while run_full.log in the same folder reports 570.1 min and
    flowsheet_profiles quoted 203 min (the D01R-at-20C variant). Three
    runs, one record. The import is still worth having -- the streams
    are real -- but it must not be dated as the quoted run.
    """
    import json
    from pathlib import Path as P

    from ui import models

    runs = P(models.FLOWSHEET_DIR) / "ui" / "runs" / "imported-full_recycle"
    if not runs.is_dir():
        pytest.skip("imported runs are not in this checkout")
    record = json.loads((runs / "run.json").read_text())
    note = record["provenance"].get("mismatch")
    assert note, "the 179x disagreement is not flagged"
    assert "not the same run" in note
    assert "run_full.log" in note, "cite the folder's own log, not a guess"
    assert record["provenance"]["runtime_s_assumed"] is True


def test_the_other_imports_agree_with_what_is_quoted(ui):
    """The flag has to mean something, so the models whose streams file
    does match its quoted wall time must come through unflagged."""
    import json
    from pathlib import Path as P

    from ui import models

    base = P(models.FLOWSHEET_DIR) / "ui" / "runs"
    if not base.is_dir():
        pytest.skip("imported runs are not in this checkout")
    flagged = set()
    for folder in base.glob("imported-*"):
        record = json.loads((folder / "run.json").read_text())
        if record["provenance"].get("mismatch"):
            flagged.add(folder.name)
    assert flagged == {"imported-full_recycle"}, flagged


def test_the_registry_quotes_the_log_in_the_folder_it_names(ui):
    """full_recycle's entry pointed at results_recycle while quoting
    results_recycle_D01R20C's 203 min and 1024 states. The folder's own
    log says 570.1 min and 1025 states."""
    from ui import models

    model = models.MODELS["full_recycle"]
    assert model.wall_min == 570.0
    assert model.states == 1025


def test_an_unverified_import_is_never_offered_as_a_solved_config(ui):
    """runstore.find_by_hash hands back an "ok" run as "this exact
    config is already solved". Handing back a run whose cakes are empty
    as the answer to a 16 h request is the worst failure this UI has, so
    a flagged import does not get that status.
    """
    import json
    from pathlib import Path as P

    from ui import models, runstore

    folder = (P(models.FLOWSHEET_DIR) / "ui" / "runs"
              / "imported-full_recycle")
    if not folder.is_dir():
        pytest.skip("imported runs are not in this checkout")
    record = json.loads((folder / "run.json").read_text())
    assert record["status"] == "unverified"
    assert runstore.find_by_hash(record["hash"]) is None


def test_the_unconverged_reference_is_what_the_flag_says_it_is(ui):
    """The evidence behind the flag, so it cannot quietly stop being
    true: in results_recycle/flowsheet_streams.json the specified feeds
    match the log to the digit while the cakes are empty. A converged
    16 h run of a plant with four filters has solids in its cakes.
    """
    import json
    from pathlib import Path as P

    from ui import models

    path = (P(models.FLOWSHEET_DIR) / "full" / "Coupled" / "results_recycle"
            / "flowsheet_streams.json")
    if not path.is_file():
        pytest.skip("results_recycle is not in this checkout")
    streams = json.loads(path.read_text())["streams"]

    def solid(name):
        return sum(streams.get(name, {}).get("solid", {}).values())

    # every cake on the R train is empty
    for cake in ("F01R cake", "W02R cake"):
        assert solid(cake) == 0.0, f"{cake} is not empty after all"
    # while the specified feeds are present and right
    for feed in ("Feed B", "Feed L", "Feed C"):
        total = sum(streams[feed]["liquid"].values())
        assert total > 0, feed


def test_the_report_is_called_with_the_arguments_its_script_wants(ui):
    """print_report() has four signatures across the scripts, the same
    way build_flowsheet() does. Calling the DEFAULT model's with two
    arguments is what produced, in every lite_recycle run,

        [report failed: TypeError: print_report() missing 2 required
         positional arguments: 'recycle' and 'dae']
    """
    import inspect

    from ui import adapters

    adapter = adapters.Adapter("lite_recycle")
    adapter.load()
    wanted = [
        name for name, p in
        inspect.signature(adapter.entry("print_report")).parameters.items()
        if p.default is inspect.Parameter.empty]
    assert wanted == ["run", "wall", "recycle", "dae"], wanted
    # and the adapter knows a value for every one of them
    source = inspect.getsource(adapters.Adapter.report)
    for name in wanted:
        assert f'"{name}"' in source, f"report() cannot supply {name}"


def test_a_report_it_cannot_call_says_so_instead_of_raising(ui, monkeypatch):
    """An unknown argument must not take the run down with it: the
    report is a bonus on top of a solve that already succeeded."""
    from ui import adapters

    adapter = adapters.Adapter("lite")
    adapter.load()

    def odd(run, wall, something_new):          # noqa: ARG001
        print("never reached")

    monkeypatch.setattr(adapter, "entry",
                        lambda name: odd if name == "print_report"
                        else adapters.Adapter.entry(adapter, name))
    out = adapter.report(object(), 1.0)
    assert "something_new" in out and "no report" in out


@pytest.mark.slow
def test_the_default_model_actually_writes_a_report(ui, tmp_path):
    """The signatures above are necessary, not sufficient -- this runs
    a short lite_recycle solve and checks a real report comes out."""
    from ui import runner

    stored = runner.solve({"model": "lite_recycle", "runtime_s": 300.0,
                           "points": 3, "solver": {"integrator": "scipy"}},
                          tmp_path)
    report = (tmp_path / stored["id"] / "report.txt").read_text()
    assert "report failed" not in report, report[:400]
    assert "Streams at the final time" in report


def test_the_report_gets_the_vessel_not_its_wrapper(ui):
    """full's print_report(cv, wall) wants the ConcurrentVessel, and
    FullAdapter.solve wraps it as run.cv. Passing the wrapper produced,
    on every full run,

        [report failed: AttributeError: 'types.SimpleNamespace' object
         has no attribute 'members']
    """
    import inspect
    from types import SimpleNamespace

    from ui import adapters

    source = inspect.getsource(adapters.Adapter.report)
    assert 'getattr(run, "cv", run)' in source

    # the mapping picks the inner vessel out of a wrapper
    vessel = SimpleNamespace(members={"CR01H": object()})
    run = SimpleNamespace(cv=vessel)
    assert getattr(run, "cv", run) is vessel
    # and leaves a bare run alone
    bare = SimpleNamespace(members={})
    assert getattr(bare, "cv", bare) is bare
