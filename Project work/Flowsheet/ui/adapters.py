"""One adapter per family of flowsheet script, so the exporter has one shape.

The scripts do not share an interface. ``lite`` returns a namespace of
records and reads its outlets through ``LiteOutlet``; the ``full`` family
returns the ``ConcurrentVessel`` itself and reads outlets through
``outlet_at``. Each adapter hides that difference behind the same calls --
``species``, ``stream_table``, ``holdups``, ``series``, ``report`` -- and
the exporter writes the same JSON whichever model ran.

An adapter owns its model's import. Because a model script rewrites the unit
modules when it loads (PLAN.md section 4, hazard B), ``load`` is called once
per process and ``ui.runner`` is that process.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import time as clock
from types import ModuleType, SimpleNamespace

import numpy as np

from . import models


_MISSING = object()


class Adapter:
    """What the exporter needs from a solved flowsheet."""

    def __init__(self, key: str):
        self.key = key
        self.model = models.MODELS[key]
        self.module: ModuleType | None = None
        self.before: dict[str, str] = {}
        self.after: dict[str, str] = {}
        self.override_notes: list[dict] = []
        self.vessel_names: list[str] = []

    # ---------------------------------------------------------- loading
    def load(self, overrides: dict | None = None) -> ModuleType:
        """Import the unit scripts, then the model, then apply overrides.

        The order is the whole point: the model script rewrites unit
        constants as it imports, so an override applied earlier would be
        overwritten. ``before``/``after`` bracket that import so the UI can
        show which constants the model took over.

        Overrides are validated here against the real objects before
        anything is set. The server validates too, from the exported
        shapes, but this is the check that matters: it is the only one
        holding the actual tuple whose length PharmaPy will read
        positionally, and it runs whether the value came from the page,
        the command line or a script.
        """
        from . import introspect, registry

        units = models.unit_modules()
        self.before = introspect.snapshot(units)
        self.module = models.load(self.key)
        units = models.unit_modules()          # same objects, rewritten
        self.after = introspect.snapshot(units)
        self.override_notes = []
        if overrides:
            from . import overrides as override_layer

            current = {}
            for key in overrides:
                module_name, _, attribute = key.partition(".")
                module = units.get(module_name)
                if module is None or not hasattr(module, attribute):
                    raise ValueError(
                        f"{key}: no such constant. The modules this model "
                        f"has are {', '.join(sorted(units))}.")
                current[key] = getattr(module, attribute)
            clean, problems = registry.check(overrides, current)
            if problems:
                raise ValueError("these overrides were refused:\n  "
                                 + "\n  ".join(p["message"]
                                                for p in problems))
            self.override_notes = override_layer.apply(clean, units)
        return self.module

    def base_module(self) -> ModuleType:
        """The plain ``Flowsheet`` of this model's tier and mode.

        Not ``self.attr("base")``: a variant that patches its base holds
        one, but ``Flowsheet_recycle`` wraps rather than patches and
        holds none, so that lookup would fall through to the variant
        itself and it would call itself. The tier loader is the right
        source either way, and it returns the module already registered
        rather than importing a second copy -- which matters, because a
        second import would rewrite the unit constants again.
        """
        model = models.MODELS[self.key]
        if model.module == "Flowsheet":
            return self.module
        models.on_path()
        from flowsheet_tiers import load as load_tier
        return load_tier(model.tier, model.mode, "Flowsheet")

    def attr(self, name: str, default=_MISSING):
        """Anything the model defines, wherever the variant keeps it."""
        found = getattr(self.module, name, _MISSING)
        if found is not _MISSING:
            return found
        base = getattr(self.module, "base", None)
        found = getattr(base, name, _MISSING) if base is not None \
            else _MISSING
        if found is not _MISSING:
            return found
        if default is not _MISSING:
            return default
        raise AttributeError(
            f"{self.key}: neither {self.module.__name__} nor its base "
            f"defines {name}.")

    def entry(self, name: str):
        """A function of the model, wherever the variant keeps it.

        A variant script (``Flowsheet_mom``, ``Flowsheet_direct``) does
        not redefine the flowsheet: it imports the base as ``base``,
        patches it -- ``apply_moments(base, ...)`` swaps every population
        balance for its moments -- and then drives the base's own
        ``build_flowsheet``. So the function to call is the base's, and
        calling it gets the patched behaviour because the patch was
        applied to the object it closes over.
        """
        found = getattr(self.module, name, None)
        if callable(found):
            return found
        base = getattr(self.module, "base", None)
        found = getattr(base, name, None) if base is not None else None
        if callable(found):
            return found
        raise AttributeError(
            f"{self.key}: neither {self.module.__name__} nor its base "
            f"defines {name}(). A script that solves one vessel at a time "
            f"has no {name}; models.SEQUENTIAL_NOTE says what to do.")

    def build(self):
        """The flowsheet, built the way this particular script wants.

        Four signatures exist across the nine scripts, which is why this
        reads the signature instead of assuming one. The base and most
        variants take nothing. ``full/Coupled/Flowsheet_recycle`` takes
        the base module it is wrapping, plus a tear mode: it does not
        patch the base, it builds the base's flowsheet and then adds the
        recycle around it. ``lite/Coupled/Flowsheet_recycle`` takes
        keyword flags with usable defaults.
        """
        build = self.entry("build_flowsheet")
        wanted = []
        for name, parameter in inspect.signature(build).parameters.items():
            if parameter.default is not inspect.Parameter.empty:
                continue                      # it has a default; leave it
            if name == "base":
                wanted.append(self.base_module())
            else:
                raise TypeError(
                    f"{self.key}: build_flowsheet() wants {name!r} and "
                    f"nothing here knows what to pass for it. Add it to "
                    f"ui/adapters.py:Adapter.build.")
        return build(*wanted)

    # ---------------------------------------------------------- solving
    def solve(self, runtime: float, points: int) -> SimpleNamespace:
        raise NotImplementedError

    # ---------------------------------------------------------- reading
    def species(self) -> list[str]:
        raise NotImplementedError

    def vessels(self, run) -> dict:
        raise NotImplementedError

    def stream_table(self, run) -> dict[str, dict]:
        raise NotImplementedError

    def holdups(self, run) -> dict[str, float]:
        raise NotImplementedError

    def series(self, run) -> dict[str, dict]:
        raise NotImplementedError

    def report(self, run, wall: float) -> str:
        """The script's own printed report, captured.

        print_report() has four signatures across the scripts, the same
        way build_flowsheet() does, so this reads the signature rather
        than assuming (run, wall):

          lite/Coupled/Flowsheet          (run, wall)
          lite/Coupled/Flowsheet_recycle  (run, wall, recycle, dae)
          full/Coupled/Flowsheet          (cv, wall)
          full/Coupled/Flowsheet_recycle  (base, cv, wall, dae)

        Calling the default model's with two arguments is what produced
        "print_report() missing 2 required positional arguments".
        """
        report = self.entry("print_report")
        # "cv" is the ConcurrentVessel itself. FullAdapter.solve wraps it
        # as run.cv, so passing `run` gave full's print_report a
        # SimpleNamespace and "[report failed: AttributeError:
        # 'types.SimpleNamespace' object has no attribute 'members']".
        known = {"base": self.base_module(), "run": run,
                 "cv": getattr(run, "cv", run),
                 "wall": wall, "recycle": True,
                 "dae": self.model.integrator == "IDA"}
        args, unknown = [], []
        for name, parameter in inspect.signature(report).parameters.items():
            if parameter.default is not inspect.Parameter.empty:
                continue
            if name in known:
                args.append(known[name])
            else:
                unknown.append(name)

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            if unknown:
                print(f"[no report: {self.key}'s print_report() wants "
                      f"{', '.join(unknown)} and nothing here knows what "
                      f"to pass. Add it to ui/adapters.py:Adapter.report.]")
            else:
                try:
                    report(*args)
                except Exception as error:              # a report is a bonus,
                    print(f"[report failed: {type(error).__name__}: {error}]")
        return buffer.getvalue()

    def balances(self, table: dict[str, dict]) -> dict:
        """Mass in/out per unit and for the plant, from the stream table."""
        base = self._base()
        def total(label: str) -> float:
            entry = table.get(label)
            if entry is None:
                return 0.0
            return (sum(entry["liquid"].values())
                    + sum(entry["solid"].values()))

        units = {}
        for unit, (ins, outs) in base.UNIT_BALANCES.items():
            mass_in = sum(total(s) for s in ins)
            mass_out = sum(total(s) for s in outs)
            units[unit] = {"in": mass_in, "out": mass_out,
                           "gap": mass_in - mass_out,
                           "relative": ((mass_in - mass_out) / mass_in
                                        if mass_in else 0.0),
                           "inlets": list(ins), "outlets": list(outs)}
        plant_in = sum(total(s) for s in base.PLANT_IN)
        plant_out = sum(total(s) for s in base.PLANT_OUT)
        units["Plant"] = {"in": plant_in, "out": plant_out,
                          "gap": plant_in - plant_out,
                          "relative": ((plant_in - plant_out) / plant_in
                                       if plant_in else 0.0),
                          "inlets": list(base.PLANT_IN),
                          "outlets": list(base.PLANT_OUT)}
        return units

    def _base(self) -> ModuleType:
        """The full/Coupled module, which holds the balance definitions.

        Every tier reaches it, but by a different route: full/* *is* it,
        med/Sequential imports it as ``base``, and lite/Coupled gets there
        through ``lite`` (lite/Sequential), which imported it from med. The
        walk keeps the adapters from needing to know the chain.
        """
        seen = set()
        queue = [self.module]
        while queue:
            module = queue.pop(0)
            if module is None or id(module) in seen:
                continue
            seen.add(id(module))
            if hasattr(module, "UNIT_BALANCES"):
                return module
            for attr in ("base", "lite", "med", "seq"):
                queue.append(getattr(module, attr, None))
        raise AttributeError(
            f"{self.key}: no module in the chain defines UNIT_BALANCES; "
            "the mass balances come from full/Coupled/Flowsheet.py")

    # ---------------------------------------------------------- helpers
    def _entry(self, temp, liquid, solids, names) -> dict:
        """A stream-table row, dropping solver roundoff below 1e-12 kg/s."""
        return {
            "temp": float(temp),
            "liquid": {n: float(v) for n, v in zip(names, np.ravel(liquid))
                       if abs(float(v)) > 1e-12},
            "solid": {n: float(v) for n, v in dict(solids).items()
                      if abs(float(v)) > 1e-12},
        }


class LiteAdapter(Adapter):
    """lite/Coupled and lite/Sequential: one mass-based solid per vessel."""

    def solve(self, runtime: float, points: int) -> SimpleNamespace:
        start = clock.time()
        run = self.entry("run_flowsheet")(runtime, points)
        wall = clock.time() - start
        # lite/Coupled times its own solve; keep the outer wall for the log.
        run.wall_s = float(sum(run.walls.values()) or wall)
        return run

    @property
    def _lite(self) -> ModuleType:
        """lite/Sequential, which holds the shared lite helpers."""
        return getattr(self.module, "lite", self.module)

    def species(self) -> list[str]:
        return list(self._lite.species_names())

    def vessels(self, run) -> dict:
        return dict(run.vessels)

    def stream_table(self, run) -> dict[str, dict]:
        names = self.species()
        return {label: self._entry(item.temp, item.liquid, item.solids, names)
                for label, item in self._lite.stream_table(run).items()}

    def holdups(self, run) -> dict[str, float]:
        return {label: float(litres)
                for label, litres in self._lite.holdups(run).items()}

    def series(self, run) -> dict[str, dict]:
        """Each unit's discharge vs time, straight off its ``LiteOutlet``.

        The record already holds the whole history as mass flows per species
        (mass_j times the vessel's drain rate), so no replay is needed --
        unlike the full model, where every saved point costs an
        ``outlet_at``.
        """
        names = self.species()
        out: dict[str, dict] = {}
        for unit, record in run.records.items():
            liquid = np.atleast_2d(record.liquid)
            solid = np.atleast_2d(record.solid)
            out[unit] = {
                "time_s": np.ravel(record.time).astype(float).tolist(),
                "temp": np.ravel(record.temp).astype(float).tolist(),
                "dissolved": {n: liquid[:, j].astype(float).tolist()
                              for j, n in enumerate(names)
                              if np.abs(liquid[:, j]).max() > 1e-12},
                "crystals": {n: solid[:, j].astype(float).tolist()
                             for j, n in enumerate(names)
                             if np.abs(solid[:, j]).max() > 1e-12},
            }
        return out

    def transfer_laws(self, run) -> dict[str, list[dict]]:
        """Per unit, which species move which way and under what law.

        This is the lite model's answer to "what kinetics does this unit op
        use": there are no population balances left, only a two-way
        DirectTransfer per species that has a solubility law in that unit.
        ``vessel.lite_laws`` is what the lite script itself built.
        """
        out: dict[str, list[dict]] = {}
        for unit, vessel in run.vessels.items():
            laws = []
            for law in getattr(vessel, "lite_laws", []) or []:
                last = getattr(law, "last", (float("nan"), float("nan")))
                laws.append({
                    "species": law.species,
                    "crystallizes": bool(law.grows),
                    "dissolves": bool(law.dissolves),
                    "s_over_s_sat": (float(last[0])
                                     if np.isfinite(last[0]) else None),
                })
            out[unit] = laws
        return out

    def settling(self, run) -> dict[str, float]:
        return {unit: float(self._lite.settling(record))
                for unit, record in run.records.items()}

    def solver_note(self, run) -> dict:
        cv = getattr(run, "cv", None)
        med = getattr(self._lite, "med", None)
        return {
            "states": (int(cv.solver_state_collection.dim) if cv is not None
                       else None),
            "links": len(getattr(cv, "links", [])) if cv is not None else None,
            "transfer_law": getattr(med, "TRANSFER_LAW", None),
            "transfer_rate": getattr(med, "DIRECT_TRANSFER_RATE", None),
            "kink_width": getattr(self.module, "KINK_WIDTH", None),
        }


class FullAdapter(Adapter):
    """full/* and med/*: finite-volume population balances.

    Reading a solved run costs much more here: every saved time point needs
    an ``outlet_at``, which rebuilds the slurry shape. Solving one of these
    is a background job (PLAN.md section 5), so the adapter is written but
    its series are produced on demand rather than eagerly.
    """

    def solve(self, runtime: float, points: int) -> SimpleNamespace:
        start = clock.time()
        cv = self.entry("run_flowsheet")(runtime, points)
        wall = clock.time() - start
        return SimpleNamespace(cv=cv, vessels=dict(cv.members), wall_s=wall,
                               walls={"whole flowsheet": wall})

    def species(self) -> list[str]:
        return list(self.entry("species_names")())

    def vessels(self, run) -> dict:
        return dict(run.vessels)

    def stream_table(self, run) -> dict[str, dict]:
        names = self.species()
        return {label: self._entry(item.temp, item.liquid, item.solids, names)
                for label, item in self.entry("stream_table")(run.cv).items()}

    def holdups(self, run) -> dict[str, float]:
        return {label: float(litres)
                for label, litres in self.entry("holdups")(run.cv).items()}

    def series(self, run) -> dict[str, dict]:
        names = self.attr("UNIT_CRYSTALS")
        out: dict[str, dict] = {}
        for unit, vessel in run.vessels.items():
            history = self.entry("outlet_history")(
                vessel, names[unit])
            out[unit] = {
                "time_s": np.ravel(history.time).astype(float).tolist(),
                "temp": [],
                "dissolved": {s: np.ravel(v).astype(float).tolist()
                              for s, v in history.dissolved.items()
                              if np.abs(v).max() > 1e-12},
                "crystals": {s: np.ravel(v).astype(float).tolist()
                             for s, v in history.crystals.items()
                             if np.abs(v).max() > 1e-12},
            }
        return out

    def settling(self, run) -> dict[str, float]:
        return {unit: float(self.entry("settling")(
                    vessel, self.attr("UNIT_CRYSTALS")[unit]))
                for unit, vessel in run.vessels.items()}

    def solver_note(self, run) -> dict:
        cv = run.cv
        return {"states": int(cv.solver_state_collection.dim),
                "links": len(getattr(cv, "links", [])),
                "linear_solver": getattr(cv.integrator, "linear_solver", None),
                "tears": len(getattr(cv, "tears", []) or [])}


ADAPTERS = {"lite": LiteAdapter, "full": FullAdapter}


def for_model(key: str) -> Adapter:
    model = models.MODELS[key]
    return ADAPTERS[model.adapter](key)
