"""Every link of a flowsheet ConcurrentVessel as algebraic states, on IDA.

Shared by ``Flowsheet_alg.py`` (finite-volume populations) and
``Flowsheet_mom_alg.py`` (moments). ``apply_algebraic_links(base, ...)``
patches a flowsheet module built like ``Flowsheet_dae.py`` so that its
``build_flowsheet`` returns the same plant with every link's stream a solver
state of its own:

    y_link - g_link(x_source) = 0          (state_type = 'alg')

where g_link is the link calculation (``SlurryInlet``, or the source's outlet
for CR01H -> CR02H) and the sink reads y_link. IDA solves the vessels'
balances and the link equations together: one semi-explicit index-1 DAE.

This is PharmaPy's own machinery. ``ConcurrentVessel(tear_mode='algebraic')``
carries every *tear* stream as scaled algebraic states (``tear[<link>].
<field>``, StateCollection.ALGEBRAIC_STATE_TYPE) and puts ``state -
computed`` in their residual slots. A link is a tear when its sink is
evaluated before its source, so the members are evaluated in reverse (D03R
first, CR01H last) and all seven links become tears.

What it took for IDA to get through (found on the moments flowsheet; nothing
here changes a unit file, a PharmaPy file or another flowsheet's behaviour,
as each flowsheet runs in its own process):

- Slurry links in flow form (``AlgebraicLinkVessel._tear_layout``,
  ``live_values``, ``evaluate_inputs``). A slurry link's state is the slurry
  flow, the liquor composition and temperature, each sink solid's crystal
  flow (``pop_flow0``, ``pop_flow1``, ...: the population times the flow)
  and the mass flow of crystals dissolving in the link (``dissolved``). The
  per-m3 form the ODE flowsheets pass is 0/0 for a filter cake as its
  crystals vanish (the cake shrinks with them), and jumped when CR02H's first
  crystals reached F01H (t = 416 s).
- Populations pass the links unclipped (``physical``). Clipping at zero put a
  corner exactly where an empty link sits (failure at t = 0.085 s). Liquid
  flows and compositions are still clipped: there a negative trace would trip
  the sink's positivity limiter.
- No positivity limiter (``positivity_limiter=False``). Each vessel throttles
  its outlet as a near-empty species runs out; inside a link equation that
  is a switch (slope 1e8 on one side, ~1 on the other) and Newton could not
  converge across it (t = 439 s). Without it an inventory can dip about atol
  below zero; on the moments plant the results did not change.
- Dense linear algebra with a block-colored Jacobian (``ColoredDAEBackend``).
  GMRES fails on the link rows (as ``ConcurrentVessel.configure_solver``
  warns), and IDA's own dense finite differences cost a residual per state.
- Link population states scaled (``scale``): every link starts empty, and
  PharmaPy's fallback scale of 1 would leave IDA an absolute tolerance of
  1e-8 crystals per m3.
- State events off (``events=False``), for the reason in
  ``Flowsheet_mom_dae.py``.
"""

from __future__ import annotations

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from PharmaPy.ConcurrentVessel import ConcurrentVessel, CoupledInlet
from PharmaPy.DataClasses import PhaseRef, StateKey

FLOW_SCALE = 1e-5       # m3/s, a typical slurry flow
DISSOLVED_SCALE = 1e-5  # kg/s of crystals dissolving in a link
MIN_FLOW = 1e-12        # m3/s; see evaluate_inputs


# ------------------------------------------------ block-colored Jacobian
def jacobian_layers(cv):
    """Group the columns so one residual evaluation fills many of them.

    With every link an algebraic state, a vessel's rows depend on its own
    states and its inlet link only, and a link's rows on its own states and
    its source vessel only. So each block of columns (a vessel, or a link)
    touches a known set of row blocks:

        vessel A  ->  A, and every link leaving A
        link L    ->  L, L's sink, and every link leaving the sink

    (the last because a vessel's outlet flow follows its inlet flow). Blocks
    whose row sets do not overlap go in one layer, and one evaluation
    perturbs column k of every block in the layer at once. Returns a list of
    layers, each a list of (column slice, row indices).
    """
    def leaving(name):
        return [cv._tear_blocks[link.label] for link in cv.tears
                if link.source == name]

    rows_of = []
    for name, cols in cv._member_slices.items():
        rows_of.append((cols, [cols] + leaving(name)))
    for link in cv.tears:
        cols = cv._tear_blocks[link.label]
        rows_of.append(
            (cols, [cols, cv._member_slices[link.sink]] + leaving(link.sink)))

    def index(slices):
        return np.concatenate([np.arange(s.start, s.stop) for s in slices])

    blocks = sorted(((cols, index(rows)) for cols, rows in rows_of),
                    key=lambda block: block[0].start - block[0].stop)
    layers = []
    for cols, rows in blocks:  # greedy, largest block first
        for layer in layers:
            if all(np.intersect1d(rows, other).size == 0
                   for _, other in layer):
                layer.append((cols, rows))
                break
        else:
            layers.append([(cols, rows)])
    return layers


def colored_backend_class(base):
    """``base.DAEBackend`` with a block-colored dense Jacobian."""

    class ColoredDAEBackend(base.DAEBackend):
        """IDA with a dense Jacobian built by block-colored finite
        differences.

        IDA's own dense Jacobian perturbs one state per residual.
        ``jacobian_layers`` lets one residual fill a column of every vessel
        and link at once, so a Jacobian costs as many residuals as the widest
        blocks of its layers. The increments are IDA's own:
        max(sqrt(eps) * max(|y|, |yd / c|), rtol * |y| + atol).
        """

        jacobians = 0

        def compile_integrator(self, unit, *args, **kwargs):
            import PharmaPy.IntegratorBackends as backends
            backend = self
            make_ida = backends.IDA

            def ida_with_jacobian(problem):
                # Assimulo only takes a Jacobian present when IDA is built.
                problem.jac = backend.make_jacobian(unit)
                solver = make_ida(problem)
                solver.usejac = True
                return solver

            backends.IDA = ida_with_jacobian
            try:
                states = super().compile_integrator(unit, *args, **kwargs)
            finally:
                backends.IDA = make_ida
            self.set_linear_solver("dense")
            return states

        def make_jacobian(self, unit):
            from assimulo.exception import AssimuloRecoverableError
            backend = self
            algebraic = unit.solver_state_collection.algebraic_mask
            sign = np.where(algebraic, 1.0, -1.0)   # F = yd - f  |  F = g
            layers = jacobian_layers(unit)
            rtol = float(base.SOLVER_OPTIONS.get("rtol", 1e-6))
            atol = float(base.SOLVER_OPTIONS.get("atol", 1e-8))
            srur = np.sqrt(np.finfo(float).eps)
            n = algebraic.size
            diagonal = np.flatnonzero(~algebraic)

            def rates(time, states):
                values = np.array(unit.unit_model(time=time, states=states),
                                  dtype=float)
                if not np.all(np.isfinite(values)):
                    raise FloatingPointError("non-finite rates")
                return values

            def jacobian(c, time, y, yd, *sw):
                backend.jacobians += 1
                y = np.asarray(y, dtype=float)
                yd = np.asarray(yd, dtype=float)
                inc = np.maximum(srur * np.maximum(np.abs(y), np.abs(yd) / c),
                                 rtol * np.abs(y) + atol)
                jac = np.zeros((n, n))
                try:
                    base_rates = rates(time, y)
                    for layer in layers:
                        width = max(cols.stop - cols.start
                                    for cols, _ in layer)
                        for k in range(width):
                            columns = [(cols.start + k, rows)
                                       for cols, rows in layer
                                       if cols.start + k < cols.stop]
                            trial = y.copy()
                            for j, _ in columns:
                                trial[j] += inc[j]
                            delta = rates(time, trial) - base_rates
                            for j, rows in columns:
                                jac[rows, j] = (sign[rows] * delta[rows]
                                                / inc[j])
                except (ValueError, FloatingPointError) as error:
                    base.DAEBackend.rejected += 1
                    raise AssimuloRecoverableError(str(error)) from error
                jac[diagonal, diagonal] += c
                return jac

            return jacobian

    return ColoredDAEBackend


# ------------------------------------------------ the patch
def apply_algebraic_links(base, pop_name, scale, events=False,
                          positivity_limiter=False):
    """Make ``base.build_flowsheet`` return the all-algebraic-links plant.

    pop_name : the population state ("distrib" or "mu_n").
    scale : scale(vol_weights) -> per-entry scale of a population per m3 of
        slurry, given that solid's ``SlurryShape.vol_weights``. Flows are
        scaled by it times FLOW_SCALE.

    Call after any other patch that replaces ``base.build_flowsheet`` or the
    slurry bookkeeping (``Flowsheet_mom.apply_moments``).
    """
    base.LINEAR_SOLVER = "dense"
    backend_class = colored_backend_class(base)

    def solid_fields(coupling):
        return [f"pop_flow{k}" for k in range(len(coupling.picks))]

    def physical(values):
        """CoupledInlet.physical, leaving populations unclipped."""
        return {name: (value
                       if name == pop_name or name.startswith("pop_flow")
                       else np.maximum(value, 0.0)
                       if isinstance(value, np.ndarray)
                       else max(float(value), 0.0))
                for name, value in values.items()}

    def live_values(self):
        if self.source is None:
            raise RuntimeError("This slurry inlet was copied without its "
                               "source; solve through the ConcurrentVessel.")
        shape, source = self.shape, self.source
        outlet = source.outlet_values()
        populations = [np.asarray(source._state_value_at(
            StateKey(pop_name, PhaseRef("solid", k)),
            source._last_evaluation), dtype=float)
            for k in range(len(shape.mass_weights))]
        conc = np.maximum(np.asarray(outlet["mole_conc"], dtype=float), 0.0)
        liquid_flow, crystals = shape.absolute(
            max(float(outlet["vol_flow"]), 0.0), conc, populations)
        if self.separator is not None:
            liquid_flow, crystals = base.split_cake(
                self.separator, shape, conc, liquid_flow, crystals)
        crystals = [base.fold_top_cell(n, w)
                    for n, w in zip(crystals, shape.vol_weights)]

        dissolved = np.array([float(crystals[k] @ shape.mass_weights[k])
                              for k, _ in self.dissolve])
        self.dissolved = float(dissolved.sum())
        kept = [crystals[k] for k in self.picks]
        values = {
            "vol_flow": liquid_flow + sum(float(n @ shape.vol_weights[k])
                                          for n, k in zip(kept, self.picks)),
            "mole_conc": conc,
            "temp": float(outlet["temp"]),
        }
        values.update(zip(solid_fields(self), kept))
        if self.dissolve:
            values["dissolved"] = dissolved
        return values

    def evaluate_inputs(self, time):
        if self.frozen is not None:
            values = self.frozen
        elif self.override is not None:
            values = self.physical(self.override)
        else:
            values = self.live_values()
        self.last_served = values

        shape = self.shape
        vol_flow = max(float(values.get("vol_flow", 0.0)), 0.0)
        flows = [np.asarray(values.get(field, np.zeros_like(
            shape.vol_weights[k])), dtype=float)
            for field, k in zip(solid_fields(self), self.picks)]
        liquid_flow = vol_flow - sum(float(n @ shape.vol_weights[k])
                                     for n, k in zip(flows, self.picks))
        conc = np.array(values.get("mole_conc", np.zeros(len(shape.names))),
                        dtype=float)
        # Back to per-volume values for the sink. Dividing by max(flow,
        # MIN_FLOW) rather than switching at zero keeps what the sink
        # receives (flow times per-volume value) continuous in the states.
        if self.dissolve:
            masses = np.atleast_1d(values.get("dissolved",
                                              np.zeros(len(self.dissolve))))
            for (_, j), mass in zip(self.dissolve, masses):
                conc[j] += mass / (shape.mw[j] * max(liquid_flow, MIN_FLOW))
        self.solids = [n / max(vol_flow, MIN_FLOW) for n in flows]
        return {"vol_flow": vol_flow, "mole_conc": conc,
                "temp": float(values.get("temp", 298.15)),
                pop_name: np.mean(self.solids, axis=0)}

    class AlgebraicLinkVessel(ConcurrentVessel):
        """ConcurrentVessel with every link an algebraic tear."""

        def _tear_layout(self, link):
            coupling = link.coupling
            if not isinstance(coupling, base.SlurryInlet):
                return super()._tear_layout(link)
            shape = coupling.shape
            return ([("vol_flow", 1), ("mole_conc", len(shape.names)),
                     ("temp", 1)]
                    + [(field, len(shape.vol_weights[k])) for field, k
                       in zip(solid_fields(coupling), coupling.picks)]
                    + ([("dissolved", len(coupling.dissolve))]
                       if coupling.dissolve else []))

        def _choose_tear_scales(self, values):
            scales = super()._choose_tear_scales(values)
            for link in self.tears:
                fields = scales[link.label]
                coupling = link.coupling
                if isinstance(coupling, base.SlurryInlet):
                    weights = coupling.shape.vol_weights
                    for field, k in zip(solid_fields(coupling),
                                        coupling.picks):
                        fields[field] = scale(weights[k]) * FLOW_SCALE
                    if "dissolved" in fields:
                        fields["dissolved"] = DISSOLVED_SCALE
                elif pop_name in fields:  # a plain link, per m3 of slurry
                    weights = base.SlurryShape(coupling.source).vol_weights
                    fields[pop_name] = scale(weights[0])
            return scales

        def _priming_values(self, link):
            # Sources are evaluated after their sinks here, so on the very
            # first sweep a source may have no evaluated outlet yet.
            try:
                return link.coupling.live_values()
            except Exception:  # noqa: BLE001 - only seeds the first sweep
                return {"vol_flow": 0.0}

        if not events:
            @property
            def compiled_events(self):
                return []

    CoupledInlet.physical = staticmethod(physical)
    base.SlurryInlet.live_values = live_values
    base.SlurryInlet.evaluate_inputs = evaluate_inputs
    build = base.build_flowsheet

    def build_flowsheet():
        cv = build()
        cv.__class__ = AlgebraicLinkVessel
        cv.tear_mode = cv.active_tear_mode = "algebraic"
        cv._requested_order = list(cv.members)[::-1]
        cv.integrator = backend_class(options=dict(base.SOLVER_OPTIONS))
        if not positivity_limiter:
            for member in cv.members.values():
                member.apply_rate_scaling = lambda *args, **kwargs: False
        return cv

    base.build_flowsheet = build_flowsheet
    return base


def report_solver(flowsheet, base):
    n_alg = int(flowsheet.solver_state_collection._algebraic_mask.sum())
    print(f"Solver states: {flowsheet.solver_state_collection._dim} "
          f"({n_alg} algebraic link states over {len(flowsheet.tears)} "
          "links)")
    print(f"IDA residuals rejected and retried: {base.DAEBackend.rejected}; "
          f"Jacobians built: {flowsheet.integrator.jacobians}")
