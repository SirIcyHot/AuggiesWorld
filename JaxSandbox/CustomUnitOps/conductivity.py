"""Electrical conductivity of a process liquid from its composition.

A soft sensor for the wash and filtrate streams: given a liquid's mass
fractions and temperature it returns the conductivity a probe would read,
raw and compensated to 25 C (what an industrial transmitter reports).

Model
-----
Only the species listed in ``IonParams`` carry charge; every other species
(solvents, dissolved crystals) adds nothing. For each ionic species i

    kappa_i = 0.1 * alpha_i(w_water) * Lambda_i(c_ion) * c_i         [S/m]

    Lambda_i = Lambda0_i / (1 + K_i sqrt(c_ion)) * exp(-c_ion / c_v)

- ``c_i`` [mol/L] from the mass fractions and the ideal-mixing density of
  the compound database's pure-liquid densities (PharmaPy's rule, as in
  ``Project work/Flowsheet/stream_volume.py``).
- ``Lambda0_i`` [S cm2/mol]: molar conductivity at infinite dilution.
- ``1 + K sqrt(c)``: ion-ion screening (Kohlrausch / Debye-Hueckel-Onsager
  shape at low c, kept positive at high c).
- ``exp(-c/c_v)``: viscosity and ion pairing at high concentration. With it
  kappa against c rises, peaks and falls, as real concentrated
  electrolytes do; above the peak one kappa matches two concentrations,
  and ``ConductivityModel.peak_concentration`` / ``ambiguous`` flag it.
- ``alpha_i(w_water) = w^n / (w^n + w_half^n)``: the share that dissociates.
  Ions need water to separate, so the conductivity collapses as a wash
  replaces the water in a liquor with a non-aqueous solvent. Water (B) is
  the only species named here.
- ``c_ion = sum_i alpha_i c_i``, the free-ion concentration all ions share.

    kappa(T) = kappa_bg + sum_i kappa_i,   kappa_raw = kappa(T) at T,
    kappa_25 = kappa_raw / (1 + a (T - 298.15))    (linear compensation)

Every parameter is a placeholder (``source='assumed'``) until it is fitted
to measured conductivities of the real liquors (``CALIBRATION_EXPERIMENT``).
Which species are ionic is itself an assumption to confirm.

Units: kappa [S/m] (1 S/m = 10 mS/cm), c [mol/L], T [K].
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

DB_PATH = (Path(__file__).resolve().parents[1] / "compounddatabase"
           / "compound_databaseActual.json")

WATER = "B"
T_REF = 298.15  # K

CALIBRATION_EXPERIMENT = (
    "C1", "Conductivity calibration of the liquors",
    "Make up mother liquor / wash solvent mixtures across the whole wash "
    "path (100:0 to 0:100 by mass, 8-10 points), plus the mother liquor "
    "diluted with water. Read conductivity with the plant probe at 2-3 "
    "temperatures. Fit Lambda0, K, c_v, w_half, n and the temperature "
    "coefficient per ionic species; check where kappa peaks.")


@dataclass(frozen=True)
class IonParams:
    """Conductivity parameters of one ionic species."""

    lambda0: float              # S cm2/mol, infinite dilution, 25 C
    k_screen: float = 0.5       # (L/mol)^0.5
    c_visc: float = 8.0         # mol/L
    w_half: float = 0.15        # water mass fraction for half dissociation
    n_hill: float = 2.0         # steepness of the dissociation curve
    source: str = "assumed"     # 'assumed' | 'measured'


# Placeholders: which species are ionic, and every value, are assumptions
# to confirm against measured conductivities (CALIBRATION_EXPERIMENT).
DEFAULT_IONS = {
    "A": IonParams(lambda0=400.0),
    "I": IonParams(lambda0=130.0),
}
DEFAULT_BACKGROUND = 1e-4       # S/m (1 uS/cm): solvent with no ions
DEFAULT_TEMP_COEFF = 0.02       # 1/K


@lru_cache(maxsize=None)
def database(db_path: str = str(DB_PATH)) -> dict:
    """{species: (molar mass [g/mol], liquid density [kg/m3])}."""
    data = json.loads(Path(db_path).read_text())
    return {name: (float(e["mw"]), float(e["rho_liq"]))
            for name, e in data.items()}


@dataclass
class ConductivityModel:
    """kappa from composition; see the module docstring."""

    names: tuple
    ions: dict = field(default_factory=lambda: dict(DEFAULT_IONS))
    background: float = DEFAULT_BACKGROUND
    temp_coeff: float = DEFAULT_TEMP_COEFF
    water: str = WATER
    db_path: str = str(DB_PATH)

    def __post_init__(self):
        self.names = tuple(self.names)
        db = database(self.db_path)
        self.mw = np.array([db[n][0] for n in self.names])
        self.rho = np.array([db[n][1] for n in self.names])
        self.ion_index = np.array([self.names.index(n) for n in self.ions
                                   if n in self.names], dtype=int)
        par = [self.ions[n] for n in self.ions if n in self.names]
        self._lambda0 = np.array([p.lambda0 for p in par])
        self._k = np.array([p.k_screen for p in par])
        self._cv = np.array([p.c_visc for p in par])
        self._w_half = np.array([p.w_half for p in par])
        self._n = np.array([p.n_hill for p in par])
        self.water_index = (self.names.index(self.water)
                            if self.water in self.names else None)

    # ---------------------------------------------------------- helpers
    def with_ions(self, **changes):
        """A copy with some species' parameters changed, e.g.
        ``model.with_ions(A=IonParams(300.0))``."""
        ions = dict(self.ions)
        ions.update(changes)
        return replace(self, ions=ions)

    def density(self, mass_frac):
        """Ideal-mixing density [kg/m3], ``mass_frac`` (..., species)."""
        w = np.asarray(mass_frac, dtype=float)
        return 1.0 / np.maximum((w / self.rho).sum(axis=-1), 1e-30)

    def molarity(self, mass_frac):
        """c [mol/L] of every species, (..., species)."""
        w = np.asarray(mass_frac, dtype=float)
        rho = self.density(w)[..., None]
        return w * rho / self.mw            # kg/m3 / (g/mol) = mol/L

    def dissociation(self, water_frac):
        """alpha of each ionic species, (..., ions)."""
        w = np.clip(np.asarray(water_frac, dtype=float), 0.0, 1.0)[..., None]
        wn = w ** self._n
        return wn / (wn + self._w_half ** self._n)

    # ---------------------------------------------------------- kappa
    def kappa_from_conc(self, conc, water_frac):
        """kappa at 25 C [S/m] from molarities [mol/L] and the water mass
        fraction, so a vessel's ``mole_conc`` can be used directly."""
        conc = np.asarray(conc, dtype=float)
        c = np.maximum(conc[..., self.ion_index], 0.0)
        alpha = self.dissociation(water_frac)
        free = alpha * c
        c_ion = free.sum(axis=-1, keepdims=True)
        lam = (self._lambda0 / (1.0 + self._k * np.sqrt(c_ion))
               * np.exp(-c_ion / self._cv))
        return self.background + 0.1 * (lam * free).sum(axis=-1)

    def kappa25(self, mass_frac):
        """Temperature-compensated conductivity [S/m] (what a transmitter
        reports), ``mass_frac`` (..., species)."""
        w = np.asarray(mass_frac, dtype=float)
        total = w.sum(axis=-1, keepdims=True)
        w = np.where(total > 0, w / np.where(total > 0, total, 1.0), 0.0)
        water = (w[..., self.water_index] if self.water_index is not None
                 else np.zeros(w.shape[:-1]))
        return self.kappa_from_conc(self.molarity(w), water)

    def raw(self, kappa25, temp):
        """The uncompensated reading at ``temp`` [K]."""
        return np.asarray(kappa25) * (1.0 + self.temp_coeff
                                      * (np.asarray(temp) - T_REF))

    def kappa(self, mass_frac, temp=T_REF):
        """(kappa_25, kappa_raw) [S/m]."""
        k25 = self.kappa25(mass_frac)
        return k25, self.raw(k25, temp)

    def pure(self, species):
        """kappa_25 of one pure species (a wash solvent's floor)."""
        w = np.zeros(len(self.names))
        w[self.names.index(species)] = 1.0
        return float(self.kappa25(w))

    # ---------------------------------------------------------- ambiguity
    def peak_concentration(self, alpha=1.0):
        """Free-ion concentration [mol/L] where kappa peaks, for a liquor
        whose ions are dissociated by ``alpha`` (single-ion mixture shape,
        the ions' parameters averaged)."""
        c = np.logspace(-3, np.log10(50.0), 4000)
        lam = (np.mean(self._lambda0) / (1 + np.mean(self._k) * np.sqrt(c))
               * np.exp(-c / np.mean(self._cv)))
        return float(c[np.argmax(lam * c)]) * alpha

    def ambiguous(self, mass_frac):
        """True where the liquor sits above the conductivity peak, so the
        same kappa also matches a more dilute liquor."""
        w = np.asarray(mass_frac, dtype=float)
        total = w.sum(axis=-1, keepdims=True)
        w = w / np.where(total > 0, total, 1.0)
        water = (w[..., self.water_index] if self.water_index is not None
                 else np.zeros(w.shape[:-1]))
        free = (self.dissociation(water)
                * self.molarity(w)[..., self.ion_index]).sum(axis=-1)
        return free > self.peak_concentration()

    def parameter_rows(self):
        """(species, parameter, value, unit, source) for reports."""
        rows = []
        for name, p in self.ions.items():
            for key, unit in (("lambda0", "S cm2/mol"),
                              ("k_screen", "(L/mol)^0.5"),
                              ("c_visc", "mol/L"), ("w_half", "-"),
                              ("n_hill", "-")):
                rows.append((name, key, getattr(p, key), unit, p.source))
        rows.append(("-", "background", self.background, "S/m", "assumed"))
        rows.append(("-", "temp_coeff", self.temp_coeff, "1/K", "assumed"))
        return rows

    @property
    def calibrated(self):
        return all(p.source == "measured" for p in self.ions.values())
