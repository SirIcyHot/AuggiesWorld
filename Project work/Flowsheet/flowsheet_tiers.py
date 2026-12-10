"""Import a flowsheet script from another tier/mode folder.

The flowsheets live in ``Flowsheet/<tier>/<mode>/`` (tier ``full``, ``med``
or ``lite``; mode ``Coupled`` or ``Sequential``), and the main script in each
folder is called ``Flowsheet.py``. A plain ``import Flowsheet`` would find
whichever folder comes first on ``sys.path`` (often the importer's own), so
scripts that build on another tier load it by folder instead::

    sys.path.insert(0, str(HERE.parents[1]))      # Project work/Flowsheet
    from flowsheet_tiers import load
    base = load("full", "Coupled")                 # full/Coupled/Flowsheet.py
    from Flowsheet_full_coupled import SOLVER_OPTIONS

Each module is registered once in ``sys.modules`` under
``<name>_<tier>_<mode>`` (``Flowsheet_full_coupled``,
``Flowsheet_direct_full_coupled``, ...), so every importer shares one copy and
``from <that name> import ...`` works after ``load``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent          # Project work/Flowsheet


def module_name(tier: str, mode: str, name: str = "Flowsheet") -> str:
    return f"{name}_{tier}_{mode.lower()}"


def load(tier: str, mode: str, name: str = "Flowsheet") -> ModuleType:
    """Import ``Flowsheet/<tier>/<mode>/<name>.py`` (once) and return it."""
    key = module_name(tier, mode, name)
    if key in sys.modules:
        return sys.modules[key]
    path = ROOT / tier / mode / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[key]
        raise
    return module
