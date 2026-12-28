"""A local UI for the flowsheets in ``Project work/Flowsheet``.

See ``PLAN.md`` next to this file. The package is import-safe: nothing here
imports PharmaPy or a flowsheet at import time, so the server and the
exporters can be loaded (and tested) without an activated environment. The
pieces that do solve live in ``runner.py``, which runs as its own process.
"""
