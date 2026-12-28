# -*- coding: utf-8 -*-
"""Compatibility shim: this module now lives in ``dissolver/``.

Scripts outside this tree put the CustomUnitOps root on sys.path and import
it by name; this keeps that working. It rebinds itself to the real module,
so both import paths give the very same object and a class is never built
twice -- a copy would break isinstance and issubclass across the two.
"""
import sys as _sys

from dissolver import continuous_dissolver as _module

_sys.modules[__name__] = _module
