# -*- coding: utf-8 -*-
"""Make every unit op's folder importable by bare module name.

The modules here import each other by plain name (``from continuous_filter
import SlurryFlow``), and the tests import the unit they cover the same
way. One folder per unit op would break that, so each folder goes on
sys.path before collection starts.

The CustomUnitOps root is deliberately *not* added. Its shim modules
(continuous_filter.py and friends) exist only for scripts outside this tree
that put the root on sys.path themselves. Leaving the root off here keeps
pytest on the real modules, so a class can never be built twice under two
names -- which would quietly break every isinstance and issubclass check.
"""

import os
import sys

UNITS = ('nutsche', 'carousel', 'belt_filter', 'dissolver', 'wash',
         'shared', 'cross')

_here = os.path.dirname(os.path.abspath(__file__))

for _name in UNITS:
    _path = os.path.join(_here, _name)
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)
