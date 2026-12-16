"""Compatibility import: keep one module so legacy node patches still work."""

import sys

from .legacy import graph

sys.modules[__name__] = graph
