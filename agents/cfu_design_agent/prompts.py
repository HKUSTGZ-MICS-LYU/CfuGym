"""Compatibility import for the legacy solver's prompt library."""

import sys

from .legacy import prompts

sys.modules[__name__] = prompts
