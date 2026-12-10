# -*- coding: utf-8 -*-
"""``python -m eqdsk_gs_rebuild`` entry point."""
import sys

from .rebuild import main

if __name__ == "__main__":
    sys.exit(0 if main() is not None else 0)
