# -*- coding: utf-8 -*-
"""Package init for eqdsk_gs_rebuild.

Importing the package must not pull in gmsh: gmsh is a compiled extension that
initialises global state on import, and the profile/g-file helpers are useful
on their own (e.g. in a notebook that only wants to read a g-file).
"""
__version__ = "0.1.0"
