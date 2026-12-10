# Contributing

Thanks for looking. This is research code with a small maintainer budget, so the most useful
contributions are **bug reports that name the broken link** and **a g-file you can legally share**.

## Before you open a PR

```bash
python tests/run_all.py --reference /path/to/your/gfile
```

`SKIP` is not `PASS`. A PR that leaves a rung skipping needs a sentence in the description
explaining why that rung cannot run in your environment.

If you change a physics convention, two rules:

1. **Keep the `file:line` reference.** Every convention in this code cites the JOREK source
   that pins it. A convention without a citation is not reviewable and is the exact failure
   mode this repository exists to avoid.
2. **Add or extend a rung.** A convention change that no rung exercises will regress silently
   six months later.

## Reporting a physics disagreement

Include:

* the g-file properties from [README → The reference case](README.md#the-reference-case)
  (grid, `R_axis`, `Ip`, `B_T`, topology);
* the command line, verbatim;
* `rebuild.json` from the run (it is machine-readable and contains every intermediate number);
* what you expected and on what basis (a paper, another code, an analytic case).

## Style

* Python 3.10+, no type-stub gymnastics, docstrings over annotations.
* `numpy`/`scipy` only in the library; `gmsh` and `scikit-fem` may be imported lazily where
  a code path does not need them (`__init__.py` documents why).
* Comments explain *why a line exists*, not what it does. Several comments in this code
  encode a wrong answer that was fixed once; do not "tidy" them away.
* Never commit a solved equilibrium or a run directory — `.gitignore` is explicit about it.

## AI-assisted contributions

Disclose it. Say which assistant, and which part of the change it produced. The maintainer
reviews AI-written code the same way as human-written code, but the provenance is part of
the record (see [README → Acknowledgements](README.md#acknowledgements)).

## Licensing

By contributing you agree that your contribution is licensed under the MIT licence of this
repository. Do not paste code you cannot relicense — in particular, the `gmsh` SDK is GPL
and must not be vendored into this package.
