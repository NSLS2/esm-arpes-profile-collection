# esm_arpes_tools [![CI](https://github.com/NSLS2/esm-arpes-profile-collection/actions/workflows/ci.yml/badge.svg)](https://github.com/NSLS2/esm-arpes-profile-collection/actions/workflows/ci.yml) [![Docs](https://github.com/NSLS2/esm-arpes-profile-collection/actions/workflows/docs.yml/badge.svg)](https://nsls2.github.io/esm-arpes-profile-collection/)

Tools for the NSLS-II ESM ARPES endstation.

**Documentation:** <https://nsls2.github.io/esm-arpes-profile-collection/>

## Repository layout

| Path | Contents |
| --- | --- |
| `src/esm_arpes_tools/devices/` | ophyd-async devices |
| `src/esm_arpes_tools/plans/` | Bluesky plans |
| `src/esm_arpes_tools/utils.py` | Shared helpers used by devices and plans |
| `src/esm_arpes_tools/profiles/` | Sample Bluesky profiles (e.g. `collection.py`, not in production use) |
| `startup/` | Current beamline IPython profile (root `pixi.toml`) |
| `tests/` | Existing startup profile tests |
| `package_tests/` | Tools package tests |
| `docs/` | Sphinx documentation sources (Markdown) |

## Getting started

The environment is managed with [pixi](https://pixi.sh). Install it and clone the
repository:

```bash
git clone https://github.com/NSLS2/esm-arpes-profile-collection.git
cd esm-arpes-profile-collection
```

A single Pixi workspace (`pixi.toml`, `pixi.lock`) at the repository root covers both
the current beamline profile and the `esm_arpes_tools` package. Run every command from
the repository root; list tasks with `pixi task list`.

### Current beamline profile

The profile in use at the beamline is the `startup/` profile:

```bash
pixi run start               # IPython session with the startup/ profile
pixi run -e qs qs-backend    # RE Manager using the startup/ profile
pixi run -e qs qs-server     # HTTP server on localhost:60610
pixi run tests               # Tests for the startup/ profile
```

### Sample collection profile (not in production use)

`src/esm_arpes_tools/profiles/collection.py` is the sample profile from the template.
It is not the active beamline profile. Try it with simulated devices and metadata:

```bash
BEAMLINE_ACRONYM=TST BS_PROFILE=collection pixi run --frozen start-sample --mock
```

The profile reads the beamline acronym from `ENDSTATION_ACRONYM` or
`BEAMLINE_ACRONYM`; set one in the `start-sample` task's `env` table in the root
`pixi.toml`.

## Development

Development tasks run from the repository root. Away from the beamline, use
`--frozen` (for example, `pixi run --frozen -e dev tests`) to install from the
committed lock without resolving the terminal environment's local `bsstudio`
checkout. Updating the lock requires that checkout at `/home2/xf21id1/git/bsstudio`.

| Task | Description |
| --- | --- |
| `pixi run -e dev tests` | Run the package unit tests with coverage |
| `pixi run lint` | Run all pre-commit checks |
| `pixi run docs` | Build the HTML docs into `docs/_build/html` |
| `pixi run docs-live` | Serve the docs with live reload |
| `pixi run update-template` | Update from the Copier template |

### Documentation

Sources live in `docs/` (Markdown, with `docs/index.md` as the entry point) and follow
the [N2SN Docs](https://github.com/NSLS2/n2sndocs) conventions.

The docs are built with Sphinx and published to GitHub Pages by the `Docs` workflow on
every push to `main`; set the repository's Pages source to "GitHub Actions". Pull
requests build the docs (warnings are errors) and upload the result as a
`github-pages` artifact for inspection.

## License

BSD-3-Clause, see [LICENSE](LICENSE).
