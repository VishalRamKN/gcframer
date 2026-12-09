# Contributing to gcframer

Thanks for helping. Bug reports, fixes, docs and new features are all welcome.

## Reporting a bug or asking for a feature

Open an [issue](https://github.com/VishalRamKN/gcframer/issues/new/choose) and pick a template. For a bug, the most useful thing is a small timeline (YAML or JSON) that shows it, plus the output of:

```bash
gcframer --version
ffmpeg -version | head -1
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader   # GPU problems only
```

Security problems go through a private report instead: see [SECURITY.md](SECURITY.md).

## Setting up

```bash
git clone https://github.com/VishalRamKN/gcframer && cd gcframer
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # add gpu if you have an NVIDIA GPU: ".[gpu,dev]"
python examples/make_demo_assets.py
pytest -q
```

You need `ffmpeg` 5.1 or newer on the PATH. The `gcframer lut` tests also need `".[ocio]"`.

## Tests

- **CPU and GPU give the same picture.** The CPU backend (numpy and OpenCV) is the reference. Every GPU kernel has a test that compares it with the CPU path. A change to how a frame looks needs the change on both backends and a test.
- **The GPU tests are skipped in CI**, because GitHub's runners have no NVIDIA GPU. If your change touches the CUDA kernels (`src/gcframer/kernels/*.cu`), `backends.py`, `encode.py` or anything else on the GPU path, run `pytest -q` on a machine with CUDA and say so in the pull request. If you have no GPU, say that too, and a maintainer will run them.
- **The Blender add-on** is tested inside Blender: `GCFRAMER_BLENDER=/path/to/blender pytest -q tests/test_blender_addon.py`. CI runs it on Blender 4.2, 4.5 and 5.3.
- Speed claims in the README are measured with `gcframer bench`. If a change makes something faster or slower, include the numbers, the GPU and the CPU.

## Pull requests

1. Fork the repository and make a branch from `main`.
2. Keep each pull request to one change. Small ones are reviewed faster.
3. Add or update tests, and update the docs in `docs/` if the timeline format, the command line or the add-on changes.
4. Add a line under an `## Unreleased` heading at the top of [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.
5. CI must pass: the test suite on Python 3.10, 3.12 and 3.15, and the add-on in Blender.

The version is set in `src/gcframer/__init__.py` and in `blender/blender_manifest.toml` (a test checks they match). Maintainers change it at release time, so leave it as it is.

## Licence of contributions

gcframer is MIT-licensed, and the Blender add-on in `blender/` is GPL-3.0-or-later, as all Blender add-ons must be. By contributing, you agree that your contribution is released under the licence of the part of the project it goes into.

## Conduct

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
