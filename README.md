# gongtu-v2

Python tools for first-angle engineering drawings. The M0 milestone defines
the coordinate convention, solution data contracts, and local environment check.

## Setup

From the repository root, use uv to install the package and development tools
with Python 3.12.

```powershell
uv sync --python 3.12 --extra dev
uv run gongtu check-env
uv run gongtu check-env --json
uv run pytest tests/unit
```

`check-env` checks Python, dependency imports, and the packaged viewer assets
locally. It returns exit code 1 if a check fails.

For workflows that call an OpenAI-compatible endpoint, copy `.env.example` to
`.env` and set the endpoint and API key. Shell environment variables override
the corresponding `.env` entries. The environment check runs without credentials.

The world axes are +X right, +Y back, and +Z up. Engineering view coordinates
increase to the right and up. See [coords.py](src/gongtu_v2/utils/coords.py)
for the projection, depth, and pixel transforms.

## Blind-100

Regenerate the local benchmark with `uv run python scripts/generate_blind_100.py`.
Route 1 uses the printed scale bar for physical distances. A scale label in
text or structured extraction needs a bar with two measurable ticks on the
page. Inverse distance problems without that evidence return `blocked_scale`.

## Final-17 offline grading

Place the exam assets in `data/eval/final_exam/` and the independent scorer in
`app/grading/`. From the repository root, rescore saved `solution.json` files
in the run's per-task directories.

```powershell
uv run gongtu eval --benchmark-root . --dataset-type final_exam --out outputs/final17 --score-only
```

The scorer writes `eval_report.json` and `summary.html` to the run directory.
For an external benchmark checkout, pass its path as `--benchmark-root` and
keep the run directory outside that checkout.
