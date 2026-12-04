"""Aggregate saved ablation reports into separate Route 1 and Route 2 tables."""

from math import isfinite
from pathlib import Path

from gongtu_v2.eval.scorer import DESCRIPTIVE, SOLID, local_file, read_json


COMMON_TIERS = ("tier0", "tier1", "tier2")
TIERS = (*COMMON_TIERS, "tier3a", "tier3b", "tier4", "tier4_n4")
TIER_LABELS = {
    "tier0": "Tier 0", "tier1": "Tier 1", "tier2": "Tier 2",
    "tier3a": "Tier 3a (N=1)", "tier3b": "Tier 3b (N=4)",
    "tier4": "Tier 4 (N=1)", "tier4_n4": "Tier 4 (N=4)",
}
_COLUMNS = ("Tier", "Tasks", "Pass rate", "Clean", "Scan-degraded", "Mean score", "Route accuracy",
            "P50 (s)", "P90 (s)", "Avg. tokens", "Marginal USD/task", "Theoretical USD/task")
_LATEX_COLUMNS = (
    "Tier", "Tasks", "Pass rate", "Clean", r"\shortstack{Scan\\degraded}", r"\shortstack{Mean\\score}",
    r"\shortstack{Route\\accuracy}", "P50 (s)", "P90 (s)", r"\shortstack{Avg.\\tokens}",
    r"\shortstack{Marginal\\USD/task}", r"\shortstack{Theoretical\\USD/task}",
)
_LATEX_ESCAPES = str.maketrans({"%": r"\%", "$": r"\$", "&": r"\&", "_": r"\_", "#": r"\#"})


def _format(value, spec, prefix=""):
    return prefix + format(value, spec) if value is not None else "n/a"


def _table_row(tier, route_metrics, modelscope, rental_rate, cloud_rate):
    metrics = route_metrics or {}
    scans = metrics.get("by_scan", {})
    latency = metrics.get("mean_elapsed_s")
    tokens = metrics.get("avg_tokens")
    if modelscope:
        marginal = 0. if metrics.get("total") else None
        theoretical = latency * rental_rate / 3600 if latency is not None and rental_rate is not None else None
    else:
        marginal = tokens * cloud_rate / 1_000_000 if tokens is not None and cloud_rate is not None else None
        theoretical = marginal
    return (
        TIER_LABELS[tier], _format(metrics.get("total"), "d"),
        _format(metrics.get("pass_rate"), ".1%"),
        _format(scans.get("clean", {}).get("pass_rate"), ".1%"),
        _format(scans.get("scan_degraded", {}).get("pass_rate"), ".1%"),
        _format(metrics.get("mean_score"), ".1%"),
        _format(metrics.get("route_accuracy"), ".1%"),
        _format(metrics.get("latency_p50_s"), ".2f"), _format(metrics.get("latency_p90_s"), ".2f"),
        _format(tokens, ".1f"), _format(marginal, ".4f", "$"), _format(theoretical, ".4f", "$"),
    )


def _markdown(title, rows, note):
    def line(row):
        return "| " + " | ".join(row) + " |"

    return "\n".join([f"# {title}", "", line(_COLUMNS), line(["---", *["---:"] * (len(_COLUMNS) - 1)]),
                      *(line(row) for row in rows), "", note, ""])


def _latex(title, rows, note):
    def line(row):
        return " & ".join(cell.translate(_LATEX_ESCAPES) for cell in row) + r" \\"

    columns = "l" + "r" * (len(_COLUMNS) - 1)
    return "\n".join([
        r"\begin{table*}", r"\centering", rf"\caption{{{title}}}", r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}", rf"\begin{{tabular}}{{{columns}}}",
        r"\hline", " & ".join(_LATEX_COLUMNS) + r" \\", r"\hline",
        *(line(row) for row in rows), r"\hline", r"\end{tabular}",
        r"\par\footnotesize " + note.translate(_LATEX_ESCAPES), r"\end{table*}", "",
    ])


def aggregate_ablation(tier_dirs, out_dir, *, modelscope_tiers=(), rental_usd_per_hour=None,
                       cloud_usd_per_million_tokens=None):
    """Write Route 1 and Route 2 Markdown and LaTeX tables from scored runs."""
    if unknown := (set(tier_dirs) | set(modelscope_tiers)) - set(TIERS):
        raise ValueError(f"Unknown ablation tiers: {', '.join(sorted(unknown))}")
    for rate in (rental_usd_per_hour, cloud_usd_per_million_tokens):
        if rate is not None and (not isfinite(rate) or rate < 0):
            raise ValueError("Cost rates must be finite and nonnegative")
    reports = {tier: read_json(Path(path) / "eval_report.json") for tier, path in tier_dirs.items()}
    output = Path(out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    note = ("ModelScope marginal cost assumes a free quota. Rental equivalent uses observed mean wall time "
            "and the supplied hourly rate. Cloud cost applies the supplied blended token rate. n/a indicates missing data.")
    for name, title, route, tiers in (
        ("route1", "Route 1 — Descriptive geometry", DESCRIPTIVE, COMMON_TIERS),
        ("route2", "Route 2 — Solid orthographic projection", SOLID,
         TIERS if "tier4_n4" in reports else TIERS[:-1]),
    ):
        rows = [_table_row(tier, reports.get(tier, {}).get("by_route", {}).get(route), tier in modelscope_tiers,
                           rental_usd_per_hour, cloud_usd_per_million_tokens) for tier in tiers]
        paths = {"markdown": output / f"{name}.md", "latex": output / f"{name}.tex"}
        local_file(paths["markdown"]).write_text(_markdown(title, rows, note), encoding="utf-8")
        local_file(paths["latex"]).write_text(_latex(title.replace("—", "--"), rows, note), encoding="utf-8")
        results[name] = paths
    return results
