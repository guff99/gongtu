"""Build an offline visual comparison from a saved benchmark evaluation."""

import argparse
import base64
from collections import Counter, defaultdict
from html import escape
import json
import os
from pathlib import Path
import re
from urllib.parse import quote

import cv2
import numpy as np

from gongtu_v2.cli import DEFAULT_EXCLUDED_BENCHMARK_TASKS
from gongtu_v2.eval.routes import EXAM_ROUTES as _EXAM_ROUTES
from gongtu_v2.eval.scorer import validate_output_location


_VERIFIED = {"solved", "candidate_consistent"}
_SOLVER_STATUSES = (
    "solved", "candidate_consistent", "partial", "verification_failed",
    "calibration_conflict", "export_failed", "unsupported",
)
_GRADE_STATUSES = ("correct", "wrong", "pending", "unanswered")
_ROUTES = {"descriptive_geometry", "solid_orthographic"}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _optional_json(path):
    return _read_json(path) if path.is_file() else {}


def _text(value):
    return escape(str(value)) if value is not None else "—"


def _number(value, fmt=".2f"):
    return format(value, fmt) if isinstance(value, (int, float)) else "—"


def _catalog(root):
    preferred = root / "data" / "eval" / "final_exam" / "tasks.json"
    path = preferred if preferred.is_file() else min(root.rglob("tasks.json"), default=None)
    if path is None:
        raise FileNotFoundError(f"No tasks.json found under {root}")
    data = _read_json(path)
    tasks = data if isinstance(data, list) else data["tasks"]
    if any(not re.fullmatch(r"q[0-9]+", task["id"]) for task in tasks):
        raise ValueError("Benchmark task IDs must use the form qNN")
    return sorted(tasks, key=lambda task: int(task["id"][1:]))


def _image_uri(path, *, benchmark=False):
    try:
        data = path.read_bytes()
        if benchmark:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return None
            height, width = image.shape[:2]
            if width > 960:
                image = cv2.resize(image, (960, max(1, round(height * 960 / width))),
                                   interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84])
            if not ok:
                return None
            data = jpeg.tobytes()
        elif not data.startswith(b"\x89PNG\r\n\x1a\n"):
            return None
    except (OSError, cv2.error):
        return None
    mime = "jpeg" if benchmark else "png"
    return f"data:image/{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _zoom_image(uri, label):
    name = _text(label)
    return (f'<button class="zoom" type="button" aria-label="放大 {name}">'
            f'<img src="{uri}" alt="{name}" loading="lazy"></button>')


def _benchmark_image(root, path, label):
    if path:
        source = (root / path).resolve()
        if source.is_relative_to(root) and (uri := _image_uri(source, benchmark=True)):
            return _zoom_image(uri, label)
    return '<p class="placeholder">图像缺失或无法读取</p>'


def _href(target, report_dir):
    try:
        relative = Path(os.path.relpath(target, report_dir)).as_posix()
    except ValueError:  # Windows files on different drives cannot use a relative URL.
        return target.resolve().as_uri()
    return quote(relative, safe="/")


def _link(target, report_dir, *, label=None, new_tab=False):
    attributes = ' class="open" target="_blank" rel="noopener"' if new_tab else ""
    return f'<a{attributes} href="{_href(target, report_dir)}">{_text(label or target.name)}</a>'


def _badge(label, tone="neutral"):
    return f'<span class="badge {tone}">{_text(label)}</span>'


def _grader_items(report):
    by_task = defaultdict(list)
    for group in ("scored_47", "prerequisite_1"):
        for item in (report.get(group) or {}).get("items", []):
            by_task[item["task_id"]].append(item)
    for task_id, task in (report.get("tasks") or {}).items():
        if "items" in task:
            by_task[task_id] = task["items"]
    return by_task


def _metrics(validation):
    per_view = (validation.get("chamfer") or {}).get("per_view") or {}
    if per_view:
        round_id = _text(validation.get("best_round"))
        rows, highlights = [], []
        for view, metrics in per_view.items():
            recall = _number(metrics.get("recall_coverage"), ".1%")
            precision = _number(metrics.get("precision_coverage"), ".1%")
            rp90 = _number(metrics.get("recall_p90_px"))
            pp90 = _number(metrics.get("precision_p90_px"))
            tolerance = _number(metrics.get("tau_px"))
            outcome = "通过" if metrics.get("passed") is True else "未通过" if metrics.get("passed") is False else "—"
            highlights.append(f"{_text(view)} R {recall} / P {precision} / P90 {rp90}/{pp90} px")
            rows.append(f"<tr><th scope=\"row\">{_text(view)}</th><td>{recall}</td><td>{precision}</td>"
                        f"<td>{rp90}</td><td>{pp90}</td><td>{tolerance}</td><td>{outcome}</td></tr>")
        table = ('<div class="table-scroll"><table><thead><tr><th>视图</th><th>召回率</th><th>精确率</th>'
                 '<th>召回 P90 (px)</th><th>精确 P90 (px)</th><th>容差 (px)</th><th>核验</th>'
                 f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
        return f'Chamfer · 第 {round_id} 轮 · {" ｜ ".join(highlights)}', table
    snap = validation.get("snap_summary") or validation.get("anchor_snap")
    if snap:
        return (f'锚点吸附 {_text(snap.get("snapped"))}/{_text(snap.get("total"))} · '
                f'未确认 {_text(snap.get("unconfirmed"))} · '
                f'最大偏移 {_number(snap.get("max_snap_delta_px"))} px'), ""
    return "", ""


def _json_block(value):
    return f'<pre>{_text(json.dumps(value, indent=2, ensure_ascii=False))}</pre>'


def _round_details(history):
    rounds = []
    for entry in history:
        status = entry.get("status") or entry.get("sandbox_status")
        label = f'第 {_text(entry.get("round"))} 轮 · {_text(status)}'
        metadata = [f'得分 {_number(entry.get("score"))}']
        if entry.get("stage"):
            metadata.append(_text(entry["stage"]))
        if entry.get("sandbox_elapsed_s") is not None:
            metadata.append(f'沙箱 {_number(entry["sandbox_elapsed_s"])} s')
        plan = entry.get("refinement_plan")
        plan_html = f"<h5>refinement_plan</h5>{_json_block(plan)}" if plan is not None else ""
        reason = f'<p>{_text(entry["reason"])}</p>' if entry.get("reason") else ""
        rounds.append(f'<li><strong>{label}</strong> · {" · ".join(metadata)}{reason}{plan_html}</li>')
    return f'<h4>迭代记录</h4><ol>{"".join(rounds)}</ol>' if rounds else ""


def _grader_details(items):
    entries = []
    for item in items:
        candidates = []
        for grade in item.get("candidates") or [item]:
            details = {key: grade[key] for key in ("matched", "missing", "extra", "type_errors") if key in grade}
            reason = f' · {_text(grade["reason"])}' if grade.get("reason") else ""
            candidates.append(f'<p>{_text(grade.get("status"))}{reason}</p>{_json_block(details) if details else ""}')
        entries.append(f'<li><strong>{_text(item.get("subtask_id"))}</strong>{"".join(candidates)}</li>')
    return f'<h4>子题评分明细</h4><ul>{"".join(entries)}</ul>' if entries else ""


def _artifact_details(paths, report_dir):
    links = " ".join(_link(path, report_dir) for path in paths if path.is_file())
    return f'<h4>评测文件</h4><div class="links">{links}</div>' if links else ""


def _selected_overlay(folder, validation):
    value = validation.get("selected_overlay_path")
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    for candidate in (folder / path, path):
        try:
            resolved = candidate.resolve()
            if resolved.is_relative_to(folder.resolve()) and resolved.is_file():
                return resolved
        except (OSError, ValueError):
            continue
    return None


def _model_output(folder, report_dir, overlays, status, reason, lesson, comparisons):
    for path in overlays:
        if overlay := _image_uri(path):
            round_number = re.fullmatch(r"overlay_round_(\d+)", path.stem)
            label = f"第 {round_number[1]} 轮诊断叠图" if round_number else "选中候选叠图"
            result = _zoom_image(overlay, label)
            break
    else:
        result = None
    if result is None and lesson:
        result = (f'<iframe src="{_href(lesson, report_dir)}" title="{folder.name} 交互课程" '
                  'loading="lazy"></iframe>')
    elif result is None:
        result = f'<div class="placeholder"><strong>{_text(status)}</strong><p>{_text(reason)}</p></div>'
    thumbs = [_zoom_image(uri, path.stem) for path in comparisons if (uri := _image_uri(path))]
    if thumbs:
        result += f'<div class="thumbnails">{"".join(thumbs)}</div>'
    if lesson:
        result += _link(lesson, report_dir, label="打开交互课程 ↗", new_tab=True)
    return result


def _task_card(task, solution, run, items, folder, root, report_dir):
    task_id = task["id"]
    title = task.get("title_summary") or task_id
    route = solution.get("route") or run.get("route")
    family_route = run.get("expected_route") or task.get("route")
    if family_route is None:
        family_route = route if route in _ROUTES else _EXAM_ROUTES.get(task_id, route)
    status = solution.get("status") or run.get("status") or "not_run"
    state = "verified" if status in _VERIFIED else "missing" if status == "not_run" else "failed"
    reason = (solution.get("reason") or run.get("reason")
              or "\n".join(solution.get("diagnostics") or [])
              or ("此题没有评测结果" if state == "missing" else "没有可预览的输出文件"))
    validation = solution.get("validation") or {}
    highlights, metrics_table = _metrics(validation)
    overlays = sorted(folder.glob("overlay_round_*.png"))
    best_round = validation.get("best_round")
    fallback = folder / f"overlay_round_{best_round}.png" if type(best_round) is int else None
    selected = _selected_overlay(folder, validation)
    previews = list(dict.fromkeys(path for path in (selected, fallback, *reversed(overlays)) if path is not None))
    comparisons = sorted(folder.glob("comparison_round_*.png"))
    lessons = [path for path in [folder / "lesson.html", *sorted(folder.glob("lesson_*.html"))] if path.is_file()]
    model = _model_output(folder, report_dir, previews, status, reason,
                          lessons[0] if lessons else None, comparisons)
    badge = _badge("未运行" if state == "missing" else status, state)
    grade_tones = {"correct": "verified", "wrong": "failed", "pending": "pending"}
    grades = " ".join(_badge(f'{item.get("subtask_id", "—")} · {item.get("status", "—")}',
                            grade_tones.get(item.get("status"), "neutral")) for item in items)
    problem = _benchmark_image(root, task.get("problem_path"), f"{task_id} 题目原图")
    answer = _benchmark_image(root, task.get("answer_path"), f"{task_id} 测试集参考答案图")
    details = (
        _round_details(validation.get("refinement_history") or solution.get("refinement_history") or [])
        + (f"<h4>逐视图 Chamfer</h4>{metrics_table}" if metrics_table else "")
        + _grader_details(items)
        + _artifact_details([folder / "solution.json", *lessons, folder / "model.step",
                             *dict.fromkeys(path for path in (selected, *overlays) if path is not None),
                             *comparisons], report_dir)
    )
    detail_html = f'<details><summary>评测明细与文件</summary>{details}</details>' if details else ""
    metrics_html = f'<p class="metrics">{highlights}</p>' if highlights else ""
    card = f"""
<article id="{task_id}" data-state="{state}" data-route="{_text(family_route)}">
  <header class="task-header">
    <div><h2><span>{task_id}</span> <span class="task-title">{_text(title)}</span></h2>
      <p>{_text(task.get("family"))} · 路由 {_text(route or family_route)}</p></div>{badge}
  </header>
  <div class="grades">{grades}</div>{metrics_html}
  <div class="comparison">
    <section><h3>题目原图</h3>{problem}</section>
    <section><h3>模型输出结果</h3>{model}</section>
    <section><h3>测试集参考答案图</h3>{answer}</section>
  </div>
  {detail_html}
</article>"""
    return status, card


def _score_summary(label, group, statuses):
    if not group or not group.get("required_subtasks", group.get("statuses")):
        return f"<p><strong>{label}</strong> · 暂无评分</p>"
    counts = group.get("statuses") or Counter(item.get("status") for item in group.get("items", []))
    items = dict.fromkeys((*statuses, *counts))
    return f'<p><strong>{label}</strong> {" ".join(_badge(f"{name} · {counts.get(name, 0)}") for name in items)}</p>'


def build_eval_summary_html(
    eval_dir: str | Path,
    benchmark_root: str | Path,
    out_path: str | Path | None = None,
    *,
    title: str = "Gongtu v2 — 评测对比报告",
) -> Path:
    """Write the report and return its path. All drawing images are embedded."""
    evaluation, root = Path(eval_dir).resolve(), Path(benchmark_root).resolve()
    target = Path(out_path) if out_path is not None else Path(eval_dir) / "summary.html"
    validate_output_location(root, target.resolve(), label="Summary")
    report = _optional_json(evaluation / "eval_report.json")
    grader = _grader_items(report)
    runs = report.get("task_statuses") or {}
    cards, counts, excluded = [], Counter(), []
    report_dir = target.resolve().parent
    for task in _catalog(root):
        task_id = task["id"]
        folder = evaluation / task_id
        solution_path = folder / "solution.json"
        if task_id in report.get("excluded_tasks", ()) or (
            task_id in DEFAULT_EXCLUDED_BENCHMARK_TASKS and task_id not in runs and not solution_path.is_file()
        ):
            excluded.append(task_id)
            continue
        status, card = _task_card(task, _optional_json(solution_path), runs.get(task_id, {}),
                                  grader.get(task_id, []), folder, root, report_dir)
        cards.append(card)
        counts[status] += 1

    total = len(cards)
    evaluated = total - counts["not_run"]
    other = evaluated - sum(counts[status] for status in _SOLVER_STATUSES)
    statuses = " ".join(_badge(f"{status} · {counts[status]}") for status in _SOLVER_STATUSES)
    statuses += f' {_badge(f"其他 · {other}")} {_badge(f"未运行 · {total - evaluated}")}'
    scored = _score_summary("评分", report.get("scored_47"), _GRADE_STATUSES)
    exclusion_note = f'<p>{_text(", ".join(excluded))} 已排除（题目原图不完整）</p>' if excluded else ""
    prerequisite = _score_summary("前置条件", report.get("prerequisite_1"), ())
    latency = (f'P50 {_number(report.get("latency_p50_s"))} s · '
               f'P90 {_number(report.get("latency_p90_s"))} s')
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_text(title)}</title>
<style>{_CSS}</style>
</head>
<body><main>
<header class="overview">
  <h1>{_text(title)}</h1>
  <div class="kpis">
    <p><strong>{total}</strong> 道题 · 已运行 {evaluated} 道</p>
    <p><strong>耗时</strong> {latency}</p>
  </div>
  <div class="statuses">{statuses}</div>
  {exclusion_note}
  {scored}{prerequisite}
</header>
<div class="filters" role="group" aria-label="评测题目筛选">
  <button type="button" data-filter="all" aria-pressed="true">全部</button>
  <button type="button" data-filter="verified" aria-pressed="false">已通过核验</button>
  <button type="button" data-filter="failed" aria-pressed="false">未通过/失败</button>
  <button type="button" data-filter="descriptive_geometry" aria-pressed="false">画法几何</button>
  <button type="button" data-filter="solid_orthographic" aria-pressed="false">立体三视图</button>
  <input type="search" aria-label="按题号或标题搜索" placeholder="搜索题号或标题">
  <span id="result-count" role="status">{total} / {total} 题</span>
</div>
<p id="empty" hidden>没有符合筛选条件的题目。</p>
{"".join(cards)}
</main>
<dialog id="lightbox" aria-label="放大图像">
  <button type="button" aria-label="关闭放大图像" autofocus>关闭 ×</button>
  <img alt="">
</dialog>
<script>{_JS}</script>
</body></html>
"""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


_CSS = """
:root { color-scheme: light; font-family: "Source Sans 3", "Microsoft YaHei", system-ui, sans-serif;
  color: #142235; background: #edf2f7; --border: #d6dfeb; --blue: #124b85; --muted: #4b5d72; }
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body { margin: 0; }
main { width: min(100% - 2rem, 1540px); margin: 1rem auto 3rem; }
h1, h2, h3 { margin: 0; }
h1 { font-size: clamp(1.5rem, 4vw, 2.4rem); }
p { margin: .6rem 0; }
.overview { background: #132b47; border-radius: .9rem; color: #fff; padding: clamp(1rem, 3vw, 2rem); }
.overview .badge { background: #294866; color: #f3f8ff; }
.kpis, .statuses, .grades, .filters, .links { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem; }
.kpis { gap: 1.4rem; margin: .4rem 0 .7rem; }
.kpis strong { font-size: 1.2rem; }
.badge { display: inline-block; border-radius: .35rem; background: #e8eff6; padding: .18rem .45rem;
  color: #30485f; font-size: .83rem; white-space: nowrap; }
.badge.verified { background: #d9f3e7; color: #126145; }
.badge.failed { background: #fce6e2; color: #9a2a1a; }
.badge.pending { background: #fff2cc; color: #6c4b0c; }
.filters { margin: 1rem 0; gap: .5rem; }
button, input, iframe { font: inherit; }
.filters button, .filters input { background: #fff; color: inherit; padding: .46rem .7rem;
  border: 1px solid var(--border); border-radius: .4rem; }
.filters button { cursor: pointer; }
.filters button[aria-pressed="true"], a.open { background: var(--blue); color: #fff; border-color: var(--blue); }
#result-count { color: var(--muted); }
article { margin-top: 1rem; background: #fff; border: 1px solid var(--border); border-radius: .8rem; padding: 1rem; }
.task-header { display: flex; align-items: flex-start; justify-content: space-between; gap: .75rem; }
.task-header h2 { font-size: 1.18rem; }
.task-header h2 > span:first-child { color: var(--blue); margin-right: .25rem; }
.task-header p, .metrics { color: var(--muted); font-size: .92rem; overflow-wrap: anywhere; }
.comparison { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .75rem; margin: .8rem 0; }
.comparison section { border: 1px solid var(--border); border-radius: .55rem; background: #f5f8fc;
  padding: .6rem; min-width: 0; }
.comparison h3 { font-size: .94rem; margin-bottom: .55rem; }
.zoom { display: block; width: 100%; border: 1px solid var(--border); border-radius: .35rem;
  background: #fff; padding: 0; overflow: hidden; cursor: zoom-in; }
.zoom img { display: block; width: 100%; height: auto; }
.thumbnails { display: flex; gap: .5rem; flex-wrap: wrap; margin-top: .65rem; }
.thumbnails .zoom { width: 5rem; }
.thumbnails img { height: 3rem; object-fit: contain; }
a { color: var(--blue); overflow-wrap: anywhere; }
a.open { display: inline-block; margin-top: .65rem; padding: .42rem .65rem; border-radius: .4rem; text-decoration: none; }
iframe { display: block; border: 1px solid var(--border); border-radius: .35rem; width: 100%; height: 420px; background: #fff; }
.placeholder { background: #e8eff6; border-radius: .35rem; margin: 0; padding: 1rem; color: #30485f; overflow-wrap: anywhere; }
.placeholder p { white-space: pre-wrap; }
details { border-top: 1px solid var(--border); padding-top: .7rem; }
summary { cursor: pointer; color: var(--blue); font-weight: 600; }
details h4 { margin: .9rem 0 .45rem; }
details h5, details li p { margin: .35rem 0; }
pre { margin: .4rem 0; background: #edf2f7; padding: .65rem; white-space: pre-wrap; overflow-wrap: anywhere; }
.links { gap: .45rem 1rem; }
.table-scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; text-align: left; font-size: .9rem; }
td, th { border-bottom: 1px solid var(--border); padding: .4rem; }
#lightbox { border: 0; padding: 1rem; color: #fff; background: #111923; text-align: center;
  width: 100vw; height: 100vh; max-width: none; max-height: none; }
#lightbox[open] { display: grid; place-items: center; }
#lightbox button { position: absolute; top: .8rem; right: .9rem; border-radius: .35rem; padding: .4rem .65rem; cursor: pointer; }
#lightbox img { max-width: 100%; max-height: calc(100vh - 5rem); object-fit: contain; cursor: zoom-out; }
@media (max-width: 760px) { .comparison { grid-template-columns: 1fr; } }
"""

_JS = """
const filters = [...document.querySelectorAll('[data-filter]')];
const cards = [...document.querySelectorAll('article')];
const search = document.querySelector('input[type="search"]');
let filter = 'all';
function updateCards() {
  let visible = 0;
  const query = search.value.trim().toLocaleLowerCase();
  for (const card of cards) {
    const matchesFilter = ['all', card.dataset.state, card.dataset.route].includes(filter);
    const matchesText = (card.id + ' ' + card.querySelector('.task-title').textContent)
      .toLocaleLowerCase().includes(query);
    card.hidden = !(matchesFilter && matchesText);
    if (!card.hidden) visible++;
  }
  document.querySelector('#result-count').textContent = visible + ' / ' + cards.length + ' 题';
  document.querySelector('#empty').hidden = visible !== 0;
}
for (const button of filters) {
  button.addEventListener('click', () => {
    filter = button.dataset.filter;
    for (const item of filters) item.setAttribute('aria-pressed', String(item === button));
    updateCards();
  });
}
search.addEventListener('input', updateCards);
const lightbox = document.querySelector('#lightbox');
const enlarged = lightbox.querySelector('img');
document.addEventListener('click', event => {
  const trigger = event.target.closest('.zoom');
  if (!trigger) return;
  const image = trigger.querySelector('img');
  enlarged.src = image.src;
  enlarged.alt = image.alt;
  lightbox.showModal();
});
lightbox.addEventListener('click', () => lightbox.close());
lightbox.addEventListener('close', () => enlarged.removeAttribute('src'));
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    print(build_eval_summary_html(args.eval_dir, args.benchmark_root, args.out))


if __name__ == "__main__":
    main()
