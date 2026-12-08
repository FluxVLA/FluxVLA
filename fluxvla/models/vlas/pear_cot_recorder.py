# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Per-episode CoT + rollout video recorder and HTML gallery for PEAR evals.

Writes structured JSON + Markdown reasoning transcripts for every episode,
symlinks successful videos into ``<run_dir>/success_videos/``, and atomically
rebuilds ``<run_dir>/pear_eval_viewer.html`` so multi-rank ``torchrun``
evaluations produce one unified dashboard pairing LIBERO success rates,
rollout ``.mp4`` videos, and turn-by-turn ``<think>`` Chain-of-Thought traces.
"""

from __future__ import annotations
import html
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = [
    'PearTurnTrace',
    'write_pear_episode_artifacts',
    'rebuild_pear_eval_gallery',
]


@dataclass
class PearTurnTrace:
    """One closed-loop VLM reasoning turn inside an episode."""

    turn_index: int
    sim_step_start: int
    state: Dict[str, Dict[str, float]]
    reasoning: str
    answer: str
    action: Dict[str, Dict[str, float]]
    latency_seconds: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    sim_steps_executed: int = 0
    controller_outcome: str = 'in_progress'


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp.{os.getpid()}')
    with tmp.open('w', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r'[^a-z0-9]+', '_', str(text).lower()).strip('_')
    return (slug[:max_len].rstrip('_') or 'episode')


def _relpath_posix(target: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(target, base)).as_posix()
    except ValueError:
        return target.as_posix()


def _link_success_video(
    video_file: Path,
    run_root: Path,
    *,
    task_id: int,
    trial_id: int,
    task_description: str,
) -> Optional[str]:
    if not video_file.is_file():
        return None
    success_dir = run_root / 'success_videos'
    success_dir.mkdir(parents=True, exist_ok=True)
    dest_name = (f'task{int(task_id):02d}_trial{int(trial_id):02d}--'
                 f'{_slugify(task_description)}{video_file.suffix or ".mp4"}')
    dest = success_dir / dest_name
    tmp = success_dir / f'.{dest_name}.tmp.{os.getpid()}'
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    rel_src = os.path.relpath(video_file, success_dir)
    try:
        os.symlink(rel_src, tmp)
        os.replace(tmp, dest)
    except OSError:
        if tmp.exists():
            tmp.unlink()
        try:
            os.link(video_file, tmp)
            os.replace(tmp, dest)
        except OSError:
            shutil.copy2(video_file, dest)
    return _relpath_posix(dest, run_root)


def _render_episode_markdown(record: Mapping[str, Any]) -> str:
    status = 'SUCCESS' if record['success'] else 'FAILURE'
    lines = [
        f"# Episode task{record['task_id']:02d}_trial{record['trial_id']:02d}"
        f' [{status}]',
        '',
        f"- **Suite**: `{record['task_suite_name']}`",
        f"- **Task ({record['task_id']})**: {record['task_description']}",
        f"- **Prompt Instruction**: {record['prompt_instruction']}",
        f"- **Model**: `{record['model']}`",
        f"- **Success**: `{record['success']}`",
        f"- **Sim Steps**: `{record['steps']}`",
        f"- **VLM Turns**: `{record['num_turns']}`",
        f"- **Duration**: `{record['duration_seconds']:.2f}s` "
        f"(VLM `{record['total_latency_seconds']:.2f}s`)",
        f"- **Tokens**: `{record['total_input_tokens']}` in / "
        f"`{record['total_output_tokens']}` out",
    ]
    if record.get('video_path'):
        lines.append(f"- **Rollout Video**: `{record['video_path']}`")
    if record.get('success_video_path'):
        lines.append(f"- **Success Video**: `{record['success_video_path']}`")
    lines.extend([
        '',
        '## Chain-of-Thought & Actions by Turn',
        '',
    ])
    for turn in record.get('turns', []):
        idx = turn['turn_index']
        lines.extend([
            f'### Turn {idx} '
            f"(sim step {turn['sim_step_start']}, "
            f"ran {turn['sim_steps_executed']} steps -> "
            f"`{turn['controller_outcome']}`, "
            f"{turn['latency_seconds']:.2f}s)",
            '',
            '**Robot State**:',
            '```json',
            json.dumps(turn['state'], ensure_ascii=False, indent=2),
            '```',
            '',
            '**CoT (`<think>`)**:',
            '',
            turn['reasoning'] or '_(empty reasoning)_',
            '',
            '**Action**:',
            '```json',
            json.dumps(turn['action'], ensure_ascii=False, indent=2),
            '```',
            '',
        ])
    return '\n'.join(lines)


def write_pear_episode_artifacts(
    *,
    run_dir: str,
    cot_subdir: str = 'cot_traces',
    link_success_videos: bool = True,
    rebuild_gallery: bool = True,
    task_suite_name: str,
    task_id: int,
    trial_id: int,
    task_description: str,
    prompt_instruction: str,
    system_prompt: str,
    model: str,
    success: bool,
    steps: int,
    duration_seconds: float,
    turns: Sequence[PearTurnTrace],
    video_path: Optional[str] = None,
    rank: int = 0,
) -> Dict[str, Any]:
    """Persist one episode's CoT JSON/Markdown, success video link & HTML."""
    run_root = Path(run_dir).expanduser().resolve()
    cot_root = run_root / cot_subdir
    episodes_dir = cot_root / 'episodes'
    episodes_dir.mkdir(parents=True, exist_ok=True)

    rel_video: Optional[str] = None
    rel_success_video: Optional[str] = None
    if video_path:
        video_file = Path(video_path).expanduser().resolve()
        if video_file.exists():
            rel_video = _relpath_posix(video_file, run_root)
            if success and link_success_videos:
                rel_success_video = _link_success_video(
                    video_file,
                    run_root,
                    task_id=task_id,
                    trial_id=trial_id,
                    task_description=task_description,
                )

    turn_dicts = [asdict(turn) for turn in turns]
    total_latency = sum(float(t.latency_seconds or 0.0) for t in turns)
    total_in = sum(int(t.input_tokens or 0) for t in turns)
    total_out = sum(int(t.output_tokens or 0) for t in turns)

    stem = (f'task{int(task_id):02d}_trial{int(trial_id):02d}'
            f'--success={bool(success)}')
    # Remove stale opposite-outcome files if a trial is re-evaluated in place.
    for other_success in (True, False):
        if other_success == bool(success):
            continue
        other_stem = (f'task{int(task_id):02d}_trial{int(trial_id):02d}'
                      f'--success={other_success}')
        for ext in ('.json', '.md'):
            stale = episodes_dir / f'{other_stem}{ext}'
            if stale.exists():
                stale.unlink()

    record: Dict[str, Any] = {
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'task_suite_name': str(task_suite_name),
        'task_id': int(task_id),
        'trial_id': int(trial_id),
        'task_description': str(task_description),
        'prompt_instruction': str(prompt_instruction),
        'system_prompt': str(system_prompt),
        'model': str(model),
        'success': bool(success),
        'steps': int(steps),
        'duration_seconds': float(duration_seconds),
        'num_turns': len(turn_dicts),
        'total_latency_seconds': float(total_latency),
        'total_input_tokens': int(total_in),
        'total_output_tokens': int(total_out),
        'video_path': rel_video,
        'success_video_path': rel_success_video,
        'rank': int(rank),
        'turns': turn_dicts,
    }
    json_path = episodes_dir / f'{stem}.json'
    md_path = episodes_dir / f'{stem}.md'
    _atomic_write_text(
        json_path,
        json.dumps(record, ensure_ascii=False, indent=2) + '\n',
    )
    _atomic_write_text(md_path, _render_episode_markdown(record))
    if rebuild_gallery:
        rebuild_pear_eval_gallery(run_root, cot_subdir=cot_subdir)
    return record


def rebuild_pear_eval_gallery(
    run_dir: Path | str,
    *,
    cot_subdir: str = 'cot_traces',
) -> Dict[str, Any]:
    """Scan ``episodes/*.json`` and write ``summary.json`` + HTML viewer."""
    run_root = Path(run_dir).expanduser().resolve()
    cot_root = run_root / cot_subdir
    episodes_dir = cot_root / 'episodes'
    records: List[Dict[str, Any]] = []
    if episodes_dir.is_dir():
        for path in sorted(episodes_dir.glob('*.json')):
            try:
                records.append(json.loads(path.read_text(encoding='utf-8')))
            except (OSError, json.JSONDecodeError):
                continue

    records.sort(
        key=lambda r: (int(r.get('task_id', 0)), int(r.get('trial_id', 0))))
    total = len(records)
    successes = sum(1 for r in records if r.get('success'))
    success_rate = (100.0 * successes / total) if total else 0.0
    total_turns = sum(int(r.get('num_turns', 0)) for r in records)
    avg_turns = (total_turns / total) if total else 0.0

    by_task: Dict[int, Dict[str, Any]] = {}
    for rec in records:
        tid = int(rec.get('task_id', 0))
        entry = by_task.setdefault(
            tid, {
                'task_id': tid,
                'task_description': rec.get('task_description', ''),
                'episodes': 0,
                'successes': 0,
            })
        entry['episodes'] += 1
        entry['successes'] += int(bool(rec.get('success')))
    task_rows = []
    for tid in sorted(by_task):
        row = by_task[tid]
        row['success_rate'] = (100.0 * row['successes'] /
                               max(row['episodes'], 1))
        task_rows.append(row)

    summary = {
        'updated_at':
        datetime.now(timezone.utc).isoformat(),
        'task_suite_name':
        (records[0].get('task_suite_name', '') if records else ''),
        'model':
        records[0].get('model', '') if records else '',
        'total_episodes':
        total,
        'total_successes':
        successes,
        'success_rate':
        round(success_rate, 2),
        'total_turns':
        total_turns,
        'avg_turns_per_episode':
        round(avg_turns, 2),
        'per_task':
        task_rows,
        'success_videos': [
            r['success_video_path'] or r['video_path'] for r in records
            if r.get('success') and (
                r.get('success_video_path') or r.get('video_path'))
        ],
    }
    _atomic_write_text(
        cot_root / 'summary.json',
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
    )
    _atomic_write_text(
        run_root / 'pear_eval_viewer.html',
        _render_gallery_html(summary, records, cot_subdir=cot_subdir),
    )
    return summary


def _esc(value: Any) -> str:
    return html.escape('' if value is None else str(value), quote=True)


def _render_gallery_html(
    summary: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    cot_subdir: str,
) -> str:
    task_rows_html = ''.join(
        f'<tr><td>Task {r["task_id"]}</td>'
        f'<td>{_esc(r["task_description"])}</td>'
        f'<td>{r["successes"]} / {r["episodes"]}</td>'
        f'<td><strong>{r["success_rate"]:.1f}%</strong></td></tr>'
        for r in summary.get('per_task', []))

    cards_html_parts: List[str] = []
    for rec in records:
        succ = bool(rec.get('success'))
        badge_cls = 'ok' if succ else 'fail'
        badge_txt = 'SUCCESS' if succ else 'FAIL'
        stem = (f"task{int(rec['task_id']):02d}_"
                f"trial{int(rec['trial_id']):02d}--success={succ}")
        video_rel = rec.get('video_path')
        video_html = (
            f'<video controls preload="metadata" src="{_esc(video_rel)}">'
            '</video>'
            if video_rel else '<div class="novideo">No video saved</div>')
        turns_html: List[str] = []
        for turn in rec.get('turns', []):
            state_txt = _esc(
                json.dumps(turn.get('state', {}), ensure_ascii=False))
            act_txt = _esc(
                json.dumps(turn.get('action', {}), ensure_ascii=False))
            cot_txt = _esc(turn.get('reasoning') or '(empty reasoning)')
            turns_html.append(
                f'<details class="turn">'
                f'<summary>Turn {turn["turn_index"]} · '
                f'step {turn["sim_step_start"]} '
                f'(+{turn["sim_steps_executed"]} steps, '
                f'{_esc(turn["controller_outcome"])}, '
                f'{float(turn.get("latency_seconds", 0.0)):.2f}s)</summary>'
                f'<div class="turn-body">'
                f'<div class="kv"><b>State:</b> <code>{state_txt}</code></div>'
                f'<div class="kv"><b>Action:</b> <code>{act_txt}</code></div>'
                f'<pre class="cot">{cot_txt}</pre>'
                f'</div></details>')
        md_rel = f'{cot_subdir}/episodes/{stem}.md'
        json_rel = f'{cot_subdir}/episodes/{stem}.json'
        cards_html_parts.append(
            f'<article class="card" data-success="{str(succ).lower()}" '
            f'data-task="{int(rec["task_id"])}">'
            f'<header>'
            f'<span class="badge {badge_cls}">{badge_txt}</span>'
            f'<strong>Task {rec["task_id"]} · Trial {rec["trial_id"]}</strong>'
            f'<span class="muted">{rec["steps"]} steps · '
            f'{rec["num_turns"]} turns · '
            f'{float(rec["duration_seconds"]):.1f}s</span>'
            f'<span class="links">'
            f'<a href="{_esc(md_rel)}">CoT .md</a> · '
            f'<a href="{_esc(json_rel)}">CoT .json</a></span>'
            f'</header>'
            f'<p class="instr">{_esc(rec["task_description"])}</p>'
            f'<div class="grid">'
            f'<div class="media">{video_html}</div>'
            f'<div class="turns">{"".join(turns_html)}</div>'
            f'</div></article>')

    suite = _esc(summary.get('task_suite_name') or 'LIBERO')
    model = _esc(summary.get('model') or 'PEAR')
    total = int(summary.get('total_episodes', 0))
    succ_n = int(summary.get('total_successes', 0))
    fail_n = total - succ_n
    rate = float(summary.get('success_rate', 0.0))
    avg_turns = float(summary.get('avg_turns_per_episode', 0.0))
    updated = _esc(summary.get('updated_at', ''))

    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PEAR LIBERO Eval — {suite}</title>
<style>
:root {{
  --bg:#f6f7f9; --card:#fff; --fg:#181a1f; --muted:#666d78;
  --line:#dfe3ea; --ok:#0f8a4b; --okbg:#e6f6ee; --fail:#c23934;
  --failbg:#fcebea; --code:#f1f3f7; --accent:#2457f5;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg);
  font:14px/1.55 system-ui,-apple-system,sans-serif; }}
main {{ max-width:1360px; margin:auto; padding:24px 20px 64px; }}
h1 {{ margin:0 0 4px; font-size:22px; }}
.stats {{ display:grid; grid-template-columns:repeat(4,1fr);
  gap:12px; margin:18px 0; }}
.stat {{ background:var(--card); border:1px solid var(--line);
  border-radius:10px; padding:14px; }}
.stat strong {{ display:block; font-size:22px; margin-top:2px; }}
table {{ width:100%; border-collapse:collapse; background:var(--card);
  border:1px solid var(--line); border-radius:10px; overflow:hidden;
  margin-bottom:18px; }}
th, td {{ padding:8px 12px; border-bottom:1px solid var(--line);
  text-align:left; }}
th {{ background:var(--code); font-weight:600; }}
.toolbar {{ display:flex; gap:8px; flex-wrap:wrap; margin:16px 0; }}
.toolbar button {{ border:1px solid var(--line); background:var(--card);
  padding:7px 14px; border-radius:99px; cursor:pointer; font:inherit; }}
.toolbar button.active {{ background:var(--fg); color:#fff;
  border-color:var(--fg); }}
.card {{ background:var(--card); border:1px solid var(--line);
  border-radius:12px; padding:16px; margin-bottom:16px; }}
.card header {{ display:flex; gap:10px; align-items:center;
  flex-wrap:wrap; }}
.links {{ margin-left:auto; }}
.links a {{ color:var(--accent); text-decoration:none; }}
.badge {{ padding:2px 9px; border-radius:99px; font-weight:600;
  font-size:12px; }}
.badge.ok {{ background:var(--okbg); color:var(--ok); }}
.badge.fail {{ background:var(--failbg); color:var(--fail); }}
.instr {{ margin:8px 0 12px; font-weight:500; }}
.grid {{ display:grid; grid-template-columns:440px 1fr; gap:16px;
  align-items:start; }}
video {{ width:100%; border-radius:8px; background:#000; }}
.novideo {{ padding:32px; text-align:center; color:var(--muted);
  background:var(--code); border-radius:8px; }}
.turn {{ border:1px solid var(--line); border-radius:8px;
  padding:8px 12px; margin-bottom:8px; background:#fafbfc; }}
.turn summary {{ cursor:pointer; font-weight:600; }}
.turn-body {{ margin-top:8px; }}
.kv {{ margin:4px 0; font-size:12.5px; word-break:break-all; }}
pre.cot {{ white-space:pre-wrap; word-break:break-word;
  background:var(--code); padding:10px; border-radius:6px;
  max-height:260px; overflow:auto; margin:8px 0 0; font-size:12.5px; }}
.muted {{ color:var(--muted); }}
@media(max-width:960px) {{
  .stats {{ grid-template-columns:repeat(2,1fr); }}
  .grid {{ grid-template-columns:1fr; }}
}}
</style></head><body><main>
<h1>PEAR LIBERO Evaluation · {suite}</h1>
<div class="muted">Model: <code>{model}</code> · Updated: {updated}</div>
<div class="stats">
  <div class="stat"><span class="muted">Success Rate</span>
    <strong>{rate:.1f}% ({succ_n}/{total})</strong></div>
  <div class="stat"><span class="muted">Success Videos</span>
    <strong>{succ_n}</strong></div>
  <div class="stat"><span class="muted">Failed Episodes</span>
    <strong>{fail_n}</strong></div>
  <div class="stat"><span class="muted">Avg CoT Turns / Episode</span>
    <strong>{avg_turns:.2f}</strong></div>
</div>
<table><thead><tr><th>Task</th><th>Instruction</th>
<th>Successes</th><th>Rate</th></tr></thead>
<tbody>{task_rows_html}</tbody></table>
<div class="toolbar">
  <button type="button" class="active" data-filter="all">
    All ({total})</button>
  <button type="button" data-filter="true">
    Success Only / 成功视频 ({succ_n})</button>
  <button type="button" data-filter="false">
    Failed Only ({fail_n})</button>
</div>
<div id="cards">{"".join(cards_html_parts)}</div>
</main><script>
const btns = [...document.querySelectorAll('.toolbar button')];
const cards = [...document.querySelectorAll('.card')];
btns.forEach(btn => btn.addEventListener('click', () => {{
  btns.forEach(b => b.classList.toggle('active', b === btn));
  const f = btn.dataset.filter;
  cards.forEach(c => {{
    c.hidden = (f !== 'all' && c.dataset.success !== f);
  }});
}}));
</script></body></html>
'''
