"""Build a self-contained inspector from actual prepared data and predictions.

The HTML embeds only observed artifacts. It does not run a model in-browser or
invent demonstration responses. Source coordinates and support annotations
come from preparation; the inspector makes no new dependency judgments.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .analysis import CONDITION_NAMES
from .evaluation import _completed, _mode


def _json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _relative(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _selected_examples(raw_dir: Path, dependency_path: Path | None, limit: int = 10) -> list[dict[str, Any]]:
    interesting: list[str] = []
    if dependency_path is not None and dependency_path.exists():
        for index, row in enumerate(_rows(dependency_path)):
            for target in row.get("target_meta", []):
                if not target.get("supported", True) and target.get("example_id") not in interesting:
                    interesting.append(target["example_id"])
            if len(interesting) >= limit or index >= 250:
                break
    chosen: list[dict[str, Any]] = []
    first: list[dict[str, Any]] = []
    wanted = set(interesting[:limit])
    for example in _rows(raw_dir / "train.jsonl"):
        if len(first) < limit:
            first.append(example)
        if example["id"] in wanted:
            chosen.append(example)
        if wanted and len(chosen) == len(wanted) and len(first) >= limit:
            break
    seen = {example["id"] for example in chosen}
    chosen.extend(example for example in first if example["id"] not in seen)
    return chosen[:limit]


def _token_text(tokenizer: Any, token_id: int, source: str = "") -> str:
    # Some HF tokenizers share BOS, EOS, and PAD IDs. Segment/source metadata,
    # rather than token identity alone, determines whether a slot is padding.
    if token_id == tokenizer.bos_token_id and not source:
        return "⟨BOS⟩"
    if token_id == tokenizer.eos_token_id:
        return "⟨EOS⟩"
    return tokenizer.decode([token_id], skip_special_tokens=True)


def _collect_chunks(
    path: Path, condition: str, selected: set[str], tokenizer: Any,
) -> dict[str, list[dict[str, Any]]]:
    chunks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _rows(path):
        sources = row.get("source_ids", [])
        selected_in_row = {source.rsplit(":", 1)[0] for source in sources if source and source.rsplit(":", 1)[0] in selected}
        if not selected_in_row:
            continue
        token_metadata: dict[int, dict[str, Any]] = {}
        for target in row.get("target_meta", []):
            for position in target.get("token_positions", []):
                token_metadata[int(position)] = target
        for example_id in sorted(selected_in_row):
            segment_ids = {
                row["segment_ids"][index]
                for index, source in enumerate(sources)
                if source.startswith(example_id + ":")
            }
            for segment_id in sorted(segment_ids):
                positions = [index for index, value in enumerate(row["segment_ids"]) if value == segment_id and value >= 0]
                tokens: list[dict[str, Any]] = []
                for position in positions:
                    metadata = token_metadata.get(position, {})
                    tokens.append({
                        "text": _token_text(tokenizer, row["input_ids"][position], sources[position] if position < len(sources) else ""),
                        "position": position, "source": sources[position] if position < len(sources) else "",
                        "loss_active": row["labels"][position] != -100,
                        "masked_by": metadata.get("masked_by", "none"),
                        "target_type": metadata.get("target_type"),
                        "supported": metadata.get("supported"),
                    })
                targets = [target for target in row.get("target_meta", [])
                           if target.get("example_id") == example_id and set(target.get("token_positions", [])) & set(positions)]
                chunks[example_id].append({
                    "row_id": row["row_id"], "segment_id": segment_id,
                    "condition": condition, "tokens": tokens, "targets": targets,
                })
    return chunks


def _prediction_samples(runs_dir: Path | None, mode: str) -> list[dict[str, Any]]:
    if runs_dir is None or not runs_dir.exists():
        return []
    runs = []
    for path in sorted(runs_dir.rglob("evaluation.json")):
        report = _json(path)
        manifest_path = path.parent / "run_manifest.json"
        if not _completed(report) or not manifest_path.exists() or not _completed(_json(manifest_path)):
            continue
        if _mode(report) == mode:
            runs.append((path.parent, report))
    if not runs:
        return []
    seed = min(int(report["seed"]) for _, report in runs)
    samples: list[dict[str, Any]] = []
    for run_dir, report in runs:
        if int(report["seed"]) != seed:
            continue
        for split, metadata in sorted(report.get("splits", {}).items()):
            path = _relative(run_dir, metadata.get("path", f"predictions/{split}.jsonl"))
            for index, row in enumerate(_rows(path)):
                if index >= 3:
                    break
                samples.append(row)
    return samples


_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Context Integrity — boundary and loss inspector</title>
<style>
:root{--ink:#193044;--muted:#5c6d7b;--line:#dce4eb;--teal:#126c78;--paper:#fff;--bg:#f3f6f9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif}
header{background:#142b3d;color:white;padding:36px max(24px,calc((100vw - 1240px)/2))}h1{font-size:clamp(26px,4vw,40px);margin:12px 0 8px;letter-spacing:-.6px}header p{max-width:850px;color:#d1dce5;margin:0}.badge{display:inline-block;font-size:11px;letter-spacing:1px;font-weight:750;background:#2a5065;padding:5px 10px;border-radius:4px}
main{max-width:1288px;margin:auto;padding:24px}h2{font-size:21px;margin:0 0 10px}h3{font-size:15px;margin:0 0 8px}.notice{padding:14px 18px;background:#fff2cf;border:1px solid #e2c575;border-radius:6px;margin:0 0 20px}.controls{display:flex;flex-wrap:wrap;gap:16px;align-items:end;padding:20px;background:white;border:1px solid var(--line);border-radius:8px;margin-bottom:18px}label{font-size:12px;font-weight:700;display:block;margin-bottom:6px}select{font:inherit;color:var(--ink);background:white;border:1px solid #aebbc7;border-radius:5px;min-height:42px;padding:8px 12px;max-width:100%}.field{flex:1;min-width:220px}.field select{width:100%}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.panel{background:white;border:1px solid var(--line);border-radius:8px;padding:20px;min-width:0}.sub{font-size:12px;color:var(--muted)}.legend{display:flex;gap:14px;flex-wrap:wrap;padding:10px 0 20px;font-size:12px}.swatch{display:inline-block;width:12px;height:12px;margin-right:5px;vertical-align:middle;border-radius:2px}.supported{background:#d9f1e9}.unsupported{background:#fff0be}.masked{background:#ffd6d5;color:#832c32;text-decoration:underline;text-decoration-color:#b5414a}.ignored{color:#8796a4}.source-target{background:#e3ecff;border-radius:2px}pre{font:12.5px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:12px 0 0}.chunk{border:1px solid var(--line);border-left:4px solid #52778d;border-radius:4px;padding:12px;margin:12px 0}.chunk+.chunk{border-top:2px dashed #a2b2c0}.chunk pre{margin:8px 0 0}.token{border-radius:1px}.token:hover{outline:1px solid #526f83}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:8px 6px}th{color:var(--muted)}.section{margin-top:24px}.results{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}.prediction{border:1px solid var(--line);background:white;border-radius:6px;padding:16px}.correct{color:#0c6c53}.incorrect{color:#922b35}.pill{font-size:11px;border:1px solid var(--line);padding:2px 7px;border-radius:9px;display:inline-block;margin-right:5px}details{margin-top:14px}summary{cursor:pointer;font-weight:650}.empty{padding:24px;color:var(--muted);border:1px dashed #adbdc8;border-radius:6px}.footer{color:var(--muted);font-size:12px;margin:26px 0}.metrics{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:18px}.metric{background:white;border:1px solid var(--line);padding:10px 16px;border-radius:6px;flex:1;min-width:160px}.metric strong{display:block;font-size:19px}.metric span{color:var(--muted);font-size:11px}
@media(max-width:800px){.grid{grid-template-columns:1fr}main{padding:16px}.panel{padding:16px}header{padding:28px 20px}.controls{padding:14px}}
</style></head><body>
<header><span class="badge" id="modeBadge"></span><h1>Where context breaks</h1><p>Inspect the exact examples, chunk boundaries, and numerical loss masks used in this experiment. Every item below comes from saved preparation or completed evaluation artifacts.</p></header>
<main><div id="modeNotice" class="notice"></div><div class="metrics" id="metrics"></div>
<div class="controls"><div class="field"><label for="exampleSelect">Training example</label><select id="exampleSelect"></select></div><div class="field"><label for="conditionSelect">Preparation condition</label><select id="conditionSelect"></select></div></div>
<p class="sub">This training sample deliberately includes boundary-affected cases. The matched-mask check for D and E applies to the complete training data within the recorded strata; counts need not match within this selected sample.</p>
<div class="legend"><span><i class="swatch source-target"></i>Numerical target in original text</span><span><i class="swatch supported"></i>Supported target</span><span><i class="swatch unsupported"></i>Unsupported target, loss retained</span><span><i class="swatch masked"></i>Loss masked</span><span><i class="swatch" style="background:#dce4eb"></i>Structural ignore</span></div>
<div class="grid"><section class="panel"><h2>Complete source example</h2><div class="sub" id="exampleMeta"></div><pre id="sourceText"></pre><details><summary>Generated calculation steps</summary><pre id="goldSteps"></pre></details></section><section class="panel"><h2 id="chunkTitle">Prepared chunks</h2><div class="sub">Each box is an independently isolated attention segment. Hover over tokens for exact source coordinates and loss status.</div><div id="chunks"></div></section></div>
<section class="panel section"><h2>Recorded dependency support</h2><p class="sub">These annotations were produced during preparation. A visible intermediate value can support a later step even when its own derivation was cut. Masking removes a loss term; it does not remove the teacher-forced input token.</p><div id="support"></div></section>
<section class="section"><h2>Actual held-out generations</h2><p class="sub">Evaluation uses intact prompts from separate held-out splits. The examples here are distinct from the training examples inspected above. Results show one recorded seed and are not selected for correctness.</p><div class="controls"><div class="field"><label for="predictionSelect">Held-out case</label><select id="predictionSelect"></select></div></div><div id="predictions" class="results"></div></section>
<details class="panel section"><summary>Saved audit and preparation evidence</summary><pre id="audit"></pre></details>
<p class="footer">This file works offline. It displays a bounded sample of actual artifacts; it does not host an inference endpoint. Full predictions, configuration, provenance, and paired uncertainty estimates belong in the repository's analysis outputs.</p></main>
<script id="studyData" type="application/json">__PAYLOAD__</script><script>
'use strict';
const data=JSON.parse(document.getElementById('studyData').textContent);
const byId=id=>document.getElementById(id);
const make=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;};
byId('modeBadge').textContent=data.mode.toUpperCase()+' · OBSERVED ARTIFACTS';
byId('modeNotice').textContent=data.mode==='research'?'Research mode. Interpret these examples alongside the complete paired evaluation and its confidence intervals.':data.mode.toUpperCase()+' mode: this is a pipeline or feasibility demonstration, not evidence of a general performance advantage.';
for(const [value,label] of [[data.examples.length,'sampled training examples'],[Object.keys(data.conditions).length,'preparation conditions'],[data.context_length,'tokens per training window'],[data.predictions.length,'recorded prediction samples']]){const e=make('div','metric');e.append(make('strong','',String(value)),make('span','',label));byId('metrics').append(e);}
for(const ex of data.examples){const option=make('option','',ex.id+' · '+ex.family+' · '+ex.difficulty+' steps');option.value=ex.id;byId('exampleSelect').append(option);}
for(const [key,name] of Object.entries(data.conditions)){const option=make('option','',key+' — '+name);option.value=key;byId('conditionSelect').append(option);}if(data.conditions.E)byId('conditionSelect').value='E';
function renderSource(ex){const host=byId('sourceText');host.replaceChildren();let cursor=0;const spans=ex.spans.filter(s=>s.kind==='target').sort((a,b)=>a.start-b.start);for(const span of spans){if(span.start<cursor)continue;host.append(document.createTextNode(ex.text.slice(cursor,span.start)));const node=make('span','source-target',ex.text.slice(span.start,span.end));node.title=span.id+'; requires '+JSON.stringify(span.requires||span.alternatives||[]);host.append(node);cursor=span.end;}host.append(document.createTextNode(ex.text.slice(cursor)));}
function renderExample(){const ex=data.examples.find(e=>e.id===byId('exampleSelect').value);const condition=byId('conditionSelect').value;if(!ex)return;byId('exampleMeta').textContent=ex.family+' · template '+ex.template_id+' · exact answer '+ex.answer;renderSource(ex);byId('goldSteps').textContent=JSON.stringify(ex.steps,null,2);byId('chunkTitle').textContent=condition+' — '+data.conditions[condition];const host=byId('chunks');host.replaceChildren();const chunks=(data.chunks[condition]||{})[ex.id]||[];for(const chunk of chunks){const box=make('div','chunk');box.append(make('div','sub','Row '+chunk.row_id+' · segment '+chunk.segment_id));const pre=make('pre');for(const token of chunk.tokens){let cls='token';if(token.masked_by!=='none')cls+=' masked';else if(token.target_type)cls+=token.supported?' supported':' unsupported';else if(!token.loss_active)cls+=' ignored';const span=make('span',cls,token.text);span.title=(token.source||'generated structural token')+' | '+(token.loss_active?'loss active':'loss ignored')+(token.target_type?' | '+token.target_type+' | supported='+token.supported:'')+(token.masked_by!=='none'?' | mask='+token.masked_by:'');pre.append(span);}box.append(pre);host.append(box);}if(!chunks.length)host.append(make('div','empty','No matching chunks were recorded for this sample.'));renderSupport(chunks);}
function renderSupport(chunks){const host=byId('support');host.replaceChildren();const targets=chunks.flatMap(c=>c.targets.map(t=>({...t,row:c.row_id,segment:c.segment_id})));if(!targets.length){host.append(make('div','empty','No target support annotations in these chunks.'));return;}const table=make('table');const head=make('tr');for(const label of ['Target','Chunk','Support present','Missing supports','Loss mask'])head.append(make('th','',label));table.append(head);for(const target of targets){const row=make('tr');for(const value of [target.span_id,target.row+'/'+target.segment,target.supported?'yes':'no',(target.missing_dependencies||[]).join(', ')||'—',target.masked_by||'none'])row.append(make('td','',String(value)));table.append(row);}host.append(table);}
const predKeys=[...new Set(data.predictions.map(p=>p.split+'|'+p.example_id))];for(const key of predKeys){const option=make('option','',key.replace('|',' · '));option.value=key;byId('predictionSelect').append(option);}
function renderPredictions(){const host=byId('predictions');host.replaceChildren();const key=byId('predictionSelect').value;const rows=data.predictions.filter(p=>p.split+'|'+p.example_id===key).sort((a,b)=>a.condition.localeCompare(b.condition));if(!rows.length){host.append(make('div','empty','No completed model evaluations are present. This demonstration shows preparation evidence only.'));byId('predictionSelect').disabled=true;return;}for(const row of rows){const card=make('div','prediction');card.append(make('h3','',row.condition+' — '+(data.conditions[row.condition]||row.condition)));card.append(make('span','pill','seed '+row.seed));card.append(make('span','pill '+(row.correct?'correct':'incorrect'),row.correct?'exact answer correct':'exact answer incorrect'));card.append(make('p','sub','Gold: '+row.gold_answer+' · Parsed: '+(row.predicted_answer===null?'invalid/missing':row.predicted_answer)+' · Steps: '+row.step_correct+'/'+row.step_total));card.append(make('pre','',row.prediction_text||'(empty generation)'));host.append(card);}}
byId('audit').textContent=JSON.stringify({preparation:data.preparation,audit:data.audit},null,2);
byId('exampleSelect').addEventListener('change',renderExample);byId('conditionSelect').addEventListener('change',renderExample);byId('predictionSelect').addEventListener('change',renderPredictions);renderExample();renderPredictions();
</script></body></html>'''


def render_demo_html(payload: dict[str, Any]) -> str:
    """Escape embedded JSON so source text cannot terminate the script element."""
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    serialized = serialized.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _HTML.replace("__PAYLOAD__", serialized)


def build_demo(prepared_dir: Path, runs_dir: Path | None, out_file: Path) -> Path:
    from .tokenization import load_tokenizer

    prepared_dir, out_file = Path(prepared_dir), Path(out_file)
    runs_dir = Path(runs_dir) if runs_dir is not None else None
    manifest = _json(prepared_dir / "manifest.json")
    config = manifest["config"]
    mode = _mode(manifest) or config.get("experiment", {}).get("mode", "research")
    tokenizer = load_tokenizer(config, prepared_dir=prepared_dir)
    raw_dir = _relative(prepared_dir, manifest.get("paths", {}).get("raw_dir", "raw"))
    condition_paths = {
        condition: _relative(prepared_dir, path)
        for condition, path in manifest.get("paths", {}).get("conditions", {}).items()
    }
    if not condition_paths:
        condition_paths = {condition: prepared_dir / "conditions" / f"{condition}.jsonl"
                           for condition in ("A", "B", "C", "D", "E")
                           if (prepared_dir / "conditions" / f"{condition}.jsonl").exists()}
    examples = _selected_examples(raw_dir, condition_paths.get("E"))
    selected = {example["id"] for example in examples}
    payload = {
        "schema_version": 1, "mode": mode, "context_length": manifest["context_length"],
        "conditions": {condition: CONDITION_NAMES.get(condition, condition) for condition in condition_paths},
        "examples": examples,
        "chunks": {condition: _collect_chunks(path, condition, selected, tokenizer)
                   for condition, path in condition_paths.items()},
        "predictions": _prediction_samples(runs_dir, mode),
        "preparation": {"dataset_fingerprint": manifest.get("dataset_fingerprint"),
                        "config_hash": manifest.get("config_hash"), "conditions": manifest.get("conditions", {})},
        "audit": _json(prepared_dir / "audit.json") if (prepared_dir / "audit.json").exists() else {"status": "not_present"},
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(render_demo_html(payload), encoding="utf-8")
    return out_file
