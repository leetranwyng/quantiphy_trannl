from __future__ import annotations

import argparse
import base64
import collections
import html
import io
import json
import math
import pathlib
import sys
import tempfile
from typing import Any, Dict, List, Optional

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.physmind.reader import ArtifactStore, load_physmind_run


TRACK_COLORS = [
    "#258dee",
    "#9a87f5",
    "#f3a757",
    "#d4d920",
    "#57d49c",
    "#f27d9b",
    "#63d5e6",
    "#d99bf2",
]
TRACK_BGR = [
    (238, 141, 37),
    (245, 135, 154),
    (87, 167, 243),
    (32, 217, 212),
    (156, 212, 87),
    (155, 125, 242),
    (230, 213, 99),
    (242, 155, 217),
]
LEGACY_08B_MANUAL_IDS = {
    "anonymous_track_000": "Blue cylinder (manual visual ID — VLM labeling failed)",
    "anonymous_track_001": "Gray sphere (manual visual ID — VLM labeling failed)",
    "anonymous_track_002": "Brown cube (manual visual ID — VLM labeling failed)",
    "anonymous_track_003": "Yellow cube (manual visual ID — VLM labeling failed)",
}


def esc(v: Any) -> str:
    return html.escape(str(v))


def js(v: Any) -> str:
    return json.dumps(v, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")


def pretty(v: Any) -> str:
    return esc(json.dumps(v, indent=2, ensure_ascii=False))


def data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def details(title: str, content: str, *, open_by_default: bool = False) -> str:
    attr = " open" if open_by_default else ""
    return f"<details{attr}><summary>{esc(title)}</summary>{content}</details>"


def pre(v: Any) -> str:
    return "<pre>" + esc(v) + "</pre>"


def jpre(v: Any) -> str:
    return "<pre>" + pretty(v) + "</pre>"


def _state_badge(state: str) -> str:
    mapping = {
        "ok": ("good", "OK"),
        "stage_failed": ("bad", "STAGE FAILED"),
        "missing_artifact": ("warn", "MISSING ARTIFACT"),
        "not_required_by_route": ("muted-badge", "NOT REQUIRED BY ROUTE"),
    }
    cls, label = mapping.get(state, ("muted-badge", state.upper()))
    return f'<span class="badge {cls}">{esc(label)}</span>'


def _banner_html(run: Dict[str, Any]) -> str:
    cls_info = run["classification"]
    cat = cls_info["classification"]
    label = cls_info["label"]
    rc = run["run_config"]
    provider = rc.get("provider", "unknown")
    model = rc.get("model", "unknown")
    strict_local = rc.get("strict_local")
    allow_fb = rc.get("allow_direct_fallback")

    if cat == "full_world_model_run":
        banner_cls = "banner banner-good"
        headline = "Full PhysMind world-model pipeline completed."
    elif cat == "partial_world_model_run":
        banner_cls = "banner banner-warn"
        headline = "Partial world-model run (zero silent fallback)."
    elif cat == "direct_fallback_only":
        banner_cls = "banner banner-bad"
        headline = "World-model pipeline incomplete — Direct VLM fallback only."
    else:
        banner_cls = "banner banner-bad"
        headline = "PhysMind run failed before completing world-model answering."

    meta_bits = [
        f"provider={provider}",
        f"model={model}",
        f"format={run['run_format']}",
    ]
    if strict_local is not None:
        meta_bits.append(f"strict_local={strict_local}")
    if allow_fb is not None:
        meta_bits.append(f"allow_direct_fallback={allow_fb}")

    return (
        f'<div class="{banner_cls}">'
        f"<b>{esc(headline)}</b> {esc(label)} "
        f'<div class="mono" style="margin-top:6px">{" · ".join(esc(b) for b in meta_bits)}</div>'
        "</div>"
    )


def _call_details_html(c: Dict[str, Any]) -> str:
    usage = c.get("usage") or {}
    elapsed = c.get("elapsed_sec")
    vram = c.get("peak_vram_gib")
    elapsed_str = f"{float(elapsed):.2f}s" if elapsed is not None else "—"
    vram_str = f"{float(vram):.2f} GiB peak VRAM" if vram is not None else "VRAM n/a"
    tok_str = (
        f"{usage.get('prompt_tokens', '—')} in / {usage.get('completion_tokens', '—')} out"
        if usage
        else "tokens n/a"
    )
    header = (
        f'<p class="mono">Call {esc(c.get("id"))} · stage={esc(c.get("stage"))} · '
        f"{elapsed_str} · {vram_str} · {tok_str} · images={c.get('image_count', 0)} · "
        f"finish={esc(c.get('finish_reason') or '—')} · status={esc(c.get('status') or 'ok')}</p>"
    )
    parts = [header]
    if c.get("error"):
        parts.append(f'<p class="bad mono">Error: {esc(c["error"])}</p>')
    if c.get("prompt"):
        parts.append(details("Exact prompt text", pre(c["prompt"])))
    if c.get("expanded_prompt"):
        parts.append(details("Expanded model prompt", pre(c["expanded_prompt"])))
    if c.get("raw_output"):
        parts.append(details("Raw Qwen response", pre(c["raw_output"])))
    if c.get("request_json") is not None:
        parts.append(details("Full request JSON", jpre(c["request_json"])))
    if c.get("response_json") is not None:
        parts.append(details("Full response JSON", jpre(c["response_json"])))
    if c.get("log"):
        parts.append(details("Worker log", pre(c["log"])))
    return "".join(parts)


def _build_frame_explorer(
    store: ArtifactStore,
    run: Dict[str, Any],
    track_display_names: Dict[str, str],
) -> tuple[str, str]:
    """Render synchronized frame explorer + SVG motion chart when video & SAM3 npz exist."""
    tracks = run.get("tracks")
    video_member = store.find_one("input/video_validation/video_10000.mp4")
    if video_member is None:
        mp4s = [m for m in store.list_names() if "video_validation/" in m and m.endswith(".mp4")]
        video_member = mp4s[0] if mp4s else None
    npz_member = store.find_one("/sam3_video_tracks.npz")

    if not tracks or not video_member:
        return (
            '<section id="frames"><h2>Frame explorer</h2>'
            '<p class="muted">Source video or SAM3 tracking artifact not bundled in this archive '
            "(frame-level viewer skipped).</p></section>",
            "",
        )

    video_url = data_url(store.read_bytes(video_member), "video/mp4")
    meta = tracks.get("video_metadata") or {}
    w = int(meta.get("width") or 0)
    h = int(meta.get("height") or 0)
    n = int(meta.get("frame_count") or 0)
    fps = float(meta.get("fps") or 25.0)

    if not npz_member or n <= 0:
        return (
            f'<section id="frames"><h2>Frame explorer</h2>'
            f'<div style="max-width:640px"><video controls preload="metadata" src="{video_url}"></video></div>'
            f'<p class="muted">Video: {w} × {h}, {fps:g} FPS, {n} frames. '
            "(SAM3 mask NPZ sidecar absent; showing source video only.)</p></section>",
            "",
        )

    try:
        import cv2
        import numpy as np
    except ImportError:
        return (
            f'<section id="frames"><h2>Frame explorer</h2>'
            f'<div style="max-width:640px"><video controls preload="metadata" src="{video_url}"></video></div>'
            f'<p class="muted">cv2/numpy unavailable in current environment; showing embedded source video only.</p></section>',
            "",
        )

    ids = sorted((tracks.get("tracks_by_object") or {}).keys())
    rows: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    npz = np.load(io.BytesIO(store.read_bytes(npz_member)))
    for rec in tracks.get("tracks") or []:
        tid = rec.get("object_id")
        if tid not in ids:
            continue
        i = ids.index(tid)
        r = dict(rec)
        r["track"] = i
        rows[int(r["frame_index"])].append(r)

    bytrack = [
        {int(r["frame_index"]): r for r in (tracks["tracks_by_object"].get(tid) or [])}
        for tid in ids
    ]
    for f, rr in rows.items():
        for r in rr:
            prev = bytrack[r["track"]].get(f - 5)
            r["shift5"] = round(math.dist(r["centroid_xy"], prev["centroid_xy"]), 2) if prev else None

    frames: List[Dict[str, str]] = []
    with tempfile.TemporaryDirectory() as td:
        vid_path = pathlib.Path(td) / "video.mp4"
        vid_path.write_bytes(store.read_bytes(video_member))
        cap = cv2.VideoCapture(str(vid_path))
        for f in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            overlay = frame.copy()
            for r in rows[f]:
                i = r["track"]
                bgr = TRACK_BGR[i % len(TRACK_BGR)]
                mask_key = r.get("mask_key")
                if mask_key and mask_key in npz.files:
                    mask = npz[mask_key].astype(bool)
                    if mask.shape == frame.shape[:2]:
                        overlay[mask] = np.round(frame[mask] * 0.56 + np.array(bgr) * 0.44).astype(np.uint8)
                        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(overlay, contours, -1, bgr, 1)
                x1, y1, x2, y2 = [int(v) for v in r["bbox_xyxy"]]
                cv2.rectangle(overlay, (x1, y1), (x2, y2), bgr, 1)
                c = tuple(round(x) for x in r["centroid_xy"])
                cv2.circle(overlay, c, 3, bgr, -1)
                cv2.putText(overlay, f"{i:03}", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, bgr, 1, cv2.LINE_AA)
            out_pair: Dict[str, str] = {}
            for key, img in (("raw", frame), ("overlay", overlay)):
                ok_enc, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok_enc:
                    out_pair[key] = data_url(buf.tobytes(), "image/jpeg")
            frames.append(out_pair)
        cap.release()

    if not frames:
        return (
            f'<section id="frames"><h2>Frame explorer</h2>'
            f'<div style="max-width:640px"><video controls preload="metadata" src="{video_url}"></video></div></section>',
            "",
        )

    shiftmax = max((r.get("shift5") or 0 for rr in rows.values() for r in rr), default=1)
    svg = ['<svg viewBox="0 0 880 190" role="img" aria-label="Image-plane centroid displacement by frame">']
    step_y = max(10, int(math.ceil(shiftmax / 5.0 / 10.0) * 10))
    for val in range(0, math.ceil(shiftmax) + 1, step_y):
        y = 160 - val * 140 / max(shiftmax, 1)
        svg.append(f'<path d="M45 {y}H860" stroke="#263846"/><text x="3" y="{y + 5}" fill="#a1b0c0" font-size="11">{val}</text>')
    denom = max(len(frames) - 1, 1)
    for i in range(len(ids)):
        pts = []
        for f in range(len(frames)):
            r = next((item for item in rows[f] if item["track"] == i), None)
            if r is not None and r.get("shift5") is not None:
                pts.append(f"{45 + 815 * f / denom:.2f},{160 - 140 * r['shift5'] / max(shiftmax, 1):.2f}")
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{TRACK_COLORS[i % len(TRACK_COLORS)]}" stroke-width="2"/>')
    for f in sorted({0, denom // 4, denom // 2, (3 * denom) // 4, denom}):
        svg.append(f'<text x="{45 + 815 * f / denom}" y="181" text-anchor="middle" fill="#a1b0c0" font-size="11">{f}</text>')
    svg.append('<line id="cursor" x1="45" x2="45" y1="8" y2="163" stroke="#fff" stroke-dasharray="4 4"/></svg>')

    display_list = [track_display_names.get(tid, tid) for tid in ids]
    legend = "".join(
        f'<span style="color:{TRACK_COLORS[i % len(TRACK_COLORS)]}">{i:03} {esc(display_list[i])}</span>'
        for i in range(len(ids))
    )
    section_html = (
        f'<section id="frames"><h2>Frame explorer</h2>'
        f'<p>Source video and synchronized viewer overlay of recorded SAM3 masks/boxes.</p>'
        f'<div style="max-width:640px"><video id="sourcevideo" controls preload="metadata" src="{video_url}"></video></div>'
        f'<p class="muted">Video: {w} × {h}, {fps:g} FPS, {len(frames)} frames.</p>'
        f'<div class="controls"><button onclick="step(-1)">Previous</button><button onclick="step(1)">Next</button>'
        f'<button onclick="syncVideo()">Use video time</button><b id="framelabel"></b></div>'
        f'<input id="slider" type="range" min="0" max="{len(frames) - 1}" value="0" step="1" aria-label="Frame index">'
        f'<div class="twocol"><figure><img id="rawframe" alt="Source frame"><figcaption>Original decoded frame</figcaption></figure>'
        f'<figure><img id="maskframe" alt="Mask overlay"><figcaption>SAM3 masks, boxes, centroids</figcaption></figure></div>'
        f'<table id="tracktable"><thead><tr><th>Track / Label</th><th>Box x1,y1,x2,y2</th><th>Centroid x,y</th><th>Area (px)</th><th>Shift 5f (px)</th></tr></thead><tbody></tbody></table>'
        f'<h3>Image-plane centroid displacement (5-frame shift)</h3>{"".join(svg)}<div class="controls">{legend}</div></section>'
    )
    js_block = (
        f"const frames={js(frames)};const rows={js(rows)};const trackLabels={js(display_list)};"
        f"const colors={js(TRACK_COLORS)};const fps={fps};\n"
        "const slider=document.getElementById('slider');\n"
        "function show(){const f=Number(slider.value);"
        "document.getElementById('framelabel').textContent=`Frame ${f}/${frames.length-1} · ${(f/fps).toFixed(2)} s`;"
        "document.getElementById('rawframe').src=frames[f].raw;"
        "document.getElementById('maskframe').src=frames[f].overlay;"
        "const tbody=document.querySelector('#tracktable tbody');tbody.replaceChildren();"
        "for(const r of (rows[f]||[])){const tr=document.createElement('tr');"
        "const vals=[`${r.object_id} · ${trackLabels[r.track]||''}`,r.bbox_xyxy.join(', '),r.centroid_xy.map(v=>v.toFixed(2)).join(', '),r.area,r.shift5??'—'];"
        "vals.forEach((v,i)=>{const td=document.createElement('td');td.textContent=v;if(i===0)td.style.color=colors[r.track%colors.length];tr.append(td)});"
        "tbody.append(tr)}"
        "const x=45+815*f/Math.max(frames.length-1,1);const line=document.getElementById('cursor');line.setAttribute('x1',x);line.setAttribute('x2',x);}\n"
        "function step(d){slider.value=Math.max(0,Math.min(frames.length-1,Number(slider.value)+d));show()}\n"
        "function jump(f){slider.value=f;show();document.getElementById('frames').scrollIntoView({behavior:'smooth'})}\n"
        "function syncVideo(){slider.value=Math.min(frames.length-1,Math.round(document.getElementById('sourcevideo').currentTime*fps));show()}\n"
        "slider.addEventListener('input',show);show();\n"
    )
    return section_html, js_block


def render_diagnostic_html(
    archive_path: pathlib.Path,
    output_path: pathlib.Path,
    *,
    baseline_archive: Optional[pathlib.Path] = None,
    assert_08b_baseline: bool = False,
) -> Dict[str, Any]:
    run = load_physmind_run(archive_path)
    baseline: Optional[Dict[str, Any]] = None
    if baseline_archive is not None and pathlib.Path(baseline_archive).exists():
        baseline = load_physmind_run(pathlib.Path(baseline_archive))

    if assert_08b_baseline:
        assert run["run_format"] == "08b_legacy", f"Expected 08b_legacy format, got {run['run_format']}"
        assert len(run["questions"]) == 16
        assert run["classification"]["classification"] == "direct_fallback_only"
        exact_ok = sum(1 for q in run["questions"] if q.get("is_correct"))
        assert exact_ok == 10, f"Expected 10/16 exact in 08b baseline, got {exact_ok}"

    qs = run["questions"]
    metrics = run["metrics"]
    cls_info = run["classification"]
    exact_correct = sum(1 for q in qs if q.get("is_correct") is True)
    exact_total = len(qs)
    mc_correct = sum(
        1 for q in qs for c in (q.get("choices") or []) if c.get("is_correct") is True
    )
    mc_total = sum(len(q.get("choices") or []) for q in qs)

    base_by_qid = {q["question_id"]: q for q in (baseline["questions"] if baseline else [])}
    base_exact = (
        sum(1 for q in baseline["questions"] if q.get("is_correct") is True)
        if baseline
        else None
    )

    # Track labels: ALWAYS use real VLM track labels from sam3_video_track_labels.json when present!
    real_labels_by_tid: Dict[str, Dict[str, Any]] = {}
    tl_payload = run.get("track_labels")
    if isinstance(tl_payload, dict) and isinstance(tl_payload.get("track_labels"), list):
        for item in tl_payload["track_labels"]:
            if isinstance(item, dict) and item.get("track_id"):
                real_labels_by_tid[str(item["track_id"])] = item

    tracks = run.get("tracks") or {}
    tids = sorted((tracks.get("tracks_by_object") or {}).keys()) or sorted(real_labels_by_tid.keys())
    track_display_names: Dict[str, str] = {}
    for tid in tids:
        if tid in real_labels_by_tid:
            lbl = real_labels_by_tid[tid]
            app = lbl.get("appearance") or {}
            track_display_names[tid] = (
                f"{lbl.get('description', tid)} "
                f"[{lbl.get('geometry_type', '?')} · {app.get('color', '?')} · {app.get('material', '?')}]"
            )
        elif run["run_format"] == "08b_legacy" and tid in LEGACY_08B_MANUAL_IDS:
            track_display_names[tid] = LEGACY_08B_MANUAL_IDS[tid]
        else:
            track_display_names[tid] = f"{tid} (unlabeled — VLM track labeling did not complete)"

    with ArtifactStore(archive_path) as store:
        frame_section_html, frame_js = _build_frame_explorer(store, run, track_display_names)

        # Track cards
        track_cards: List[str] = []
        for idx, tid in enumerate(tids):
            color = TRACK_COLORS[idx % len(TRACK_COLORS)]
            detections = (tracks.get("tracks_by_object") or {}).get(tid) or []
            frame_indices = sorted(int(d["frame_index"]) for d in detections if "frame_index" in d)
            span_text = (
                f"{len(frame_indices)} detections · frames {frame_indices[0]}–{frame_indices[-1]}"
                if frame_indices
                else "no frame records"
            )
            lbl = real_labels_by_tid.get(tid)
            if lbl:
                app = lbl.get("appearance") or {}
                label_block = (
                    f'<p><b>VLM Label:</b> {esc(lbl.get("description"))} '
                    f'<span class="badge good">{esc(lbl.get("geometry_type"))}</span> '
                    f'<span class="badge muted-badge">{esc(app.get("color"))} / {esc(app.get("material"))}</span></p>'
                    f'<p class="muted mono">conf={esc(lbl.get("confidence"))} · '
                    f'false_positive_suggestion={esc(lbl.get("vlm_false_positive_suggestion"))} · '
                    f'reason={esc(lbl.get("reason"))}</p>'
                )
            else:
                label_block = f'<p class="warn">{esc(track_display_names[tid])}</p>'

            media_figs: List[str] = []
            sel_member = store.find_one(f"/label_inputs/{tid}/selected_frame.png")
            rep_member = store.find_one(f"/label_inputs/{tid}/representative_overlay.jpg")
            if rep_member is None:
                rep_member = store.find_one(f"/label_inputs/{tid}/representative_overlay.png")
            if sel_member:
                media_figs.append(
                    f'<figure><img src="{data_url(store.read_bytes(sel_member), "image/png")}"><figcaption>Selected frame</figcaption></figure>'
                )
            if rep_member:
                mime = "image/png" if rep_member.endswith(".png") else "image/jpeg"
                media_figs.append(
                    f'<figure><img src="{data_url(store.read_bytes(rep_member), mime)}"><figcaption>Representative overlay (VLM input)</figcaption></figure>'
                )
            vid_member = store.find_one(f"/{tid}_overlay.mp4")
            vid_html = (
                f'<video controls preload="metadata" src="{data_url(store.read_bytes(vid_member), "video/mp4")}"></video>'
                if vid_member
                else ""
            )
            imgs_html = f'<div class="twocol">{"".join(media_figs)}</div>' if media_figs else ""
            track_cards.append(
                f'<div class="trackcard"><h3 style="color:{color}">{esc(tid)}</h3>'
                f"{label_block}<p class=\"muted\">{esc(span_text)}</p>{imgs_html}{vid_html}</div>"
            )

        # 3D / Physics / Rollout debug videos (excluding source video and SAM3 track overlays)
        sim_videos_html: List[str] = []
        for mp4_name in run["debug_videos"]:
            if "video_validation/" in mp4_name or "_overlay.mp4" in mp4_name:
                continue
            sim_videos_html.append(
                f'<figure><video controls preload="metadata" src="{data_url(store.read_bytes(mp4_name), "video/mp4")}"></video>'
                f'<figcaption class="mono">{esc(mp4_name)}</figcaption></figure>'
            )

    # Pipeline stage table
    stage_rows = []
    stage_details = []
    for st in run["stages"]:
        stage_rows.append(
            f"<tr><td>{esc(st['title'])}</td><td>{_state_badge(st['state'])}</td>"
            f"<td>{esc(st['detail'])}</td><td class=\"mono\">{esc(st['artifact_path'] or '—')}</td></tr>"
        )
        if st["payload"] is not None:
            compact_payload = (
                {k: v for k, v in st["payload"].items() if k not in ("tracks", "tracks_by_object")}
                if st["id"] == "sam3_video_tracks" and isinstance(st["payload"], dict)
                else st["payload"]
            )
            stage_details.append(details(f"Artifact: {st['title']} ({st['artifact_path']})", jpre(compact_payload)))

    # Score breakdown table
    score_rows = []
    for kind in ("descriptive", "explanatory", "predictive", "counterfactual"):
        m = metrics.get(kind) if kind == "descriptive" else (metrics.get("multiple_choice") or {}).get(kind)
        if not isinstance(m, dict) or not m.get("total_questions"):
            continue
        tot = m["total_questions"]
        hit = m["correct_questions"]
        opt = (
            "—"
            if kind == "descriptive"
            else f"{m['correct_options']}/{m['total_options']} ({m['per_option_accuracy']:.1%})"
        )
        base_cell = "—"
        if baseline:
            bm = (
                baseline["metrics"].get(kind)
                if kind == "descriptive"
                else (baseline["metrics"].get("multiple_choice") or {}).get(kind)
            )
            if isinstance(bm, dict) and bm.get("total_questions"):
                base_cell = f"{bm['correct_questions']}/{bm['total_questions']} ({bm['correct_questions']/bm['total_questions']:.1%})"
        score_rows.append(
            f"<tr><td>{esc(kind)}</td><td>{hit}/{tot}</td><td>{hit/tot:.1%}</td><td>{opt}</td><td>{base_cell}</td></tr>"
        )

    # VLM call summary table
    call_rows = []
    for c in run["calls"]:
        usage = c.get("usage") or {}
        elapsed = f"{float(c['elapsed_sec']):.2f}s" if c.get("elapsed_sec") is not None else "—"
        vram = f"{float(c['peak_vram_gib']):.2f} GiB" if c.get("peak_vram_gib") is not None else "—"
        call_rows.append(
            f"<tr><td class=\"mono\">{esc(c['id'])}</td><td>{esc(c.get('stage'))}</td>"
            f"<td>{esc(c.get('question_id') if c.get('question_id') is not None else 'scene')}</td>"
            f"<td>{esc(c.get('image_count', 0))}</td><td>{elapsed}</td><td>{vram}</td>"
            f"<td>{esc(usage.get('prompt_tokens', '—'))}/{esc(usage.get('completion_tokens', '—'))}</td>"
            f"<td>{esc(c.get('status'))}</td></tr>"
        )

    # Vertical per-question articles
    q_articles = []
    for q in qs:
        qid = q["question_id"]
        is_ok = q.get("is_correct")
        status_str = "correct" if is_ok is True else ("wrong" if is_ok is False else str(q.get("status") or "unknown"))
        status_cls = "good" if is_ok is True else ("bad" if is_ok is False else "warn")

        backend = q.get("backend") or "unknown"
        if q.get("fallback_used"):
            route_badge = '<span class="badge warn">DIRECT FALLBACK</span>'
        elif q.get("direct_fallback_blocked"):
            route_badge = '<span class="badge bad">FALLBACK BLOCKED (STRICT)</span>'
        elif backend == "answer.vlm_tools":
            route_badge = '<span class="badge good">WORLD-MODEL · answer.vlm_tools</span>'
        else:
            route_badge = f'<span class="badge muted-badge">{esc(backend)}</span>'

        # 08b vs 08c comparison badge
        diff_key = "none"
        diff_badge = ""
        if qid in base_by_qid:
            bq = base_by_qid[qid]
            b_ok = bq.get("is_correct")
            if b_ok is False and is_ok is True:
                diff_key = "improved"
                diff_badge = f'<span class="badge good">IMPROVED vs 08b (was {esc(bq.get("prediction"))})</span>'
            elif b_ok is True and is_ok is False:
                diff_key = "regressed"
                diff_badge = f'<span class="badge bad">REGRESSED vs 08b (was {esc(bq.get("prediction"))})</span>'
            else:
                diff_key = "same"
                diff_badge = f'<span class="badge muted-badge">SAME vs 08b ({esc(bq.get("prediction"))})</span>'

        if q.get("choices"):
            c_rows = []
            for ch in q["choices"]:
                c_cls = "good" if ch.get("is_correct") else "bad"
                c_rows.append(
                    f"<tr><td>{esc(ch.get('choice_letter'))}</td><td>{esc(ch.get('choice'))}</td>"
                    f"<td>{esc(ch.get('prediction'))}</td><td>{esc(ch.get('expected_answer'))}</td>"
                    f"<td class=\"{c_cls}\">{'Correct' if ch.get('is_correct') else 'Wrong'}</td></tr>"
                )
            ans_html = (
                "<table><thead><tr><th>Option</th><th>Statement</th><th>Prediction</th><th>GT</th><th>Result</th></tr></thead>"
                f"<tbody>{''.join(c_rows)}</tbody></table>"
            )
        else:
            ans_html = (
                f'<div class="answers">'
                f'<span>Prediction <b>{esc(q.get("prediction"))}</b></span>'
                f'<span>Ground truth <b>{esc(q.get("expected_answer"))}</b></span>'
                f"</div>"
            )

        reason_html = (
            f'<p><b>Reasoning:</b> {esc(q["reasoning_summary"])}</p>'
            if q.get("reasoning_summary")
            else ""
        )
        err_html = (
            f'<p class="bad mono">Error: {esc(q["error_message"])}</p>'
            if q.get("error_message")
            else ""
        )
        art_links = []
        if q.get("final_answer_path"):
            art_links.append(f"final_answer: <code>{esc(q['final_answer_path'])}</code>")
        if q.get("trajectory_path"):
            art_links.append(f"trajectory: <code>{esc(q['trajectory_path'])}</code>")
        art_line = f'<p class="muted mono">{" · ".join(art_links)}</p>' if art_links else ""

        calls_block = "".join(_call_details_html(c) for c in q.get("matched_calls") or [])
        extra_details = []
        if q.get("trajectory"):
            extra_details.append(details("Query-conditioned physical rollout (trajectory.json)", jpre(q["trajectory"])))
        if q.get("final_answer"):
            extra_details.append(details("Final answer artifact (final_answer.json)", jpre(q["final_answer"])))
        if q.get("trace_event"):
            extra_details.append(details("Trace event", jpre(q["trace_event"])))

        q_articles.append(
            f'<article id="q{qid}" data-status="{esc(status_str)}" data-type="{esc(q["question_type"])}" data-diff="{diff_key}">'
            f'<div class="qhead"><span>Q{qid:02d} · {esc(q["question_type"])}</span>'
            f'<b class="{status_cls}">{esc(status_str.upper())}</b>{route_badge}{diff_badge}</div>'
            f'<h3>{esc(q["question"])}</h3>'
            f"{ans_html}{reason_html}{err_html}{art_line}{calls_block}{''.join(extra_details)}"
            "</article>"
        )

    # Stats cards
    exact_pct = f"{(exact_correct / exact_total):.1%}" if exact_total else "—"
    mc_pct = f"{(mc_correct / mc_total):.1%}" if mc_total else "—"
    delta_card = ""
    if base_exact is not None:
        delta = exact_correct - base_exact
        sign = "+" if delta > 0 else ""
        d_cls = "good" if delta > 0 else ("bad" if delta < 0 else "")
        delta_card = f'<div class="stat">Delta vs 08b baseline<b class="{d_cls}">{sign}{delta}</b><span>08b: {base_exact}/{len(baseline["questions"])}</span></div>'

    style = """
:root{color-scheme:dark;--bg:#111821;--panel:#19242f;--border:#314352;--text:#e6edf4;--muted:#a9bac9;--green:#68dba0;--red:#ff8a91;--amber:#ffd27b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,sans-serif}
main{width:min(1340px,96vw);margin:auto;padding:28px 0 80px}
header{border-bottom:1px solid var(--border);padding-bottom:18px}
h1{font-size:30px;margin:0}h2{font-size:22px;margin:30px 0 12px}h3{font-size:17px;margin:8px 0}
p{margin:7px 0 12px}a{color:#9ccfff}nav{display:flex;flex-wrap:wrap;gap:14px;margin-top:14px}
section,.card,article,.trackcard{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:18px;margin:12px 0}
section h2:first-child{margin-top:0}
.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
.stat{border:1px solid var(--border);border-radius:8px;padding:14px;background:#101b25}
.stat b{display:block;font-size:26px;line-height:1.2;margin-top:8px}
.good{color:var(--green)}.bad{color:var(--red)}.warn{color:var(--amber)}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--border);background:#101b25}
.badge.good{border-color:#2e6f52;background:#133126;color:var(--green)}
.badge.bad{border-color:#7d393f;background:#3a1c20;color:var(--red)}
.badge.warn{border-color:#7d6029;background:#362a14;color:var(--amber)}
.badge.muted-badge{color:var(--muted)}
.banner{padding:14px 16px;border-radius:8px;margin:16px 0;border:1px solid var(--border)}
.banner-good{border-color:#2e6f52;background:#133126}
.banner-warn{border-color:#8a6b2d;background:#352a15}
.banner-bad{border-color:#925b45;background:#412a27}
.muted,figcaption,.mono{color:var(--muted)}
.mono,pre,code{font:13px/1.5 ui-monospace,Consolas,monospace}
table{border-collapse:collapse;width:100%;margin:10px 0}
td,th{text-align:left;padding:8px 10px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:#adc1d3;font-size:12px;text-transform:uppercase}
.twocol,.trackgrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.trackgrid .trackcard{margin:0}
figure{margin:0}img,video{display:block;width:100%;height:auto;border-radius:6px;background:#0d131b}
figcaption{font-size:12px;padding-top:4px}
details{border-top:1px solid var(--border);margin:8px 0;padding:8px 0}
summary{cursor:pointer;color:#abd4fa}
pre{background:#0d151e;border-radius:6px;padding:12px;overflow:auto;max-height:420px;white-space:pre-wrap;overflow-wrap:anywhere}
button,select{background:#24384b;color:var(--text);border:1px solid #46637a;border-radius:6px;padding:7px 12px;cursor:pointer}
button:hover{background:#36516b}
input[type=range]{width:100%;accent-color:#7bb6ed}
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.qhead,.answers{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.qhead span:first-child{color:#acc1d4;margin-right:auto}
.answers span{display:flex;gap:10px;background:#101b25;padding:8px 12px;border-radius:6px}
article[hidden]{display:none}svg{width:100%;height:auto}
@media(max-width:820px){.twocol,.trackgrid{grid-template-columns:1fr}}
"""

    scene_label = f"scene {run['scene_index']}" if run["scene_index"] is not None else run["source_name"]
    sim_section = (
        '<section id="simulation"><h2>3D reconstruction, physics & rollout videos</h2>'
        + (
            f'<div class="twocol">{"".join(sim_videos_html)}</div>'
            if sim_videos_html
            else '<p class="muted">No 3D/simulation MP4 videos recorded in this archive.</p>'
        )
        + "</section>"
    )

    body = f"""<main>
<header>
  <h1>PhysMind Diagnostic · CLEVRER {esc(scene_label)}</h1>
  <p class="muted">Source: {esc(run['source_name'])} · Format: {esc(run['run_format'])} · CRC OK: {esc(run['crc_ok'])}</p>
  <nav>
    <a href="#results">Results</a>
    <a href="#pipeline">Pipeline stages</a>
    <a href="#frames">Frame explorer</a>
    <a href="#tracks">SAM3 tracks & labels</a>
    <a href="#simulation">3D / Physics / Rollouts</a>
    <a href="#vlm-calls">Local VLM trace ({len(run['calls'])})</a>
    <a href="#questions">All questions ({len(qs)})</a>
    <a href="#inventory">Artifact inventory</a>
  </nav>
</header>
{_banner_html(run)}
<section id="results">
  <h2>Results & Run Classification</h2>
  <div class="summary">
    <div class="stat">Questions processed<b>{exact_total}</b></div>
    <div class="stat">Exact accuracy<b>{exact_pct}</b><span>{exact_correct} / {exact_total}</span></div>
    <div class="stat">World-model answers<b class="{'good' if cls_info['world_model_ok_count'] > 0 else 'bad'}">{cls_info['world_model_ok_count']}/{exact_total}</b><span>Fallback: {cls_info['direct_fallback_count']} · Blocked: {cls_info['direct_fallback_blocked_count']}</span></div>
    <div class="stat">Multiple-choice options<b>{mc_pct}</b><span>{mc_correct} / {mc_total}</span></div>
    {delta_card}
  </div>
  <table>
    <thead><tr><th>Question type</th><th>Correct</th><th>Exact accuracy</th><th>Per-option accuracy</th><th>08b baseline</th></tr></thead>
    <tbody>{''.join(score_rows) or '<tr><td colspan="5" class="muted">No metrics.json breakdown available</td></tr>'}</tbody>
  </table>
</section>
<section id="pipeline">
  <h2>Pipeline stages</h2>
  <p class="muted">Each stage explicitly distinguishes <b>OK</b>, <b>STAGE FAILED</b>, <b>MISSING ARTIFACT</b>, and <b>NOT REQUIRED BY ROUTE</b>.</p>
  <table>
    <thead><tr><th>Stage</th><th>Status</th><th>Detail</th><th>Artifact path</th></tr></thead>
    <tbody>{''.join(stage_rows)}</tbody>
  </table>
  {details('World modeling failure record', jpre(run['world_modeling_failure'])) if run['world_modeling_failure'] else ''}
  {''.join(stage_details)}
  {details('Run config (run_config.json)', jpre(run['run_config'])) if run['run_config'] else ''}
  {details('Manifest snapshot', jpre(run['manifest_snapshot'])) if run['manifest_snapshot'] else ''}
</section>
{frame_section_html}
<section id="tracks">
  <h2>SAM3 tracks & VLM semantic labels</h2>
  <p class="muted">{'Showing real VLM labels from sam3_video_track_labels.json.' if real_labels_by_tid else 'sam3_video_track_labels.json absent — no model semantic labels available.'}</p>
  <div class="trackgrid">{''.join(track_cards) or '<p class="muted">No SAM3 tracks found in archive.</p>'}</div>
</section>
{sim_section}
<section id="vlm-calls">
  <h2>VLM call trace ({len(run['calls'])} calls)</h2>
  <table>
    <thead><tr><th>Call ID</th><th>Stage</th><th>Question</th><th>Images</th><th>Elapsed</th><th>Peak VRAM</th><th>Tokens in/out</th><th>Status</th></tr></thead>
    <tbody>{''.join(call_rows) or '<tr><td colspan="8" class="muted">No VLM trace records found.</td></tr>'}</tbody>
  </table>
  {''.join(details(f"Call {c['id']} ({c.get('stage')})", _call_details_html(c)) for c in run['calls'][:40])}
</section>
<section id="questions">
  <h2>All {len(qs)} questions</h2>
  <div class="controls">
    <label>Result <select id="filter"><option value="all">All</option><option value="wrong">Wrong only</option><option value="correct">Correct only</option></select></label>
    <label>Type <select id="typefilter"><option value="all">All</option><option value="descriptive">descriptive</option><option value="explanatory">explanatory</option><option value="predictive">predictive</option><option value="counterfactual">counterfactual</option></select></label>
    <label>Diff vs 08b <select id="difffilter"><option value="all">All</option><option value="improved">Improved</option><option value="regressed">Regressed</option><option value="same">Same</option></select></label>
    <span id="shown" class="muted"></span>
  </div>
  {''.join(q_articles)}
</section>
<section id="inventory">
  <h2>Artifact inventory ({len(run['inventory'])} files)</h2>
  {details('Metrics JSON', jpre(metrics)) if metrics else ''}
  {details('File listing', pre(chr(10).join(f'{sz:>10}  {name}' for name, sz in run['inventory'])))}
</section>
</main>"""

    filter_js = f"""
function filterQuestions() {{
  let shown = 0;
  const s = document.getElementById('filter').value;
  const t = document.getElementById('typefilter').value;
  const d = document.getElementById('difffilter').value;
  document.querySelectorAll('#questions article').forEach(a => {{
    const hide = (s !== 'all' && a.dataset.status !== s)
      || (t !== 'all' && a.dataset.type !== t)
      || (d !== 'all' && a.dataset.diff !== d);
    a.hidden = hide;
    if (!hide) shown++;
  }});
  document.getElementById('shown').textContent = `${{shown}} / {len(qs)} shown`;
}}
document.getElementById('filter').addEventListener('change', filterQuestions);
document.getElementById('typefilter').addEventListener('change', filterQuestions);
document.getElementById('difffilter').addEventListener('change', filterQuestions);
filterQuestions();
"""

    html_doc = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>PhysMind {esc(scene_label)} — Diagnostic Review</title>"
        f"<style>{style}</style></head><body>{body}"
        f"<script>{frame_js}\n{filter_js}</script></body></html>"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return {
        "output_path": str(output_path),
        "bytes": output_path.stat().st_size,
        "run_format": run["run_format"],
        "classification": cls_info,
        "questions": exact_total,
        "exact_correct": exact_correct,
        "calls": len(run["calls"]),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate offline HTML diagnostic review for PhysMind 08b / 08c runs.")
    parser.add_argument(
        "--archive",
        "--zip",
        dest="archive",
        type=pathlib.Path,
        default=ROOT / "notebooks_results/physmind/physmind_qwen_10000_zy6k0uxo.zip",
        help="Path to PhysMind ZIP archive or extracted run directory.",
    )
    parser.add_argument(
        "--baseline-archive",
        type=pathlib.Path,
        default=None,
        help="Optional 08b baseline ZIP archive for side-by-side comparison.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=ROOT / "visualization/PhysMind_10000_diagnostic.html",
        help="Output HTML file path.",
    )
    parser.add_argument(
        "--assert-08b-baseline",
        action="store_true",
        help="Enforce strict 08b baseline regression assertions (16 questions, 10/16 exact, 16/16 fallback).",
    )
    args = parser.parse_args(argv)

    summary = render_diagnostic_html(
        archive_path=args.archive,
        output_path=args.output,
        baseline_archive=args.baseline_archive,
        assert_08b_baseline=args.assert_08b_baseline,
    )
    print(
        f"Wrote {summary['output_path']} ({summary['bytes']:,} bytes); "
        f"format={summary['run_format']}; classification={summary['classification']['classification']}; "
        f"{summary['exact_correct']}/{summary['questions']} exact; {summary['calls']} VLM calls."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
