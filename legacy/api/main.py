"""Demo backend: upload a clip, draw a perimeter, type rules, get flagged segments.

    uvicorn api.main:app --port 8000

Jobs run one at a time in a background thread (the GPU holds one LVLM).
The built frontend (web/dist) is served at / when present.
"""
import json
import os
import queue
import threading
import uuid
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.video import extract_frames, segments
from eval.metrics import alerts_from_scores
from gate.roi import ROI

ROOT = Path(__file__).resolve().parents[1]
JOBS_DIR = ROOT / "results" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Intrusion AnyAnomaly demo")
jobs = {}
work = queue.Queue()
_models = {}


def _load_models():
    if not _models:
        from core.scorer import AnyAnomalyScorer
        from gate.tracker_gate import TrackerGate
        _models["gate"] = TrackerGate()
        _models["scorer"] = AnyAnomalyScorer()
    return _models["gate"], _models["scorer"]


def _save(job):
    with open(JOBS_DIR / job["id"] / "job.json", "w") as f:
        json.dump(job, f)


def _run(job):
    d = JOBS_DIR / job["id"]
    job["status"] = "extracting"
    frame_paths, fps = extract_frames(str(d / job["video"]), str(d / "frames"))
    segs = segments(frame_paths, 24)
    job.update(fps=fps, seg_seconds=24 / fps, n_segments=len(segs), segments=[])

    job["status"] = "loading models"
    gate, scorer = _load_models()
    roi = ROI(job["polygon"])
    h, w = cv2.imread(frame_paths[0]).shape[:2]

    passes = [True] * len(segs)
    if job["use_gate"]:
        job["status"] = "tracking"
        tracks, _ = gate.track(frame_paths)
        passes = [gate.check_segment(t, roi, w, h)[0] for t in segments(tracks, 24)]

    job["status"] = "scoring"
    for i, seg in enumerate(segs):
        entry = {"index": i, "start_s": i * job["seg_seconds"], "gated": not passes[i],
                 "score": 0.0, "rule": None, "reason": "no person or vehicle inside the perimeter"}
        if passes[i]:
            r = scorer.score_segment(seg, job["rules"])
            imgs = r.pop("images")
            img_dir = d / "seg" / str(i)
            img_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_dir / "key.jpg"), cv2.imread(imgs["key"]))
            imgs["pc"].save(img_dir / "pc.jpg")
            imgs["tc"].save(img_dir / "tc.jpg")
            entry.update({k: r[k] for k in ("score", "key", "pc", "tc", "rule", "reason")})
        job["segments"].append(entry)
        job["progress"] = (i + 1) / len(segs)
    job["alerts"] = alerts_from_scores([s["score"] for s in job["segments"]], job["threshold"], job["seg_seconds"])
    job["status"] = "done"


def _worker():
    while True:
        job = work.get()
        try:
            _run(job)
        except Exception as e:  # surface the error to the UI instead of killing the worker
            job["status"], job["error"] = "error", repr(e)
        _save(job)


threading.Thread(target=_worker, daemon=True).start()


@app.post("/jobs")
async def create_job(
    video: UploadFile = File(...),
    polygon: str = Form(..., description='JSON [[x, y], ...] in 0-1 coordinates'),
    rules: str = Form(..., description="JSON list of rule strings"),
    threshold: float = Form(0.5),
    use_gate: bool = Form(True),
):
    try:
        poly, rule_list = json.loads(polygon), [r.strip() for r in json.loads(rules) if r.strip()]
        ROI(poly)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, f"bad polygon or rules: {e}")
    if not rule_list:
        raise HTTPException(400, "at least one rule is required")

    job_id = uuid.uuid4().hex[:12]
    d = JOBS_DIR / job_id
    d.mkdir()
    name = "input" + (Path(video.filename or "").suffix or ".mp4")
    with open(d / name, "wb") as f:
        while chunk := await video.read(1 << 20):
            f.write(chunk)
    job = {"id": job_id, "video": name, "polygon": poly, "rules": rule_list, "threshold": threshold,
           "use_gate": use_gate, "status": "queued", "progress": 0.0}
    jobs[job_id] = job
    work.put(job)
    return {"id": job_id}


def _get(job_id):
    if job_id in jobs:
        return jobs[job_id]
    p = JOBS_DIR / job_id / "job.json"  # finished jobs survive a restart (cached examples)
    if p.exists():
        jobs[job_id] = json.loads(p.read_text())
        return jobs[job_id]
    raise HTTPException(404, "no such job")


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    return _get(job_id)


@app.get("/jobs/{job_id}/video")
def get_video(job_id: str):
    return FileResponse(JOBS_DIR / job_id / _get(job_id)["video"])


@app.get("/jobs/{job_id}/frames/{seg}/{kind}")
def get_frame(job_id: str, seg: int, kind: str):
    if kind not in ("key", "pc", "tc"):
        raise HTTPException(404)
    p = JOBS_DIR / _get(job_id)["id"] / "seg" / str(seg) / f"{kind}.jpg"
    if not p.exists():
        raise HTTPException(404, "segment was gated or not scored yet")
    return FileResponse(p)


web = ROOT / "web" / "dist"
if web.exists():
    app.mount("/", StaticFiles(directory=web, html=True), name="web")
