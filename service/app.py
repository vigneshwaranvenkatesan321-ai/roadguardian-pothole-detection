"""RoadGuardian detection service: upload a photo or video, get pothole boxes and confidence.

Run from this folder:  python -m uvicorn app:app --host 127.0.0.1 --port 8000
"""
import os, tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("RG_WEIGHTS", HERE.parent / "models/best.pt"))
MAX_BYTES = 200 * 1024 * 1024
model = YOLO(WEIGHTS)
IMGSZ = int(os.environ.get("RG_IMGSZ", 640))
app = FastAPI(title="RoadGuardian")
Conf = Query(0.25, ge=0.01, le=1)


def boxes(result):
    return [{"box": [round(v, 1) for v in b.xyxy[0].tolist()], "confidence": round(float(b.conf), 4)}
            for b in result.boxes]


async def read(file):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 200 MB")
    return data


async def predict_image(file, conf):
    raw = np.frombuffer(await read(file), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if img is None:
        raise HTTPException(400, "Not a readable image")
    return img, model.predict(img, conf=conf, imgsz=IMGSZ, verbose=False)[0]


@app.get("/health")
def health():
    return {"status": "ok", "weights": WEIGHTS.name, "classes": model.names}


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), conf: float = Conf):
    img, r = await predict_image(file, conf)
    found = boxes(r)
    return {"width": img.shape[1], "height": img.shape[0], "count": len(found), "potholes": found}


@app.post("/detect/image/annotated")
async def annotated(file: UploadFile = File(...), conf: float = Conf):
    _, r = await predict_image(file, conf)
    return Response(cv2.imencode(".jpg", r.plot())[1].tobytes(), media_type="image/jpeg",
                    headers={"X-Pothole-Count": str(len(r.boxes))})


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...), conf: float = Conf, every: int = Query(10, ge=1, le=300)):
    """Checks one frame in every `every` frames."""
    data = await read(file)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "video"
        path.write_bytes(data)
        cap = cv2.VideoCapture(str(path))
        try:
            fps, n, out = cap.get(cv2.CAP_PROP_FPS) or 0, 0, []
            while cap.grab():
                if n % every == 0:
                    ok, frame = cap.retrieve()
                    if ok:
                        found = boxes(model.predict(frame, conf=conf, imgsz=IMGSZ, verbose=False)[0])
                        if found:
                            out.append({"frame": n, "seconds": round(n / fps, 2) if fps else None, "potholes": found})
                n += 1
        finally:
            cap.release()
    if n == 0:
        raise HTTPException(400, "Not a readable video")
    return {"frames": n, "frames_checked": (n + every - 1) // every, "frames_with_potholes": len(out), "detections": out}


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><meta name=viewport content="width=device-width"><title>RoadGuardian</title>
<style>body{font:16px system-ui;max-width:760px;margin:40px auto;padding:0 16px}img{max-width:100%;margin-top:16px}</style>
<h1>RoadGuardian</h1><p>Choose a road photo to find potholes.</p><label>Photo <input id=f type=file accept=image/*></label>
<p id=m role=status></p><img id=o alt="" hidden>
<script>f.onchange=async()=>{if(!f.files[0])return;m.textContent="Checking...";const d=new FormData();d.append("file",f.files[0]);
try{const r=await fetch("/detect/image/annotated",{method:"POST",body:d});if(!r.ok){m.textContent=(await r.json()).detail;return}
o.src=URL.createObjectURL(await r.blob());o.hidden=false;m.textContent="Potholes found: "+r.headers.get("X-Pothole-Count")}
catch(e){m.textContent="The service did not answer."}}</script>"""
