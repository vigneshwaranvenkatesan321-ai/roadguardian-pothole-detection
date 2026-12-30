"""Run: python test_app.py <image>   (checks every endpoint)"""
import sys, tempfile
from pathlib import Path
import cv2
from fastapi.testclient import TestClient
from app import app

c, img = TestClient(app), Path(sys.argv[1])
post = lambda url, b: c.post(url, files={"file": ("x", b)})
assert c.get("/health").json()["status"] == "ok" and c.get("/").status_code == 200
r = post("/detect/image", img.read_bytes()); assert r.status_code == 200; print("image:", r.json())
r = post("/detect/image/annotated", img.read_bytes()); assert r.headers["content-type"] == "image/jpeg"
assert post("/detect/image", b"junk").status_code == 400 and post("/detect/video", b"junk").status_code == 400
f = cv2.imread(str(img))
with tempfile.TemporaryDirectory() as d:
    p = str(Path(d) / "v.mp4"); w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, f.shape[1::-1])
    for _ in range(20): w.write(f)
    w.release(); r = post("/detect/video", Path(p).read_bytes())
assert r.status_code == 200 and r.json()["frames"] == 20; print("video:", r.json()["frames_with_potholes"], "of", r.json()["frames_checked"])
print("SERVICE OK")
