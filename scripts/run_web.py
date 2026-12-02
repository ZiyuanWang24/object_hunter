"""Browser dashboard for ObjectHunter.

The models stay on the Windows host. Camera mode ``auto`` prefers frames
uploaded by an iPad browser and falls back to the PC camera or simulation
source when no browser camera is available.
"""

from __future__ import annotations

import argparse
import hmac
import html
import json
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import yaml

try:
    import cv2
    _CV2_IMPORT_ERROR = None
except ImportError as exc:
    # Keep the HTTP control plane available so a remote health check can
    # report a useful dependency error instead of refusing the TCP port.
    cv2 = None
    _CV2_IMPORT_ERROR = exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from objecthunter.geometry import HomographyCalibrator
from objecthunter.association import bbox_iou, gallery_similarity
from objecthunter.types import Lifecycle


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="theme-color" content="#111827">
  <title>ObjectHunter</title>
  <style>
    :root { color-scheme: dark; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #111827; color: #f9fafb; }
    main { max-width: 1180px; margin: 0 auto; padding: 16px; }
    header { display: flex; align-items: baseline; gap: 12px; margin-bottom: 14px; }
    h1 { margin: 0; font-size: clamp(24px, 5vw, 34px); }
    .subtitle { color: #9ca3af; font-size: 14px; }
    .controls, .card { background: #1f2937; border-radius: 12px; padding: 14px; }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    label { font-weight: 600; }
    input, select { min-width: 150px; padding: 10px 12px; border: 1px solid #4b5563; border-radius: 8px; background: #111827; color: white; font-size: 16px; }
    button { border: 0; border-radius: 8px; padding: 10px 14px; color: white; font-weight: 600; font-size: 15px; cursor: pointer; }
    button.start { background: #16a34a; } button.stop { background: #dc2626; } button.reset { background: #374151; }
    #status { margin-left: auto; color: #fbbf24; min-height: 20px; }
    .grid { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 14px; margin-top: 14px; }
    .video { width: 100%; display: block; background: #030712; border-radius: 8px; min-height: 220px; object-fit: contain; }
    .local-preview { display: none; }
    .card h2 { margin: 0 0 8px; font-size: 16px; letter-spacing: .04em; }
    .location { color: #4ade80; font: 700 28px ui-monospace, SFMono-Regular, Consolas, monospace; margin-bottom: 8px; }
    .lifecycle { color: #fbbf24; font-size: 15px; margin-bottom: 12px; }
    .metrics { color: #d1d5db; font: 13px ui-monospace, SFMono-Regular, Consolas, monospace; line-height: 1.6; }
    .map { width: 100%; display: block; border-radius: 8px; margin-top: 12px; }
    .hint { color: #9ca3af; font-size: 12px; line-height: 1.4; margin: 10px 0 0; }
    .mode-tabs { display: flex; gap: 8px; margin-bottom: 12px; }
    .mode-tabs button { background: #374151; }
    .mode-tabs button.active { background: #2563eb; }
    .benchmark-panel { margin-top: 14px; }
    .benchmark-controls { display: flex; flex-wrap: wrap; align-items: end; gap: 8px; }
    .benchmark-controls label { display: flex; flex-direction: column; gap: 5px; color: #d1d5db; font-size: 12px; }
    .benchmark-controls select { min-width: 190px; }
    .benchmark-controls input[type=checkbox] { width: 18px; height: 18px; accent-color: #2563eb; }
    .benchmark-controls .check { flex-direction: row; align-items: center; padding-bottom: 10px; }
    .benchmark-controls button { background: #2563eb; }
    .benchmark-controls button.secondary { background: #374151; }
    .benchmark-grid { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 14px; margin-top: 14px; }
    .benchmark-frame { width: 100%; display: block; background: #030712; border-radius: 8px; min-height: 260px; object-fit: contain; }
    .benchmark-kpis { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .kpi { background: #111827; border-radius: 8px; padding: 10px; }
    .kpi .value { display: block; margin-top: 4px; color: #4ade80; font: 700 20px ui-monospace, SFMono-Regular, Consolas, monospace; }
    .kpi .label { color: #9ca3af; font-size: 11px; text-transform: uppercase; }
    .benchmark-status { color: #fbbf24; min-height: 20px; margin: 10px 0 0; }
    .progress { width: 100%; accent-color: #2563eb; }
    @media (max-width: 760px) { main { padding: 10px; } header { display: block; } .subtitle { display: block; margin-top: 3px; } #status { width: 100%; margin-left: 0; } .grid { grid-template-columns: 1fr; } .video { min-height: 180px; } }
    @media (max-width: 760px) { .benchmark-grid { grid-template-columns: 1fr; } .benchmark-controls select { min-width: 145px; } }
  </style>
</head>
<body>
  <main>
    <header><h1>ObjectHunter</h1><span class="subtitle">single-object spatial memory</span></header>
    <nav class="mode-tabs"><button id="live-tab" class="active" onclick="showPanel('live')">Live camera</button><button id="benchmark-tab" onclick="showPanel('benchmark')">Benchmark replay</button></nav>
    <section id="live-panel">
    <section class="controls">
      <label for="target">Item to find</label>
      <input id="target" value="cup" autocomplete="off" autocapitalize="none">
      <label for="camera-mode">Camera</label>
      <select id="camera-mode"><option value="auto" selected>Auto</option><option value="ipad">iPad</option><option value="pc">PC / simulation</option></select>
      <button class="start" onclick="startTracking()">Start tracking</button>
      <button class="stop" onclick="post('/api/stop')">Stop</button>
      <button class="reset" onclick="post('/api/reset')">Reset target</button>
      <span id="status">Enter an item and press Start</span>
    </section>
    <section id="auth" class="controls" hidden>
      <label for="token">Access token</label>
      <input id="token" type="password" autocomplete="off" placeholder="Required for public access">
      <button class="reset" onclick="login()">Unlock</button>
    </section>
    <section class="grid">
      <div class="card"><h2>LIVE PERCEPTION</h2><img id="remote-stream" class="video" src="/stream.mjpg" alt="Live annotated camera stream"><video id="local-camera" class="video local-preview" autoplay playsinline muted hidden></video></div>
      <aside class="card">
        <h2>TARGET LOCATION</h2>
        <div id="location" class="location">—</div>
        <div id="lifecycle" class="lifecycle">—</div>
        <div id="metrics" class="metrics">FPS —<br>Latency —<br>GPU —</div>
        <h2 style="margin-top:18px">TOP-DOWN MAP</h2>
        <img id="map" class="map" src="/map.jpg" alt="Top-down target map">
        <p class="hint">Green = observed · Yellow = predicted · Gray = last known. The camera and models remain on the Windows PC.</p>
      </aside>
    </section>
    </section>
    <section id="benchmark-panel" class="benchmark-panel" hidden>
      <section class="card">
        <h2>IMPORT &amp; REPLAY DATASET</h2>
        <div class="benchmark-controls">
          <label>Dataset<select id="benchmark-dataset"></select></label>
          <label>Sequence<select id="benchmark-sequence"></select></label>
          <label>Tracker<select id="benchmark-tracker"><option value="objecthunter">ObjectHunter</option><option value="bytetrack">ByteTrack</option><option value="botsort">BoT-SORT</option></select></label>
          <label class="check"><input id="benchmark-oracle" type="checkbox"> Use ground-truth detections</label>
          <button onclick="loadBenchmark()">Load replay</button>
          <button class="secondary" onclick="benchmarkControl('restart')">Reset replay</button>
          <button class="secondary" onclick="benchmarkControl('play')">Play</button>
          <button class="secondary" onclick="benchmarkControl('pause')">Pause</button>
          <button class="secondary" onclick="benchmarkControl('step')">Step</button>
        </div>
        <div id="benchmark-status" class="benchmark-status">Choose a local dataset and load a sequence.</div>
      </section>
      <section class="benchmark-grid">
        <div class="card"><h2>TRACKING REPLAY</h2><img id="benchmark-frame" class="benchmark-frame" src="/benchmark.mjpg" alt="Benchmark tracking replay"></div>
        <aside class="card">
          <h2>FRAME RESULTS</h2>
          <div class="benchmark-kpis">
            <div class="kpi"><span class="label">Frame</span><span id="benchmark-frame-number" class="value">—</span></div>
            <div class="kpi"><span class="label">Tracks</span><span id="benchmark-tracks" class="value">—</span></div>
            <div class="kpi"><span class="label">Detections</span><span id="benchmark-detections" class="value">—</span></div>
            <div class="kpi"><span class="label">Visible GT</span><span id="benchmark-gt" class="value">—</span></div>
            <div class="kpi"><span class="label">Matched / false</span><span id="benchmark-matched-false" class="value">—</span></div>
            <div class="kpi"><span class="label">Missed GT</span><span id="benchmark-missed" class="value">—</span></div>
            <div class="kpi"><span class="label">Frame F1</span><span id="benchmark-f1" class="value">—</span></div>
            <div class="kpi"><span class="label">Frame recall</span><span id="benchmark-recall" class="value">—</span></div>
            <div class="kpi"><span class="label">Processing FPS</span><span id="benchmark-fps" class="value">—</span></div>
            <div class="kpi"><span class="label">Latency</span><span id="benchmark-latency" class="value">—</span></div>
            <div class="kpi"><span class="label">Cumulative F1</span><span id="benchmark-cumulative-f1" class="value">—</span></div>
            <div class="kpi"><span class="label">IDF1 / switches</span><span id="benchmark-idf1" class="value">—</span></div>
            <div class="kpi"><span class="label">IDTP / FP / FN</span><span id="benchmark-id-counts" class="value">—</span></div>
          </div>
          <p class="hint">Magenta = ground truth · orange = detector output · green = tracked ID · cyan = occluded prediction.</p>
        </aside>
      </section>
    </section>
  </main>
  <script>
    let localStream = null;
    let uploadTimer = null;
    let uploadBusy = false;
    const uploadCanvas = document.createElement('canvas');
    async function post(path, data) {
      const options = { method: 'POST', headers: {'Content-Type': 'application/json'} };
      if (data) options.body = JSON.stringify(data);
      const response = await fetch(path, options);
      const result = await response.json();
      if (result.error) setStatus(result.error);
      else if (result.status) setStatus(result.status);
      return result;
    }
    async function login() {
      const result = await post('/api/login', {token: document.getElementById('token').value});
      if (!result.error) document.getElementById('auth').hidden = true;
    }
    async function prepareCamera() {
      const mode = document.getElementById('camera-mode').value;
      if (mode === 'pc') return;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        if (mode === 'ipad') throw new Error('iPad camera requires HTTPS and camera permission');
        return;
      }
      try {
        if (!localStream) localStream = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'environment', width: {ideal: 640}, height: {ideal: 480}}, audio: false});
        const preview = document.getElementById('local-camera');
        preview.srcObject = localStream;
        // Keep the capture video hidden; the processed stream is the only
        // camera view shown in the dashboard.
        preview.hidden = true;
        document.getElementById('remote-stream').hidden = false;
        await preview.play().catch(() => {});
        if (!preview.videoWidth || !preview.videoHeight) {
          await new Promise(resolve => {
            const ready = () => { preview.removeEventListener('loadedmetadata', ready); resolve(); };
            preview.addEventListener('loadedmetadata', ready, {once: true});
            setTimeout(resolve, 2000);
          });
        }
        await uploadCameraFrame();
        if (!uploadTimer) uploadTimer = setInterval(uploadCameraFrame, 120);
      } catch (error) {
        if (mode === 'ipad') throw error;
        setStatus('iPad camera unavailable; using PC camera');
      }
    }
    async function uploadCameraFrame() {
      if (!localStream || uploadBusy) return false;
      const video = document.getElementById('local-camera');
      if (!video.videoWidth || !video.videoHeight) return false;
      uploadBusy = true;
      uploadCanvas.width = video.videoWidth; uploadCanvas.height = video.videoHeight;
      uploadCanvas.getContext('2d').drawImage(video, 0, 0);
      const blob = await new Promise(resolve => uploadCanvas.toBlob(resolve, 'image/jpeg', .82));
      if (!blob) { uploadBusy = false; return false; }
      try {
        const response = await fetch('/api/frame', {method: 'POST', headers: {'Content-Type': 'image/jpeg'}, body: blob});
        if (!response.ok) {
          const result = await response.json().catch(() => ({}));
          setStatus(result.error || 'Camera frame upload failed');
        }
        return response.ok;
      } catch (error) {
        setStatus('Camera upload connection lost');
        return false;
      } finally { uploadBusy = false; }
    }
    async function startTracking() {
      try { await prepareCamera(); } catch (error) { setStatus(error.message); return; }
      await post('/api/start', {target_class: document.getElementById('target').value, camera_mode: document.getElementById('camera-mode').value});
    }
    function setStatus(value) { document.getElementById('status').textContent = value; }
    function showPanel(panel) {
      const live = panel === 'live';
      document.getElementById('live-panel').hidden = !live;
      document.getElementById('benchmark-panel').hidden = live;
      document.getElementById('live-tab').classList.toggle('active', live);
      document.getElementById('benchmark-tab').classList.toggle('active', !live);
      if (!live) loadBenchmarkCatalog();
    }
    let benchmarkCatalog = [];
    async function loadBenchmarkCatalog() {
      try {
        const response = await fetch('/api/benchmark/catalog', {cache: 'no-store'});
        const result = await response.json();
        benchmarkCatalog = result.datasets || [];
        const dataset = document.getElementById('benchmark-dataset');
        const selected = dataset.value;
        dataset.innerHTML = benchmarkCatalog.map(item => '<option value="' + item.id + '">' + item.label + '</option>').join('');
        if (selected) dataset.value = selected;
        updateBenchmarkSequences();
      } catch (error) { document.getElementById('benchmark-status').textContent = 'Could not read local benchmark datasets'; }
    }
    function updateBenchmarkSequences() {
      const dataset = benchmarkCatalog.find(item => item.id === document.getElementById('benchmark-dataset').value) || benchmarkCatalog[0];
      const sequence = document.getElementById('benchmark-sequence');
      if (!dataset) { sequence.innerHTML = ''; return; }
      sequence.innerHTML = dataset.sequences.map(item => '<option value="' + item.id + '">' + item.label + ' (' + item.frames + ' frames)</option>').join('');
    }
    document.getElementById('benchmark-dataset').addEventListener('change', updateBenchmarkSequences);
    async function loadBenchmark() {
      const response = await fetch('/api/benchmark/load', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({
        dataset: document.getElementById('benchmark-dataset').value,
        sequence: document.getElementById('benchmark-sequence').value,
        tracker: document.getElementById('benchmark-tracker').value,
        oracle: document.getElementById('benchmark-oracle').checked
      })});
      const result = await response.json();
      document.getElementById('benchmark-status').textContent = result.status || result.error || 'Loading replay';
    }
    async function benchmarkControl(action) {
      const response = await fetch('/api/benchmark/control', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action})});
      const result = await response.json();
      if (result.error) document.getElementById('benchmark-status').textContent = result.error;
      if (action === 'restart' || action === 'play') {
        // Reconnect the MJPEG stream so the browser cannot keep displaying a
        // stale frame from the previous replay run.
        document.getElementById('benchmark-frame').src = '/benchmark.mjpg?run=' + Date.now();
      }
    }
    async function refreshBenchmark() {
      try {
        const response = await fetch('/api/benchmark/state', {cache: 'no-store'});
        const state = await response.json();
        document.getElementById('benchmark-status').textContent = state.status || '—';
        document.getElementById('benchmark-frame-number').textContent = state.total_frames ? (state.frame_index + 1) + '/' + state.total_frames : '—';
        document.getElementById('benchmark-tracks').textContent = state.tracks ?? '—';
        document.getElementById('benchmark-detections').textContent = state.detections ?? '—';
        document.getElementById('benchmark-gt').textContent = state.visible_ground_truth ?? '—';
        document.getElementById('benchmark-matched-false').textContent = state.metrics ? state.metrics.matched + ' / ' + state.metrics.false_detections : '—';
        document.getElementById('benchmark-missed').textContent = state.metrics ? state.metrics.missed_ground_truth : '—';
        document.getElementById('benchmark-f1').textContent = state.metrics ? (state.metrics.f1 * 100).toFixed(1) + '%' : '—';
        document.getElementById('benchmark-recall').textContent = state.metrics ? (state.metrics.recall * 100).toFixed(1) + '%' : '—';
        document.getElementById('benchmark-fps').textContent = state.metrics ? state.metrics.processing_fps.toFixed(1) : '—';
        document.getElementById('benchmark-latency').textContent = state.metrics ? state.metrics.frame_latency_ms.toFixed(0) + ' ms' : '—';
        document.getElementById('benchmark-cumulative-f1').textContent = state.metrics ? (state.metrics.cumulative_f1 * 100).toFixed(1) + '%' : '—';
        document.getElementById('benchmark-idf1').textContent = state.metrics && state.metrics.idf1 != null ? (state.metrics.idf1 * 100).toFixed(1) + '% / ' + state.metrics.id_switches : '—';
        document.getElementById('benchmark-id-counts').textContent = state.metrics ? state.metrics.idtp + ' / ' + state.metrics.idfp + ' / ' + state.metrics.idfn : '—';
      } catch (error) { /* The live dashboard can still operate if replay is unavailable. */ }
    }
    async function refresh() {
      try {
        const response = await fetch('/api/state', {cache: 'no-store'});
        const state = await response.json();
        if (state.auth_required) document.getElementById('auth').hidden = false;
        document.getElementById('status').textContent = state.status;
        document.getElementById('location').textContent = state.location;
        document.getElementById('lifecycle').textContent = state.lifecycle;
        document.getElementById('metrics').innerHTML = 'FPS ' + state.metrics.fps.toFixed(1) + '<br>Latency ' + state.metrics.latency_ms.toFixed(1) + ' ms<br>GPU ' + state.metrics.gpu_memory_mb.toFixed(0) + ' MB';
        document.getElementById('map').src = '/map.jpg?t=' + Date.now();
      } catch (error) { setStatus('Dashboard connection lost'); }
    }
    document.getElementById('target').addEventListener('keydown', event => { if (event.key === 'Enter') startTracking(); });
    setInterval(refresh, 500);
    setInterval(refreshBenchmark, 250);
    fetch('/api/auth').then(response => response.json()).then(result => { if (result.required) document.getElementById('auth').hidden = false; });
    loadBenchmarkCatalog();
    refresh();
  </script>
</body>
</html>"""


class RemoteFrameSource:
    def __init__(self, state):
        self.state = state
        self.last_seq = 0
        self.running = True

    def read(self):
        item = self.state.get_remote_frame(self.last_seq)
        if item is None:
            time.sleep(.01)
            return None
        self.last_seq, timestamp, frame = item
        return timestamp, frame

    def stop(self):
        self.running = False


class WebState:
    def __init__(self, args):
        self.args = args
        self.access_token = args.access_token or os.environ.get("OBJECTHUNTER_ACCESS_TOKEN")
        self.project_root = Path(__file__).resolve().parents[1]
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = self.project_root / config_path
        self.cfg = yaml.safe_load(config_path.read_text())
        self.lock = threading.Lock()
        self.latest_jpeg: bytes | None = None
        self.map_jpeg: bytes | None = None
        self.remote_frame = None
        self.remote_frame_seq = 0
        self.state = {
            "status": "Enter an item and press Start",
            "location": "—",
            "lifecycle": "—",
            "metrics": {"fps": 0.0, "latency_ms": 0.0, "gpu_memory_mb": 0.0},
        }
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.reset_event = threading.Event()
        self.benchmark = None
        if cv2 is not None:
            from objecthunter.benchmark_replay import BenchmarkReplay
            self.benchmark = BenchmarkReplay(self.project_root, args.benchmark_model, args.device, self._project_path(self.cfg["embedder"]["model"]))

    def set_remote_frame(self, frame):
        with self.lock:
            self.remote_frame_seq += 1
            self.remote_frame = (self.remote_frame_seq, time.time(), frame.copy())

    def get_remote_frame(self, last_seq):
        with self.lock:
            if self.remote_frame is None or self.remote_frame[0] <= last_seq:
                return None
            seq, timestamp, frame = self.remote_frame
            return seq, timestamp, frame.copy()

    def has_remote_frame(self):
        with self.lock:
            return self.remote_frame is not None

    def update_state(self, **values):
        with self.lock:
            self.state.update(values)

    def get_state(self):
        with self.lock:
            return json.loads(json.dumps(self.state))

    def set_frame(self, frame, map_image):
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        map_ok, map_encoded = cv2.imencode(".jpg", map_image, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if ok and map_ok:
            with self.lock:
                self.latest_jpeg = encoded.tobytes()
                self.map_jpeg = map_encoded.tobytes()

    def start(self, target_class, camera_mode=None):
        target_class = target_class.strip().lower()
        if not target_class:
            self.update_state(status="Enter an item class first")
            return
        if self.worker and self.worker.is_alive():
            # A browser user can press Stop and Start again before the model
            # worker has finished releasing its camera. Give that worker a
            # short, bounded chance to exit before refusing the restart.
            if self.stop_event.is_set():
                self.worker.join(timeout=1.0)
            if self.worker.is_alive():
                self.update_state(status="Previous tracking session is still stopping")
                return
        self.stop_event.clear()
        self.reset_event.clear()
        if camera_mode in {"auto", "ipad", "pc"}:
            self.args.camera_mode = camera_mode
        self.update_state(status=f"Loading models for: {target_class}")
        self.worker = threading.Thread(target=self._worker, args=(target_class,), daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        self.update_state(status="Stopping…")

    def reset(self):
        self.reset_event.set()
        self.update_state(status="Target reset; waiting for a new match")

    def _worker(self, target_class):
        cap = None
        try:
            if cv2 is None:
                raise RuntimeError(f"OpenCV is unavailable: {_CV2_IMPORT_ERROR}")
            from objecthunter.camera import LatestFrameCamera
            use_remote = self.args.camera_mode == "ipad" or (self.args.camera_mode == "auto" and self.has_remote_frame())
            if use_remote:
                cap = RemoteFrameSource(self)
                self.update_state(status="Waiting for iPad camera frames")
            else:
                source = self._project_path(self.args.source) if self.args.source else self.args.camera
                cap = LatestFrameCamera(source, self.cfg["camera"]["width"], self.cfg["camera"]["height"]).start()
            # These modules import OpenCV too; defer them until after the
            # dependency check so /healthz remains usable during setup.
            from objecthunter.detector import YOLOSegDetector
            from objecthunter.embedder import DINOv2Embedder, NullEmbedder
            from objecthunter.pipeline import PerceptionPipeline
            from objecthunter.tracker import MultiObjectTracker
            device = self.args.device
            if str(device).startswith("cuda"):
                import torch
                if not torch.cuda.is_available():
                    device = "cpu"
                    self.update_state(status="CUDA unavailable; using CPU")
            detector_model = self._project_path(self.cfg["detector"]["model"])
            embedder_model = self._project_path(self.cfg["embedder"]["model"])
            detector = YOLOSegDetector(detector_model, self.cfg["detector"]["confidence"], self.cfg["detector"]["iou"], self.cfg["detector"]["imgsz"], device, self.cfg["detector"]["classes"])
            try:
                embedder = DINOv2Embedder(embedder_model, self.cfg["embedder"]["device"])
            except RuntimeError as exc:
                # Keep the remote dashboard useful when the optional
                # appearance stack is unavailable. Class, geometry, and
                # motion tracking still work for a single requested target.
                embedder = NullEmbedder()
                self.update_state(status=f"DINOv2 unavailable; using motion fallback ({exc})")
            geometry = None
            calibration = self._project_path(self.cfg["geometry"]["calibration_path"])
            if os.path.exists(calibration):
                geometry = HomographyCalibrator.load(calibration)
            tracker = MultiObjectTracker(**self.cfg["tracker"])
            pipe = PerceptionPipeline(detector, tracker, geometry, embedder, self.cfg["embedder"]["refresh_interval"])
            target_id = None
            self.update_state(status=f"Looking for: {target_class}")
            while not self.stop_event.is_set():
                item = cap.read()
                if item is None:
                    if not cap.running:
                        break
                    time.sleep(.01)
                    continue
                source_exhausted = not cap.running
                timestamp, frame = item
                if self.reset_event.is_set():
                    tracker.reset()
                    target_id = None
                    self.reset_event.clear()

                def filter_items(items):
                    target = tracker.memory.objects.get(target_id) if target_id is not None else None
                    wanted = target.class_name if target is not None else target_class
                    candidates = [d for d in items if d.class_name.lower() == wanted.lower()]
                    return self._select_target_detection(tracker, candidates, target_id, timestamp)

                detections, objects = pipe.process(frame, timestamp, filter_items)
                if target_id is None:
                    created = [o for o in objects if o.last_observed_at == timestamp and o.last_detection is not None]
                    if created:
                        target_id = created[-1].object_id
                target = tracker.memory.objects.get(target_id) if target_id is not None else None
                display = self._annotate(frame, detections)
                map_image = self._map_image([target] if target is not None else [], geometry, frame.shape)
                self.set_frame(display, map_image)
                self.update_state(**self._target_info(target, geometry, pipe.metrics))
                if source_exhausted:
                    break
            self.update_state(status="Stopped")
        except Exception as exc:
            if cap is not None and cv2 is not None:
                status = f"Model unavailable; camera-only stream ({exc})"
                self.update_state(status=status)
                while not self.stop_event.is_set():
                    item = cap.read()
                    if item is None:
                        if not cap.running:
                            break
                        time.sleep(.01)
                        continue
                    source_exhausted = not cap.running
                    _, frame = item
                    blank_metrics = {"fps": 0.0, "latency_ms": 0.0, "gpu_memory_mb": 0.0}
                    self.set_frame(frame, self._map_image([], None, frame.shape))
                    self.update_state(status=status, location="Camera-only mode", lifecycle="MODEL UNAVAILABLE", metrics=blank_metrics)
                    if source_exhausted:
                        break
                return
            self.update_state(status=f"Error: {exc}")
        finally:
            if cap is not None:
                cap.stop()

    def _project_path(self, value):
        path = Path(value)
        return str(path if path.is_absolute() else self.project_root / path)

    @staticmethod
    def _select_target_detection(tracker, candidates, target_id, timestamp):
        """Choose the requested object using its identity library, not confidence alone."""
        if not candidates:
            return []
        if target_id is None:
            # During bootstrap there is no identity prototype yet. The tracker
            # still requires temporal confirmation before registering an ID.
            return [max(candidates, key=lambda item: item.confidence)]
        target = tracker.memory.objects.get(target_id)
        library = tracker.identity_library.get(target_id)
        if target is None or library is None:
            return [max(candidates, key=lambda item: item.confidence)]

        prototype_gallery = [library["prototype"], *library["gallery"]]
        target_filter = tracker.filters.get(target_id)
        if target_filter is not None:
            dt = 0.0 if tracker.last_timestamp is None else max(0.0, timestamp - tracker.last_timestamp)
            predicted = target_filter.x[:2] + target_filter.x[2:] * dt
        else:
            predicted = target.position[:2]
        if target.last_detection is not None:
            x1, y1, x2, y2 = target.last_detection.bbox
            scale = max(20.0, float(np.hypot(x2 - x1, y2 - y1)))
        else:
            scale = 50.0

        scored = []
        threshold = tracker.cfg["identity_match_threshold"]
        for detection in candidates:
            appearance = gallery_similarity(detection.embedding, prototype_gallery)
            if appearance is None or appearance < threshold:
                continue
            distance = float(np.linalg.norm(detection.center - predicted))
            motion = float(np.exp(-distance / (1.5 * scale)))
            overlap = bbox_iou(target.last_detection.bbox, detection.bbox) if target.last_detection is not None else 0.0
            score = .65 * appearance + .20 * motion + .10 * overlap + .05 * detection.confidence
            scored.append((score, appearance, detection))
        if not scored:
            # No same-identity observation: let the tracker predict/occlude
            # instead of switching the requested target to another object.
            return []
        scored.sort(key=lambda item: item[0], reverse=True)
        if len(scored) > 1 and scored[0][0] - scored[1][0] < tracker.cfg["identity_match_margin"]:
            return []
        return [scored[0][2]]

    def _annotate(self, frame, detections):
        view = frame.copy()
        for d in detections:
            x1, y1, x2, y2 = map(int, d.bbox)
            if d.mask is not None and d.mask.shape[:2] == view.shape[:2]:
                overlay = view.copy()
                overlay[d.mask > 0] = (40, 190, 70)
                view = cv2.addWeighted(view, .72, overlay, .28, 0)
            cv2.rectangle(view, (x1, y1), (x2, y2), (70, 230, 90), 3)
            cv2.putText(view, f"TARGET: {d.class_name} {d.confidence:.2f}", (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            if d.contact_pixel:
                cv2.circle(view, tuple(map(int, d.contact_pixel)), 7, (0, 255, 255), -1)
        return view

    def _map_image(self, objects, geometry, shape):
        size = 420
        image = np.zeros((size, size, 3), np.uint8)
        image[:] = (17, 24, 39)
        if geometry is not None:
            bounds = (0, self.cfg["geometry"]["world_width"], 0, self.cfg["geometry"]["world_height"])
            unit = "m"
        else:
            bounds = (0, shape[1], 0, shape[0])
            unit = "px"
        xmin, xmax, ymin, ymax = bounds

        def pix(p):
            return (int((p[0] - xmin) / max(1e-9, xmax - xmin) * (size - 20) + 10),
                    int(size - ((p[1] - ymin) / max(1e-9, ymax - ymin) * (size - 20) + 10)))

        for grid in range(1, 5):
            cv2.line(image, (10, grid * size // 5), (size - 10, grid * size // 5), (45, 55, 70), 1)
            cv2.line(image, (grid * size // 5, 10), (grid * size // 5, size - 10), (45, 55, 70), 1)
        for obj in objects:
            p = obj.last_reliable_position if obj.lifecycle == Lifecycle.DORMANT and obj.last_reliable_position is not None else obj.position
            color = (140, 140, 140) if obj.lifecycle == Lifecycle.DORMANT else ((0, 220, 255) if obj.lifecycle == Lifecycle.OCCLUDED else (60, 220, 60))
            if len(obj.trajectory) > 1:
                points = np.array([pix(t[1:]) for t in obj.trajectory[-60:]], np.int32)
                cv2.polylines(image, [points], False, color, 2)
            point = pix(p)
            cv2.circle(image, point, 10, color, -1)
            cv2.putText(image, f"#{obj.object_id}", (point[0] + 12, point[1]), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
        cv2.putText(image, unit, (size - 35, size - 12), cv2.FONT_HERSHEY_SIMPLEX, .5, (180, 190, 200), 1)
        return image

    def _target_info(self, target, geometry, metrics):
        if target is None:
            return {"status": "Tracking active", "location": "Waiting for target…", "lifecycle": "NOT FOUND", "metrics": metrics}
        pos = target.last_reliable_position if target.lifecycle == Lifecycle.DORMANT and target.last_reliable_position is not None else target.position
        unit = "m" if geometry is not None else "px"
        state = "LAST KNOWN" if target.lifecycle == Lifecycle.DORMANT else target.lifecycle.value
        return {"status": "Tracking active", "location": f"({pos[0]:.3f}, {pos[1]:.3f}) {unit}", "lifecycle": f"#{target.object_id} {html.escape(target.class_name)} — {state}", "metrics": metrics}

    def get_image(self, kind):
        with self.lock:
            return self.latest_jpeg if kind == "stream" else self.map_jpeg


class Handler(BaseHTTPRequestHandler):
    state: WebState

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _json(self, payload, status=HTTPStatus.OK):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def _authorized(self):
        expected = self.state.access_token
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        supplied = auth[7:] if auth.startswith("Bearer ") else ""
        for part in self.headers.get("Cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == "objecthunter_token":
                supplied = value
        return bool(supplied) and hmac.compare_digest(supplied, expected)

    def _auth_error(self):
        self._json({"error": "Authentication required"}, HTTPStatus.UNAUTHORIZED)

    def _set_auth_cookie(self):
        secure = "; Secure" if self.headers.get("X-Forwarded-Proto", "").lower() == "https" else ""
        self.send_header("Set-Cookie", f"objecthunter_token={self.state.access_token}; Path=/; HttpOnly; SameSite=Strict{secure}")

    def do_GET(self):
        path = urlparse(self.path).path
        if path not in {"/", "/healthz", "/api/auth"} and not self._authorized():
            self._auth_error()
            return
        if path == "/":
            data = INDEX_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/auth":
            self._json({"required": bool(self.state.access_token)})
            return
        if path == "/api/state":
            state = self.state.get_state()
            state["auth_required"] = bool(self.state.access_token)
            self._json(state)
            return
        if path == "/api/benchmark/catalog":
            if self.state.benchmark is None:
                self._json({"datasets": [], "error": "Benchmark replay requires OpenCV"})
                return
            self._json({"datasets": self.state.benchmark.catalog()})
            return
        if path == "/api/benchmark/state":
            if self.state.benchmark is None:
                self._json({"status": "Benchmark replay unavailable"})
                return
            self._json(self.state.benchmark.get_state())
            return
        if path == "/healthz":
            state = self.state.get_state()
            worker = self.state.worker
            running = bool(worker and worker.is_alive())
            self._json({"ok": True, "ready": cv2 is not None, "auth_required": bool(self.state.access_token), "worker_running": running, "status": state["status"]})
            return
        if path == "/map.jpg":
            image = self.state.get_image("map")
            if image is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Map not available until tracking starts")
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(image)))
            self.end_headers()
            self.wfile.write(image)
            return
        if path == "/benchmark.jpg":
            image = self.state.benchmark.get_image() if self.state.benchmark is not None else None
            if image is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Benchmark replay has not been loaded")
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(image)))
            self.end_headers()
            self.wfile.write(image)
            return
        if path == "/benchmark.mjpg":
            if self.state.benchmark is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Benchmark replay is unavailable")
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_sequence = 0
            while True:
                item = self.state.benchmark.get_stream_image(last_sequence)
                if item is None:
                    time.sleep(.02)
                    continue
                last_sequence, image = item
                try:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(image)).encode() + b"\r\n\r\n" + image + b"\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
            return
        if path == "/stream.mjpg":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                image = self.state.get_image("stream")
                if image is None:
                    time.sleep(.2)
                    continue
                try:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(image)).encode() + b"\r\n\r\n" + image + b"\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                time.sleep(.08)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/login":
                payload = self._read_json()
                if not self.state.access_token or not hmac.compare_digest(str(payload.get("token", "")), self.state.access_token):
                    self._json({"error": "Invalid access token"}, HTTPStatus.UNAUTHORIZED)
                    return
                data = json.dumps({"status": "Authenticated"}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self._set_auth_cookie()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if not self._authorized():
                self._auth_error()
                return
            if path == "/api/frame":
                if cv2 is None:
                    raise RuntimeError(f"OpenCV is unavailable: {_CV2_IMPORT_ERROR}")
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4_000_000:
                    raise ValueError("Frame payload must be between 1 byte and 4 MB")
                frame = cv2.imdecode(np.frombuffer(self.rfile.read(length), dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Could not decode JPEG frame")
                self.state.set_remote_frame(frame)
                self._json({"status": "Frame accepted"})
                return
            if path == "/api/start":
                payload = self._read_json()
                self.state.start(str(payload.get("target_class", "")), str(payload.get("camera_mode", "auto")))
                self._json(self.state.get_state())
                return
            if path == "/api/stop":
                self.state.stop()
                self._json(self.state.get_state())
                return
            if path == "/api/reset":
                self.state.reset()
                self._json(self.state.get_state())
                return
            if path == "/api/benchmark/load":
                if self.state.benchmark is None:
                    raise RuntimeError("Benchmark replay requires OpenCV")
                payload = self._read_json()
                self.state.benchmark.load(
                    str(payload.get("dataset", "")),
                    str(payload.get("sequence", "")),
                    str(payload.get("tracker", "objecthunter")),
                    bool(payload.get("oracle", False)),
                )
                self._json(self.state.benchmark.get_state())
                return
            if path == "/api/benchmark/control":
                if self.state.benchmark is None:
                    raise RuntimeError("Benchmark replay requires OpenCV")
                payload = self._read_json()
                self.state.benchmark.control(str(payload.get("action", "")))
                self._json(self.state.benchmark.get_state())
                return
        except Exception as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self.send_error(HTTPStatus.NOT_FOUND)


def main():
    parser = argparse.ArgumentParser(description="ObjectHunter browser dashboard")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--source")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--camera-mode", choices=("auto", "ipad", "pc"), default="auto", help="Prefer iPad browser frames, require iPad frames, or use the PC/simulation source")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address; use 127.0.0.1 for local-only access")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--access-token", help="Require this token for dashboard APIs; prefer OBJECTHUNTER_ACCESS_TOKEN")
    parser.add_argument("--benchmark-model", default="yolo11n-seg.pt", help="Detector used by the browser benchmark replay")
    args = parser.parse_args()

    state = WebState(args)
    Handler.state = state
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.allow_reuse_address = True
    print(f"ObjectHunter web dashboard: http://127.0.0.1:{args.port}/")
    if args.host == "0.0.0.0":
        print(f"For an iPad on the same network, open http://<PC-IP>:{args.port}/")
        print("For remote access, use the PC's Tailscale 100.x address. Keep this port off the public internet.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web dashboard")
    finally:
        state.stop()
        server.server_close()


if __name__ == "__main__":
    main()
