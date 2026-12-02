# ObjectHunter

ObjectHunter is a one-day MVP for **uncertainty-aware object-centric spatial memory** from a single RGB webcam. It detects COCO objects, extracts appearance features, projects tabletop contact points into metric coordinates, associates observations with a custom Hungarian matcher, and maintains persistent object identities through occlusion and re-identification.

## Stage 1 milestone: real benchmark + iPad demo

**Report:** [Stage 1 benchmark report](docs/benchmark_report.md) · **Recorded demo:** [real YCBMultiTrack app replay](docs/media/ycb_real_live_replay_demo.mp4)

Stage 1 is complete. The project now includes a fine-tuned YCB detector, temporal confidence filtering, DINOv2 appearance matching, a five-frame identity library, occlusion/re-identification memory, and a browser replay dashboard that can be used from an iPad.

The strongest short-case result is **IDF1 0.927 with zero identity switches** on a 300-frame, three-object YCBMultiTrack sequence. The full real split covers **all 16,314 frames across 11 sequences** and reaches detection F1 **0.858**, IDF1 **0.208**, 96 identity switches, and 61.1% recovery in the full-split no-DINO run. On the longer 1,420-frame single-target tomato-can sequence, the identity-library configuration reaches detection F1 **0.746** and IDF1 **0.241**; the remaining gap is primarily missed detections, which appearance matching cannot recover by itself.

| Result | Detection F1 | IDF1 | ID switches | Recovery |
| --- | ---: | ---: | ---: | ---: |
| Pretrained YOLO11n, real single-target baseline | 0.081 | 0.029 | 23 | 0% |
| Fine-tuned YCB + identity library, real single-target | 0.746 | 0.241 | 8 | 40% |
| **Fine-tuned YCB + identity library, real multi-object** | **0.998** | **0.927** | **0** | **100%** |
| Fine-tuned YCB, all 11 real sequences / 16,314 frames | 0.858 | 0.208 | 96 | 61.1% |

![Benchmark progress](docs/media/tracking_progress.svg)

![All real benchmark cases](docs/media/ycb_real_cases_overview.gif)

![Browser benchmark replay](docs/media/benchmark_replay_frame.jpg)

Try the [remote ObjectHunter dashboard](https://desktop-2i1gapt.tail675fbc.ts.net/?v=stage1-report), or read the full [Stage 1 benchmark report](docs/benchmark_report.md) for protocol details, baseline comparisons, demos, limitations, and next steps.

Demo videos: [real YCBMultiTrack app replay](docs/media/ycb_real_live_replay_demo.mp4) · [MuJoCo tracking dashboard](docs/media/mujoco_dashboard.mp4) · [neural simulation overlay](docs/media/neural_simulation_overlay.mp4)

## Architecture

```mermaid
flowchart LR
  A[Webcam or video] --> B[Latest-frame camera]
  B --> C[YOLO11n-seg]
  C --> D[Contact point + homography]
  C --> E[DINOv2 masked crop embeddings]
  D --> F[Multi-modal association]
  E --> F
  F --> G[Per-object Kalman filters]
  G --> H[Object memory lifecycle]
  H --> I[RGB + metric map dashboard]
  H --> J[JSON snapshot / evaluation]
```

## Algorithms

Each object uses state `x=[x,y,vx,vy]`. A constant-velocity transition is used with continuous white-acceleration covariance:

`F=[[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]`

`Q=q[[dt⁴/4,0,dt³/2,0],[0,dt⁴/4,0,dt³/2],[dt³/2,0,dt²,0],[0,dt³/2,0,dt²]]`.

The measurement is `[x,y]`. Joseph-form covariance correction keeps the covariance numerically stable. 95% ellipses use the 2-D chi-square value 5.991. Association combines appearance cost `1-cosine`, normalized Mahalanobis distance, and `1-IoU`, with default weights 0.55/0.35/0.10 and a 9.21 squared Mahalanobis gate. Dormant re-identification uses gallery similarity and semantic compatibility without stale-position gating.

## Setup

Python 3.11+ is recommended (Python 3.12 also works). Create an environment and install the core:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch torchvision ultralytics transformers Pillow
```

For a CUDA-enabled PyTorch wheel, follow the current PyTorch installation selector for the installed NVIDIA driver. `check_system.py` reports whether CUDA is usable. The detector and embedder are optional at import time; unit tests run without them.

On the current Windows machine, the default Python environment has the full CPU package stack, while the existing ComfyUI venv provides CUDA Torch 2.11.0+cu128 and sees the RTX 4060 Ti. The local `yolo11n-seg.pt` and `models/dinov2-small` assets are downloaded and verified. Use `scripts/run_gpu.ps1` for the validated CUDA path; the ordinary Python commands retain automatic CPU fallback.

## Run

```powershell
python scripts/check_system.py
python scripts/calibrate_camera.py --camera 0
python scripts/run_demo.py --camera 0 --device cuda
python scripts/run_demo.py --source assets/demo.mp4
python scripts/evaluate.py --config configs/default.yaml
python -m pytest tests -q
```

On this machine, the verified CUDA environment is the existing ComfyUI venv. Use the convenience launcher to run the neural demo on the RTX 4060 Ti:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_gpu.ps1 --camera 0 --device cuda
```

To track exactly one item, use single-target mode. At startup it asks what item to look for, then locks onto the first visible matching object, ignores all other detections, and shows the target location in both the dashboard and console:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_gpu.ps1 --camera 0 --device cuda --single-target
```

For an unattended launch, provide the class directly with `--target-class cup`. With calibration, locations are `(x, y)` meters on the tabletop; without calibration they are image pixels. If the target disappears briefly, its location is predicted; after the dormant timeout, the last reliable location is reported.

Calibration selects four tabletop corners in image order and maps them to a rectangle in meters. If no calibration file exists, the demo remains image-space and the map should be interpreted as pixels; this MVP does not estimate unrestricted 3-D height, perform moving-camera SLAM, or infer depth behind occluders.

For cameras with noticeable lens distortion, `objecthunter.geometry.undistort_frame` and `undistort_pixels` accept a standard OpenCV intrinsic matrix and distortion coefficients before applying the saved homography.

Dashboard keys: `Q` quit, `P` pause, `R` reset memory, `S` save screenshot, `M` export `outputs/world_model.json`, and `V` toggles `outputs/dashboard.mp4` recording.

For a guided desktop UI, use:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_ui_gpu.ps1 --camera 0 --device cuda
```

Enter the requested item in the `Item to find` field and press `Start tracking`. The UI provides the live camera view, target mask/bounding box, target ID, current location, lifecycle state, latency/FPS/GPU metrics, and a top-down map.

### MuJoCo virtual-camera simulation

For a repeatable 3-D scene without a physical camera, the project includes a MuJoCo world with a lit desk, procedural mug, capped bottle with label, layered book, key set, and a fixed RGB camera. The cup disappears for a planned occlusion interval and then reappears at a new time step. MuJoCo produces the RGB video; the simulation runner uses timestamped simulator ground truth as a controlled detector input so tracker and memory behavior can be evaluated independently of YOLO model bias.

Use the project `.venv` through the launcher:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_mujoco.ps1 -Mode generate
powershell -ExecutionPolicy Bypass -File scripts/run_mujoco.ps1 -Mode run -TargetClass cup -Headless
```

For the interactive platform, launch the live MuJoCo lab:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_mujoco.ps1 -Mode ui
```

For a full native MuJoCo 3-D inspection window with orbit, zoom, lighting, and model controls, use:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_mujoco.ps1 -Mode viewer
```

This viewer is the high-quality scene-inspection mode. The `ui` mode is the ObjectHunter experiment mode: it adds the RGB camera, target location, tracker lifecycle, occlusion/re-identification controls, and the 3-D scene panel.

For the larger living-room environment, launch the native movable-camera room viewer:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_mujoco.ps1 -Mode room
```

The room contains a sofa, coffee table, TV console, rug, bookshelf, lamp, plant, wall art, and the tracked mug, bottle, book, and keys. Use the native MuJoCo mouse controls to orbit, pan, and zoom around the room.

To combine the movable room camera with the ObjectHunter tracker dashboard:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_mujoco.ps1 -Mode room-ui
```

Enter `mug`, `bottle`, `book`, or `keys`. The room UI shows the target's location in room coordinates, lifecycle state, occlusion/re-identification behavior, and camera orbit/zoom/pan controls. Drag the selected target directly in the 3-D render to move it on the tabletop plane, or use the green `X -`, `X +`, `Y -`, and `Y +` buttons for precise steps. The reported metric location updates as the tracker follows it. As with the tabletop lab, the room UI uses controlled simulator observations to validate the tracking and memory algorithms; it does not claim YOLO/DINO accuracy on synthetic room renders.

Enter `cup`, `bottle`, `book`, or `keys`; the default `cup` target starts automatically. Press `Start` to restart after changing the target. The window contains a live RGB camera view, a perspective 3-D MuJoCo scene with desk thickness and object height, the target's metric tabletop location, lifecycle state, trajectory, velocity, and covariance ellipse. Use `Move left`, `Move right`, `Occlude`, and `Reveal` to exercise motion, prediction, and re-identification. Use `Orbit 3-D` and `Zoom` to inspect the scene from different viewpoints. `Reset` starts a fresh session and `Stop` pauses processing.

The interactive lab uses MuJoCo's rendered scene and simulator geometry as the detection source so the spatial-memory and UI behavior can be tested deterministically without a webcam. The 3-D panel is a real perspective render of the simulated world; the reported target coordinate is still the tabletop `(x, y)` state used by the tracker, not monocular depth reconstructed from the RGB image. The prerecorded replay command above additionally exercises ObjectHunter's video-input path. Neural YOLO/DINO inference remains available through `scripts/run_demo.py` for real camera or video validation.

The run generates `assets/mujoco_scene.mp4`, `assets/mujoco_ground_truth.jsonl`, `assets/mujoco_tabletop.xml`, and `outputs/mujoco_dashboard.mp4`. The validated run processed 480 virtual-camera frames at 30 FPS, preserved persistent ID 1, and recorded one successful re-identification after occlusion. This mode validates spatial memory and tracking; it does not measure YOLO/DINO detection accuracy. To experiment with the neural detector on the rendered video, use `scripts/run_gpu.ps1 --source assets/mujoco_scene.mp4 --device cuda`, but treat that as a separate detector experiment.

## iPad remote development and testing

The Windows PC remains the host for MuJoCo, the webcam, and the neural models. The iPad can control it in two layers:

1. For terminal/Codex access, enable Windows OpenSSH and connect from an iPad SSH client such as Termius or Blink Shell.
2. For the native MuJoCo dashboard, use Windows App/Microsoft Remote Desktop on Windows Pro/Enterprise, or RustDesk/Chrome Remote Desktop on Windows Home.

For secure access outside the home network, install Tailscale on both devices and use the PC's `100.x.y.z` Tailscale address. Do not expose SSH or the dashboard directly to the public internet.

Run `scripts/setup_windows_remote.ps1` once from an Administrator PowerShell window on the Windows PC:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_windows_remote.ps1
```

Then connect from the iPad:

```bash
ssh <windows-username>@<pc-tailscale-ip>
```

From that terminal:

```powershell
cd C:\AI_APP\object_hunter
codex
powershell -ExecutionPolicy Bypass -File scripts/run_mujoco.ps1 -Mode room-ui
```

The launchers resolve project-relative config, model, calibration, and video paths from the repository, so the web launcher can also be started from an SSH session's home directory. Confirm the service before opening Safari with `http://<pc-ip>:8765/healthz`; it returns JSON with `ok`, `worker_running`, and the current status.

The current 3-D room dashboard is a native Windows UI, so remote desktop is still required for its 3-D rendering and mouse dragging. For normal single-target tracking, use the browser dashboard below. Its default `auto` camera mode prefers an iPad camera stream and falls back to the PC camera.

### Browser dashboard for iPad

The browser dashboard keeps the camera and neural models on the Windows PC and sends an annotated live stream plus tracker state to Safari on the iPad. Start it from the project directory:

```powershell
python scripts/run_web.py --camera 0 --device cuda --camera-mode auto --host 0.0.0.0 --port 8765
```

For the validated CUDA environment, use:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_web_gpu.ps1 --camera 0 --device cuda --camera-mode auto --host 0.0.0.0 --port 8765
```

Run the remote setup once in an Administrator PowerShell window to allow the dashboard through the Windows Private firewall profile:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_windows_remote.ps1
```

On the iPad, open `http://<PC-local-IP>:8765/` while both devices are on the same network. For access away from home, install Tailscale on both devices and open `http://<PC-Tailscale-IP>:8765/`; do not port-forward this dashboard or expose it directly to the public internet. In `auto` mode, Safari requests the iPad rear camera and uploads JPEG frames to the Windows host; if camera permission or HTTPS is unavailable, the app falls back to the PC camera. The iPad camera requires a secure context, so use HTTPS for remote iPad capture.

For a simulation-only replay, force the PC/source path:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_web_gpu.ps1 --source assets/mujoco_scene.mp4 --device cuda --camera-mode pc --host 127.0.0.1 --port 8765
```

### Public access later

The dashboard is private by default. Before any public exposure, set an access token and put the server behind HTTPS:

```powershell
$env:OBJECTHUNTER_ACCESS_TOKEN = '<long-random-token>'
powershell -ExecutionPolicy Bypass -File scripts/run_web_gpu.ps1 --camera-mode auto --host 127.0.0.1 --port 8765
```

For private remote access, use Tailscale Serve to publish the localhost service over HTTPS to the tailnet. For true public access, use a managed HTTPS tunnel with an authentication layer such as Cloudflare Tunnel + Access or an equivalent identity-aware reverse proxy. Do not expose raw port 8765 or run public access without the token.

To create the self-contained architecture/validation explainer video included in the local `outputs/` folder:

```powershell
python scripts/create_demo_video.py --output outputs/objecthunter_demo.mp4 --seconds 46
```

This video is a synthetic visualization of the pipeline and measured core-validation results. It is not a webcam recording and does not claim live-camera accuracy. A live dashboard recording requires a connected camera and a desktop session where the OpenCV window is visible; press `V` in the dashboard to start/stop recording.

## Validation and limitations

Run the deterministic validation benchmark with:

```powershell
python scripts/evaluate.py --config configs/default.yaml --output outputs/evaluation.json
python -m pytest tests -q
```

The benchmark uses a fixed random seed (`2026`) and synthetic observations so that the non-neural core can be checked reproducibly. It measures independent homography validation points, Kalman position error and uncertainty growth during an occlusion, identity consistency under detection-order changes, dormant-object re-identification, and tracker-core throughput.

Measured locally in the Python 3.12 environment:

| Validation | Quantified result |
| --- | ---: |
| Unit tests | 10 passed |
| Homography independent validation | 3 points; 2.61e-8 m world RMSE |
| Homography pixel round-trip | 3.60e-13 px maximum error |
| Kalman position error | 0.00872 m RMSE after 20-frame warm-up |
| Ten-frame occlusion prediction | 0.00626 m RMSE |
| Position covariance trace during occlusion | 5.26x growth |
| Two-object association identity consistency | 100% over 60 frames |
| Dormant re-identification | 1/1 success; persistent ID preserved |
| Deterministic tracker core | 2,975.8 updates/s for 300 two-object frames |

These numbers validate geometry, filtering, association, and memory logic only; they are not end-to-end neural-camera performance. YOLO/DINO latency, GPU memory, IDF1, ID switches, real-scene metric localization error, and camera robustness require annotated replay data or a connected camera and are intentionally not fabricated here.

### External benchmark runners

The repository also contains two RGB-only benchmark adapters:

* `scripts/evaluate_ycbv.py` reads the BOP/YCB-Video layout and evaluates visible-box detection, segmentation-mask IoU, and image-space localization. It deliberately does not report 6-D pose accuracy because ObjectHunter is not a 6-D pose estimator.
* `scripts/evaluate_ycbmultitrack.py` reads the YCBMultiTrack real split, withholds depth and pose from inference, and evaluates persistent IDs, IDF1, identity switches, and reappearance recovery. Its tabletop spatial interpretation should be restricted to frames where the object remains on the table.

Download the datasets using their official instructions. For BOP/YCB-V, download the BOP archives and unpack them so the evaluator sees `data/ycbv/test/<scene>/scene_gt.json`:

```powershell
python -m pip install -U "huggingface_hub[cli]"
huggingface-cli download bop-benchmark/ycbv --local-dir data/ycbv --repo-type=dataset
```

The BOP repository contains archives such as `ycbv_base.zip`, `ycbv_models.zip`, and `ycbv_test_all.zip`; unpack the base and test archives under `data/ycbv` before running the evaluator.

For YCBMultiTrack, download the official helper and the real split:

```powershell
python -m pip install huggingface_hub
Invoke-WebRequest https://huggingface.co/datasets/tzuyuanlin/YCBMultiTrack/raw/main/download.py -OutFile download_ycbmultitrack.py
python download_ycbmultitrack.py --split real --out data
```

Run a small smoke evaluation before processing the full datasets:

```powershell
python scripts/evaluate_ycbv.py --dataset-root data/ycbv --max-frames 100
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Real --max-frames 300 --tracker objecthunter
```

The YCBMultiTrack `--oracle` flag uses visible ground-truth masks as detector input and is an upper-bound association test, not a headline result. For standard tracker comparisons, install BoxMOT and run the same RGB detections with `--tracker bytetrack` and `--tracker botsort`. All benchmark outputs are JSON files under `outputs/benchmarks/`.

### Browser benchmark replay demo

The browser dashboard can import any downloaded YCBMultiTrack folder under
`data/` and replay it without a camera. Start the dashboard locally:

```powershell
python scripts/run_web.py --host 127.0.0.1 --port 8765 --device cpu
```

Open `http://127.0.0.1:8765/`, choose **Benchmark replay**, select a dataset and
sequence, then click **Load replay**. **Play** runs the RGB detector and
tracker, while **Step** advances one frame. The annotated view shows magenta
ground truth, orange detector output, green track IDs, and cyan occluded
predictions. Enable **Use ground-truth detections** to demonstrate the tracker
and occlusion-memory behavior independently of detector misses.

The replay image uses a multipart stream rather than timer-based image
refreshes. The dashboard also reports live processing FPS, frame latency,
detector/tracker frame F1 and recall, cumulative F1, IDF1, and ID switches.
When `YCBMultiTrack-Real` is extracted under `data/`, it is discovered by the
same catalog automatically.

### Neural perception on MuJoCo ground truth

The rendered virtual-camera sequence can also be used as a detector domain-gap
benchmark. This runs the actual YOLO detector on the video, optionally runs
DINOv2 through the normal perception pipeline, and compares detections with
the simulator's timestamped classes, boxes, contact points, and world
positions:

```powershell
python scripts/evaluate_neural_simulation.py `
  --video assets/mujoco_scene.mp4 `
  --ground-truth assets/mujoco_ground_truth.jsonl `
  --device cpu
```

The command writes JSON and CSV results plus an optional red-ground-truth /
green-neural-detection overlay video under `outputs/`. It also reports an
oracle tracker baseline using the same tracker with simulator observations;
this separates tracker performance from neural detector performance.

Measured locally on the 480-frame rendered sequence at the configured YOLO
confidence of 0.35:

| Measurement | Result |
| --- | ---: |
| Simulator ground-truth instances | 1,839 |
| Correct neural matches at IoU >= 0.30 | 0 |
| Neural precision / recall | 0.0% / 0.0% |
| Neural pipeline throughput, CPU | 32.5 FPS |
| Oracle tracker position RMSE | 0.00173 m |
| Oracle tracker ID switches | 0 |
| Oracle re-identification events | 1 |

This result is useful: it shows that the current stylized MuJoCo render is
not a valid proxy for pretrained COCO detection accuracy. The tracker and
memory logic work when supplied with correct observations, but the rendered
assets create a domain gap for YOLO11n-seg. A future detector benchmark should
use real webcam frames, more photorealistic assets, or a detector adapted to
the simulation domain. These numbers must not be presented as real-camera
accuracy.

The webcam, YOLO weights, and DINOv2 weights are not bundled. A stationary camera and planar workspace are assumptions. Camera exposure changes, severe occlusion, identical objects, lens distortion, and crowded scenes need further validation.

## Attribution and licensing

YOLO11 and DINOv2 are loaded from their public upstream distributions at runtime. Check the respective Ultralytics and Meta/Hugging Face model and software licenses before redistribution. OpenCV, NumPy, SciPy, PyYAML, PyTorch, Transformers, and pytest retain their upstream licenses.
