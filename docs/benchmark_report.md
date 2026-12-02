# ObjectHunter — Stage 1 benchmark report

**Scope.** Stage 1 establishes a reproducible RGB-only tracking system, a real-data replay app, and a benchmark protocol. The results below are image-space detection, segmentation, and identity-tracking results. This stage does not claim 6-D pose accuracy.

**Recorded app demo:** [YCBMultiTrack real replay video](media/ycb_real_live_replay_demo.mp4)

## Executive result

The strongest short-case result is the real multi-object YCBMultiTrack sequence: **IDF1 0.927, zero identity switches, 100% reappearance recovery** over 300 frames. The complete real split is more demanding: **16,314 frames across 11 sequences** produce detection F1 **0.858**, IDF1 **0.208**, 96 identity switches, and 61.1% recovery in the full-split no-DINO run. The long single-target tomato-can sequence is detector-limited: the identity-library run reaches **detection F1 0.746 but IDF1 0.241**.

![IDF1 progress](media/tracking_progress.svg)

## What was implemented

1. **YCB detector adaptation.** A YOLO11n-seg checkpoint was fine-tuned for YCB object classes instead of relying on generic COCO labels.
2. **Temporal perception.** Detection confidence and class consistency are evaluated across adjacent frames to suppress unstable low-confidence observations.
3. **Appearance-aware memory.** DINOv2 embeddings, motion, IoU, and class compatibility are combined for association. A five-frame identity library stores prototypes and galleries before normal tracking.
4. **Occlusion lifecycle.** Tracks transition through confirmed, occluded, dormant, and re-identified states; recovery latency is reported.
5. **Browser demo.** The remote app provides RGB replay, frame stepping, live metrics, identity overlays, and a Reset replay control. Reset now reconnects the MJPEG stream and visibly returns to frame 0.

## Evaluation protocol

| Protocol | Data | Input to inference | Primary metrics |
| --- | --- | --- | --- |
| YCB-V/BOP image-space | 900 frames, real YCB-Video subset | RGB only; depth and pose withheld | detection F1, box IoU, mask IoU, center error |
| YCBMultiTrack real / single | 1,420 frames, tomato soup can | RGB only | detection F1, IDF1, switches, recovery |
| YCBMultiTrack real / multi | 300 frames, three-object sequence | RGB only | detection F1, IDF1, switches, recovery |
| YCBMultiTrack real / full split | 11 sequences, 16,314 frames | RGB only; no frame cap | detection F1, IDF1, switches, recovery |
| YCBMultiTrack simulation | 2,705 frames | RGB only; controlled split | ObjectHunter versus ByteTrack and BoT-SORT |
| MuJoCo neural domain check | 480 rendered frames | YOLO11n-seg on rendered RGB | detection F1 and pipeline throughput |

All tracking scores use the same visible-ground-truth matching threshold (IoU >= 0.5). The real-data evaluations withhold depth and 6-D pose. The oracle rows are upper bounds and are not headline system results.

## Results

### Real YCBMultiTrack progress

| Configuration | Sequence | Detection F1 | IDF1 | ID switches | Recovery |
| --- | --- | ---: | ---: | ---: | ---: |
| Pretrained YOLO11n baseline | Real single, 1,420 frames | 0.081 | 0.029 | 23 | 0% |
| Fine-tuned YCB + temporal/appearance tuning | Real single, 1,420 frames | 0.746 | 0.241 | 8 | 40%, 45.4-frame mean delay |
| Fine-tuned YCB tracking-final ablation | Real single, 1,420 frames | 0.770 | 0.629 | 0 | not directly comparable |
| **Fine-tuned YCB + identity library** | **Real multi, 300 frames** | **0.998** | **0.927** | **0** | **100%, 11-frame mean delay** |
| Fine-tuned YCB, full real split | All 11 real sequences, 16,314 frames | 0.858 | 0.208 | 96 | 61.1%, 37.6-frame mean delay |

The tracking-final ablation is retained as a recorded comparison point, but it is not identical to the current identity-library configuration. It should not be averaged with the identity-library result.

### Full-frame case inventory

The full real run covers every RGB frame in the 11 downloaded sequences. The table below is the frame inventory used by the evaluator; it is not a sampled list.

| Case | Frames |
| --- | ---: |
| 005 tomato soup can | 1,420 |
| 005 tomato soup can + 008 pudding box (easy) | 1,181 |
| 005 tomato soup can + 008 pudding box (hard) | 1,587 |
| 006 mustard bottle | 1,816 |
| 006 mustard bottle + 010 potted meat can + 005 tomato soup can | 1,366 |
| 006 mustard bottle + 010 potted meat can (easy) | 1,342 |
| 006 mustard bottle + 010 potted meat can (hard) | 1,769 |
| 008 pudding box | 1,316 |
| 010 potted meat can | 1,419 |
| 021 bleach cleanser | 1,561 |
| 021 bleach cleanser + 005 tomato soup can + 008 pudding box | 1,537 |
| **Total** | **16,314** |

### Benchmark and baseline comparison

![Detection and tracking comparison](media/benchmark_comparison.svg)

| Benchmark / baseline | Detection F1 | IDF1 | Interpretation |
| --- | ---: | ---: | --- |
| YCB-V/BOP, pretrained YOLO11n | 0.383 | — | Real image-space detector/segmenter baseline; no pose claim |
| YCB-V/BOP, visible-GT oracle | 1.000 | — | Detection upper bound |
| YCBMultiTrack real, single target | 0.746 | 0.241 | Long sequence exposes recall and recovery weaknesses |
| YCBMultiTrack real, multi-object | 0.998 | 0.927 | Current strongest result; identity competition is handled well on this split |
| YCBMultiTrack real, full 11-sequence split | 0.858 | 0.208 | All 16,314 frames; no frame cap, DINO disabled for runtime |
| YCBMultiTrack simulation, YOLO/ObjectHunter | 0.086 | 0.124 | Detector domain gap limits the tracker |

On the same 2,705-frame simulated split, ObjectHunter reaches IDF1 0.124 versus ByteTrack 0.057 and BoT-SORT 0.046. This comparison is useful for the association layer, but the detector recall is only 0.046; it is not evidence that the simulation is a realistic neural-perception benchmark.

## Demo

The screenshot below is taken from the browser replay app and shows the real annotated benchmark view.

![Browser replay app](media/benchmark_replay_frame.jpg)

Try the live app: [ObjectHunter remote dashboard](https://desktop-2i1gapt.tail675fbc.ts.net/?v=stage1-report). Select **Benchmark replay**, load the real YCBMultiTrack sequence, then use **Play**, **Step**, and **Reset replay**.

The live URL is restricted to devices authorized on the configured Tailscale network. For everyone else, use the recorded real-data replay: [Open the YCBMultiTrack app demo video](media/ycb_real_live_replay_demo.mp4).

<video controls width="720" src="media/ycb_real_live_replay_demo.mp4">Recorded real YCBMultiTrack app replay</video>

<video controls width="720" src="media/mujoco_dashboard.mp4">MuJoCo ObjectHunter dashboard demo</video>

[Open the MuJoCo dashboard demo video](media/mujoco_dashboard.mp4)

<video controls width="720" src="media/neural_simulation_overlay.mp4">Neural detector overlay on the rendered simulation</video>

[Open the neural simulation overlay video](media/neural_simulation_overlay.mp4)

The MuJoCo dashboard video demonstrates the tracker UI and controlled occlusion/re-identification behavior. The neural overlay video demonstrates the detector domain gap; it is intentionally included as a failure-analysis example, not as a success claim.

### GIF case previews

The GIFs below show progression through the available cases. They are uniformly sampled visual previews for readability; the metrics above were computed over every frame in the stated evaluation set.

![Real YCBMultiTrack case overview](media/ycb_real_cases_overview.gif)

![MuJoCo dashboard progression](media/mujoco_dashboard.gif)

![Neural simulation overlay progression](media/neural_simulation_overlay.gif)


## Limitations

- **Detector recall is the main bottleneck.** The identity library cannot assign an ID when YOLO produces no usable detection. This explains the low single-target IDF1 despite good box and mask IoU on matched detections.
- **The long single-target sequence is not a strong identity-competition test.** The 300-frame multi-object sequence is the better test of same-class identity separation.
- **Simulation is not photorealistic enough for pretrained detection.** YOLO achieves 0 detection F1 on the 480-frame MuJoCo neural check, while the oracle tracker reaches 0.00173 m position RMSE and zero switches. This cleanly separates tracker quality from detector domain gap.
- **No 6-D pose metric is reported.** ObjectHunter currently evaluates RGB image-space boxes, masks, centers, and persistent IDs; it does not estimate BOP-style 6-D object pose.
- **External baselines are not fully apples-to-apples yet.** ByteTrack and BoT-SORT were compared on the controlled simulation split. A complete real-data comparison requires exporting one fixed detection stream and running every tracker on the same real sequences.
- **Raw datasets and model weights are not committed.** The report stores compact summary data and demo media; the official dataset download steps remain in the README.

## Next stage

1. Repeat the full 16,314-frame run with DINOv2 enabled through an optimized batched/refresh implementation, then publish per-sequence confidence intervals.
2. Improve detector recall with more YCB training data, hard-negative mining, augmentation, and calibrated per-class thresholds.
3. Add a track-before-detect fallback that uses motion and short-term appearance evidence to bridge detector misses without inflating false positives.
4. Calibrate DINOv2 gallery thresholds on held-out sequences and report same-class confusion, recovery latency, and HOTA in addition to IDF1.
5. Run ByteTrack, BoT-SORT, and ObjectHunter from the same saved detections on the real benchmark.
6. Improve the rendered simulation domain only if simulation-to-real transfer becomes a project goal.
7. Add a separate 6-D pose branch only if pose estimation is required; keep it separate from the current identity-tracking claims.

## Reproduce

```powershell
python -m pytest tests -q
python scripts/evaluate_ycbv.py --dataset-root data/ycbv --max-frames 900
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Real --max-frames 300 --tracker objecthunter
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Real --model runs/segment/outputs/ycb_training/yolo11n_ycb/weights/best.pt --device 0 --confidence 0.35 --no-dino --output outputs/benchmarks/ycbmultitrack_real_full_all_sequences_nodino_metrics.json
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Sim --tracker objecthunter
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Sim --tracker bytetrack
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Sim --tracker botsort
python scripts/create_report_gifs.py
```

The compact values used by this report are stored in [`docs/data/benchmark_summary.json`](data/benchmark_summary.json), and the complete real-sequence frame inventory is in [`docs/data/real_sequence_inventory.json`](data/real_sequence_inventory.json). Raw benchmark JSON files remain under the local ignored `outputs/benchmarks/` directory because the datasets and model weights are not repository artifacts.
