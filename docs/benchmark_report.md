# ObjectHunter — Stage 1 benchmark report

**Scope.** Stage 1 establishes a reproducible RGB-only tracking system, a real-data replay app, and a benchmark protocol. The results below are image-space detection, segmentation, and identity-tracking results. This stage does not claim 6-D pose accuracy.

**Recorded app demo:** [YCBMultiTrack real replay video](media/ycb_real_live_replay_demo.mp4)

## Executive result

The clean headline comparison evaluates the same **11 real videos and all 16,314 frames** for every configuration. Fine-tuning raises detection F1 from **0.230 to 0.858**. With the same fine-tuned detector, adding batched DINOv2 identity matching raises IDF1 from **0.395 to 0.456** and reduces identity switches from **82 to 81**. The earlier 300-frame multi-object result is retained below as a short-case diagnostic, not as the headline result.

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

All tracking scores use the same visible-ground-truth matching threshold (IoU >= 0.5). The real-data evaluations withhold depth and 6-D pose. The oracle rows are upper bounds and are not headline system results.

## Results

### Clean apples-to-apples full-split matrix

All three configurations use the same 11 videos, all 16,314 frames, confidence 0.35, IoU threshold 0.5, no oracle detections, no single-target shortcut, and tracker reset at each video. DINO embeddings are batched across consecutive frames; the temporal tracker still updates in frame order.

| Configuration | Detection F1 | IDF1 | ID switches | Recovery |
| --- | ---: | ---: | ---: | ---: |
| Pretrained YOLO11n + tracker | 0.230 | 0.072 | 287 | 14.1% |
| Fine-tuned YCB + tracker, no DINO | 0.858 | 0.395 | 82 | 61.1% |
| **Fine-tuned YCB + DINO identity library** | **0.858** | **0.456** | **81** | **61.1%** |

![Clean full-split comparison](media/clean_real_overall.svg)

The fine-tuned detector accounts for the large detection improvement. DINO does not change detection F1; it improves identity assignment from IDF1 0.395 to 0.456 and slightly reduces switches.

### Per-video results

Every row below is a complete video. Values are `Detection F1 / IDF1`; the frame count is the number of RGB frames evaluated.

| Video | Frames | Pretrained | Fine-tuned, no DINO | Fine-tuned + DINO |
| --- | ---: | ---: | ---: | ---: |
| 005 tomato soup can | 1,420 | 0.081 / 0.020 | 0.691 / 0.179 | 0.691 / 0.172 |
| 005 tomato soup can + 008 pudding box (easy) | 1,181 | 0.134 / 0.054 | 0.964 / 0.480 | 0.964 / 0.443 |
| 005 tomato soup can + 008 pudding box (hard) | 1,587 | 0.087 / 0.068 | 0.882 / 0.302 | 0.882 / 0.397 |
| 006 mustard bottle | 1,816 | 0.220 / 0.039 | 0.664 / 0.178 | 0.664 / 0.310 |
| 006 mustard bottle + 010 potted meat can + 005 tomato soup can | 1,366 | 0.402 / 0.135 | 0.900 / 0.509 | 0.900 / 0.420 |
| 006 mustard bottle + 010 potted meat can (easy) | 1,342 | 0.371 / 0.077 | 0.983 / 0.637 | 0.983 / 0.636 |
| 006 mustard bottle + 010 potted meat can (hard) | 1,769 | 0.378 / 0.081 | 0.940 / 0.375 | 0.940 / 0.258 |
| 008 pudding box | 1,316 | 0.076 / 0.030 | 0.957 / 0.263 | 0.957 / 0.687 |
| 010 potted meat can | 1,419 | 0.087 / 0.024 | 0.991 / 0.400 | 0.991 / 0.761 |
| 021 bleach cleanser | 1,561 | 0.242 / 0.063 | 0.573 / 0.245 | 0.573 / 0.463 |
| 021 bleach cleanser + 005 tomato soup can + 008 pudding box | 1,537 | 0.277 / 0.112 | 0.809 / 0.451 | 0.809 / 0.593 |
| **Overall, frame-weighted** | **16,314** | **0.230 / 0.072** | **0.858 / 0.395** | **0.858 / 0.456** |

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
| YCBMultiTrack real, full split, pretrained YOLO11n | 0.230 | 0.072 | Clean full-split detector/tracker baseline |
| YCBMultiTrack real, full split, fine-tuned YCB, no DINO | 0.858 | 0.395 | Clean detector-adaptation baseline |
| YCBMultiTrack real, full split, fine-tuned YCB + DINO | 0.858 | 0.456 | Clean identity-library result |
| YCBMultiTrack real, 300-frame multi-object diagnostic | 0.998 | 0.927 | Short-case result; not directly comparable to the full split |
| YCBMultiTrack simulation, YOLO/ObjectHunter | 0.086 | 0.124 | Detector domain gap limits the tracker |

On the same 2,705-frame simulated split, ObjectHunter reaches IDF1 0.124 versus ByteTrack 0.057 and BoT-SORT 0.046. This comparison is useful for the association layer, but the detector recall is only 0.046; it is not evidence that the simulation is a realistic neural-perception benchmark.

## Demo

The screenshot below is taken from the browser replay app and shows the real annotated benchmark view.

![Browser replay app](media/benchmark_replay_frame.jpg)

Try the live app: [ObjectHunter remote dashboard](https://desktop-2i1gapt.tail675fbc.ts.net/?v=stage1-report). Select **Benchmark replay**, load the real YCBMultiTrack sequence, then use **Play**, **Step**, and **Reset replay**.

The live URL is restricted to devices authorized on the configured Tailscale network. For everyone else, use the recorded real-data replay: [Open the YCBMultiTrack app demo video](media/ycb_real_live_replay_demo.mp4).

<video controls width="720" src="media/ycb_real_live_replay_demo.mp4">Recorded real YCBMultiTrack app replay</video>

### GIF case previews

The GIFs below show progression through the available cases. They are uniformly sampled visual previews for readability; the metrics above were computed over every frame in the stated evaluation set.

![Real YCBMultiTrack case overview](media/ycb_real_cases_overview.gif)


## Limitations

- **Detector recall is the main bottleneck.** The identity library cannot assign an ID when YOLO produces no usable detection. This explains the low single-target IDF1 despite good box and mask IoU on matched detections.
- **The long single-target sequence is not a strong identity-competition test.** The 300-frame multi-object sequence is the better test of same-class identity separation.
- **No 6-D pose metric is reported.** ObjectHunter currently evaluates RGB image-space boxes, masks, centers, and persistent IDs; it does not estimate BOP-style 6-D object pose.
- **External baselines are not fully apples-to-apples yet.** ByteTrack and BoT-SORT were compared on the controlled simulation split. A complete real-data comparison requires exporting one fixed detection stream and running every tracker on the same real sequences.
- **Raw datasets and model weights are not committed.** The report stores compact summary data and demo media; the official dataset download steps remain in the README.

## Next stage

1. Calibrate DINOv2 gallery thresholds on held-out sequences and publish per-sequence confidence intervals.
2. Improve detector recall with more YCB training data, hard-negative mining, augmentation, and calibrated per-class thresholds.
3. Add a track-before-detect fallback that uses motion and short-term appearance evidence to bridge detector misses without inflating false positives.
4. Report same-class confusion, recovery latency, and HOTA in addition to IDF1.
5. Run ByteTrack, BoT-SORT, and ObjectHunter from the same saved detections on the real benchmark.
6. Add a separate 6-D pose branch only if pose estimation is required; keep it separate from the current identity-tracking claims.

## Reproduce

```powershell
python -m pytest tests -q
python scripts/evaluate_ycbv.py --dataset-root data/ycbv --max-frames 900
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Real --max-frames 300 --tracker objecthunter
python scripts/evaluate_ycbmultitrack_clean.py --dataset-root data/YCBMultiTrack-Real --model yolo11n-seg.pt --device 0 --confidence 0.35 --no-dino --output outputs/benchmarks/clean_real_pretrained_nodino_full.json
python scripts/evaluate_ycbmultitrack_clean.py --dataset-root data/YCBMultiTrack-Real --model runs/segment/outputs/ycb_training/yolo11n_ycb/weights/best.pt --device 0 --confidence 0.35 --no-dino --output outputs/benchmarks/clean_real_finetuned_nodino_full.json
python scripts/evaluate_ycbmultitrack_clean.py --dataset-root data/YCBMultiTrack-Real --model runs/segment/outputs/ycb_training/yolo11n_ycb/weights/best.pt --device 0 --confidence 0.35 --embedder-model models/dinov2-small --dino-batch-size 32 --output outputs/benchmarks/clean_real_finetuned_dino_full.json
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Sim --tracker objecthunter
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Sim --tracker bytetrack
python scripts/evaluate_ycbmultitrack.py --dataset-root data/YCBMultiTrack-Sim --tracker botsort
python scripts/create_report_gifs.py
```

The clean matrix used by this report is stored in [`docs/data/clean_real_matrix_summary.json`](data/clean_real_matrix_summary.json). The compact legacy benchmark summary is in [`docs/data/benchmark_summary.json`](data/benchmark_summary.json), and the complete real-sequence frame inventory is in [`docs/data/real_sequence_inventory.json`](data/real_sequence_inventory.json). Raw benchmark JSON files remain under the local ignored `outputs/benchmarks/` directory because the datasets and model weights are not repository artifacts.
