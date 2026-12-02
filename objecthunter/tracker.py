from __future__ import annotations

import numpy as np
from .association import associate, bbox_iou, gallery_similarity
from .kalman import ConstantVelocityKalman
from .memory import ObjectMemory
from .types import Detection, Lifecycle


class _TrackView:
    def __init__(self, record, kalman): self.record, self.kalman = record, kalman
    @property
    def class_name(self): return self.record.class_name
    @property
    def gallery(self): return self.record.gallery
    @property
    def last_detection(self): return self.record.last_detection


class MultiObjectTracker:
    def __init__(self, memory=None, **kwargs):
        self.cfg = {"confirm_hits":3, "new_track_confirm_hits":None, "pending_timeout_s":1.0, "pending_iou_threshold":.25, "identity_warmup_frames":5, "identity_min_hits":3, "identity_match_threshold":.62, "identity_match_margin":.10, "dormant_timeout_s":3.0, "dormant_ttl_s":3600.0, "max_gallery":20, "mahalanobis_gate":9.21, "appearance_weight":.55, "motion_weight":.35, "iou_weight":.10, "appearance_threshold":.55, "reid_threshold":.62, "ambiguity_margin":.08, "process_noise":1.0, "measurement_noise":.02, "single_target":False}
        self.cfg.update(kwargs)
        if self.cfg["new_track_confirm_hits"] is None:
            self.cfg["new_track_confirm_hits"] = self.cfg["confirm_hits"]
        self.memory = memory or ObjectMemory(**{k:self.cfg[k] for k in ["confirm_hits","dormant_timeout_s","dormant_ttl_s","max_gallery"]})
        self.filters: dict[int, ConstantVelocityKalman] = {}
        self.pending: list[dict] = []
        self.identity_library: dict[int, dict] = {}
        self.frame_index = 0
        self.last_timestamp: float | None = None

    def _position(self, d): return np.asarray(d.world_position if d.world_position is not None else d.center, float)

    def _promote_or_buffer(self, detection, timestamp: float) -> int:
        """Require causal temporal persistence before creating a new track."""
        self.pending = [
            item for item in self.pending
            if timestamp - item["last_timestamp"] <= self.cfg["pending_timeout_s"]
        ]
        candidates = []
        for index, item in enumerate(self.pending):
            if item["last_timestamp"] == timestamp or item["class_name"] != detection.class_name:
                continue
            overlap = bbox_iou(item["detection"].bbox, detection.bbox)
            if overlap >= self.cfg["pending_iou_threshold"]:
                candidates.append((overlap, index))
        if candidates:
            _, index = max(candidates)
            item = self.pending[index]
            item["hits"] += 1
            item["last_timestamp"] = timestamp
            item["detection"] = detection
            if item["hits"] >= self.cfg["new_track_confirm_hits"]:
                self.pending.pop(index)
                return item["hits"]
            return 0
        self.pending.append({
            "class_name": detection.class_name,
            "detection": detection,
            "last_timestamp": timestamp,
            "hits": 1,
        })
        return 1 if self.cfg["new_track_confirm_hits"] <= 1 else 0

    @staticmethod
    def _normalized(value):
        value = np.asarray(value, float)
        norm = np.linalg.norm(value)
        return value / norm if norm else value

    def _register_identity(self, obj):
        """Update the persistent identity library from a confirmed track."""
        minimum_hits = min(self.cfg["identity_min_hits"], self.cfg["confirm_hits"])
        if obj.lifecycle == Lifecycle.TENTATIVE or obj.observation_count < minimum_hits:
            return
        embeddings = [np.asarray(item, float) for item in obj.gallery if item is not None]
        if not embeddings:
            return
        prototype = self._normalized(np.mean(embeddings[-self.cfg["max_gallery"]:], axis=0))
        record = self.identity_library.get(obj.object_id)
        if record is not None:
            # Slow prototype updates prevent one bad crop from changing identity.
            prototype = self._normalized(.85 * record["prototype"] + .15 * prototype)
        self.identity_library[obj.object_id] = {
            "class_name": obj.class_name,
            "prototype": prototype,
            "gallery": embeddings[-self.cfg["max_gallery"]:],
            "last_seen": obj.last_observed_at,
        }

    def _library_match(self, detection, excluded_ids):
        """Find a clear same-class identity-library match for a detection."""
        if detection.embedding is None or self.frame_index < self.cfg["identity_warmup_frames"]:
            return None
        candidates = []
        for object_id, record in self.identity_library.items():
            if object_id in excluded_ids or record["class_name"] != detection.class_name:
                continue
            obj = self.memory.objects.get(object_id)
            if obj is None or obj.lifecycle == Lifecycle.TENTATIVE:
                continue
            gallery = [record["prototype"], *record["gallery"]]
            similarity = gallery_similarity(detection.embedding, gallery)
            if similarity is not None and similarity >= self.cfg["identity_match_threshold"]:
                candidates.append((similarity, obj))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates:
            return None
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < self.cfg["identity_match_margin"]:
            return None
        return candidates[0][1]

    def reset(self):
        self.memory.reset()
        self.filters.clear()
        self.pending.clear()
        self.identity_library.clear()
        self.frame_index = 0
        self.last_timestamp = None

    def update(self, detections: list[Detection], timestamp: float):
        dt = 0 if self.last_timestamp is None else max(0, timestamp-self.last_timestamp)
        active = [o for o in self.memory.objects.values() if o.lifecycle in (Lifecycle.TENTATIVE, Lifecycle.TRACKED, Lifecycle.OCCLUDED)]
        views = []
        for o in active:
            f = self.filters.setdefault(o.object_id, ConstantVelocityKalman(o.state[:2], o.covariance, self.cfg["process_noise"], self.cfg["measurement_noise"]))
            f.x, f.P = o.state.copy(), o.covariance.copy(); f.predict(dt); o.state, o.covariance = f.x.copy(), f.P.copy()
            views.append(_TrackView(o, f))
        matches, unmatched_tracks, unmatched_dets, _ = associate(detections, views, appearance_weight=self.cfg["appearance_weight"], motion_weight=self.cfg["motion_weight"], iou_weight=self.cfg["iou_weight"], gate=self.cfg["mahalanobis_gate"], appearance_threshold=self.cfg["appearance_threshold"], ambiguity_margin=self.cfg["ambiguity_margin"])
        matched_ids = set()
        for ti, di in matches:
            view, det = views[ti], detections[di]; view.kalman.update(self._position(det)); view.record.state, view.record.covariance = view.kalman.x.copy(), view.kalman.P.copy()
            self.memory.observe(view.record, det, timestamp, view.kalman.x, view.kalman.P); self._register_identity(view.record); matched_ids.add(view.record.object_id)
        for ti in unmatched_tracks:
            o = views[ti].record; self.memory.miss(o, timestamp, dt)
        # Dormant re-identification intentionally uses gallery/class only; old position is not a gate.
        dormant = [o for o in self.memory.objects.values() if o.lifecycle == Lifecycle.DORMANT and o.object_id not in matched_ids]
        consumed = set()
        for di in list(unmatched_dets):
            det = detections[di]; candidates = [(gallery_similarity(det.embedding, o.gallery), o) for o in dormant if o.class_name == det.class_name and det.embedding is not None and o.gallery]
            candidates = sorted([(s,o) for s,o in candidates if s is not None], reverse=True, key=lambda x:x[0])
            reidentified = None
            if candidates and candidates[0][0] >= self.cfg["reid_threshold"] and (len(candidates)==1 or candidates[0][0]-candidates[1][0] >= self.cfg["ambiguity_margin"]):
                reidentified = candidates[0][1]
            elif self.cfg["single_target"] and len(dormant) == 1:
                # A sequence explicitly constrained to one detector class has
                # one valid identity to recover. This is deliberately opt-in;
                # multi-instance tracking still requires appearance evidence.
                reidentified = dormant[0]
            if reidentified is not None:
                o = reidentified; f = ConstantVelocityKalman(self._position(det), process_noise=self.cfg["process_noise"], measurement_noise=self.cfg["measurement_noise"]); self.filters[o.object_id] = f
                self.memory.observe(o, det, timestamp, f.x, f.P, reidentified=True); self._register_identity(o); matched_ids.add(o.object_id); consumed.add(di)
        # Rescue an active or occluded library identity when normal association
        # rejected a detection because of a brief motion/IoU ambiguity.
        for di in list(unmatched_dets):
            if di in consumed:
                continue
            det = detections[di]
            rescued = self._library_match(det, matched_ids)
            if rescued is None:
                continue
            f = self.filters.get(rescued.object_id)
            if f is None:
                f = ConstantVelocityKalman(self._position(det), process_noise=self.cfg["process_noise"], measurement_noise=self.cfg["measurement_noise"])
                self.filters[rescued.object_id] = f
            f.x, f.P = rescued.state.copy(), rescued.covariance.copy()
            f.update(self._position(det))
            was_dormant = rescued.lifecycle == Lifecycle.DORMANT
            rescued.state, rescued.covariance = f.x.copy(), f.P.copy()
            self.memory.observe(rescued, det, timestamp, f.x, f.P, reidentified=was_dormant)
            self._register_identity(rescued)
            matched_ids.add(rescued.object_id)
            consumed.add(di)
        for di in unmatched_dets:
            if di in consumed: continue
            det = detections[di]
            confirmed_hits = self._promote_or_buffer(det, timestamp)
            if not confirmed_hits:
                continue
            p = self._position(det); f = ConstantVelocityKalman(p, process_noise=self.cfg["process_noise"], measurement_noise=self.cfg["measurement_noise"]); o = self.memory.create(det.class_name, timestamp, f.x, f.P, det); o.observation_count = max(0, confirmed_hits - 1); self.filters[o.object_id] = f
            self.memory.observe(o, det, timestamp, f.x, f.P)
            self._register_identity(o)
        self.memory.prune(timestamp); self.last_timestamp = timestamp; self.frame_index += 1
        return list(self.memory.objects.values())
