"""
ParkPulse AI — Vehicle Detection & Illegal-Parking Classification Module
============================================================================
Production-ready computer-vision component for the live half of the system
(the historical-data half is data_preprocessing.py / severity_scoring.py /
predictive_model.py). This module is what plugs into CCTV, drone or
roadside-camera feeds to do real-time illegal-parking detection.

Pipeline per frame:
    1. Vehicle detection                -> YOLOv8 (ultralytics)
    2. Multi-frame tracking              -> simple IoU tracker (swap in
                                             DeepSORT/ByteTrack for production)
    3. Curb / no-parking zone check      -> point-in-polygon test against a
                                             per-camera zone mask drawn once
                                             during camera setup
    4. Dwell-time check                  -> a vehicle is only flagged once it
                                             has stayed inside a restricted
                                             zone beyond a configurable
                                             threshold (avoids flagging cars
                                             that are just slowing down)
    5. Violation classification          -> double parking / no-parking /
                                             bus-stop blocking / intersection
                                             blocking, using zone metadata
    6. Emits a violation event           -> same schema as the historical
                                             CSV (lat, lon, vehicle_type,
                                             violation_tags, timestamp) so it
                                             feeds the exact same
                                             severity_scoring.py /
                                             predictive_model.py pipeline
                                             built for the historical data.

Honesty note: this dataset is a violation *log*, not video, so this module
cannot be trained/validated against the CSV used elsewhere in the project.
It is included because the brief explicitly asks for CCTV/drone-based
detection; treat it as the integration-ready component a deployment team
would wire a live camera feed into, not as something benchmarked on this
specific dataset.

Usage:
    python src/vehicle_detection.py --source 0                  # webcam
    python src/vehicle_detection.py --source rtsp://camera_ip    # CCTV feed
    python src/vehicle_detection.py --source path/to/video.mp4
"""

import argparse
import time
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

VEHICLE_CLASS_NAMES = {2: "CAR", 3: "MOTOR CYCLE", 5: "BUS (BMTC/KSRTC)", 7: "LGV"}  # COCO ids
DWELL_THRESHOLD_SECONDS = 90   # a stationary vehicle must dwell this long to count as "parked"


@dataclass
class RestrictedZone:
    """A no-parking / bus-stop / junction-approach polygon drawn once per camera."""
    name: str
    polygon: List[Tuple[float, float]]   # pixel coords, clockwise
    violation_tags: List[str]            # e.g. ["NO PARKING", "PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC"]
    lat: float
    lon: float


@dataclass
class TrackedVehicle:
    track_id: int
    vehicle_type: str
    bbox: Tuple[float, float, float, float]
    first_seen: float
    last_centroid: Tuple[float, float] = None
    in_zone_since: dict = field(default_factory=dict)   # zone_name -> timestamp
    flagged_zones: set = field(default_factory=set)


def point_in_polygon(point, polygon) -> bool:
    x, y = point
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class IllegalParkingDetector:
    """Wraps a YOLOv8 model + lightweight IoU tracker + zone/dwell logic."""

    def __init__(self, zones: List[RestrictedZone], model_path: str = "yolov8n.pt",
                 conf: float = 0.35, dwell_seconds: int = DWELL_THRESHOLD_SECONDS):
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
        except Exception as e:  # pragma: no cover - environment without ultralytics/weights
            self.model = None
            self._import_error = e
        self.zones = zones
        self.conf = conf
        self.dwell_seconds = dwell_seconds
        self.tracks: dict[int, TrackedVehicle] = {}
        self._next_id = 0

    # -- detection --------------------------------------------------
    def detect(self, frame: np.ndarray):
        if self.model is None:
            raise RuntimeError(
                f"ultralytics/YOLO weights unavailable ({self._import_error}). "
                "Install with `pip install ultralytics` and ensure the camera "
                "host can reach the model-weights download once at setup time."
            )
        results = self.model.predict(frame, conf=self.conf, classes=list(VEHICLE_CLASS_NAMES), verbose=False)
        boxes = []
        for r in results:
            for b in r.boxes:
                cls = int(b.cls[0])
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                boxes.append((VEHICLE_CLASS_NAMES.get(cls, "OTHERS"), (x1, y1, x2, y2)))
        return boxes

    # -- tracking (simple greedy IoU matching) -----------------------
    def _match_tracks(self, boxes, now):
        unmatched = list(range(len(boxes)))
        for tid, tr in list(self.tracks.items()):
            best_iou, best_j = 0.0, None
            for j in unmatched:
                score = iou(tr.bbox, boxes[j][1])
                if score > best_iou:
                    best_iou, best_j = score, j
            if best_iou > 0.3:
                vtype, bbox = boxes[best_j]
                tr.bbox = bbox
                tr.vehicle_type = vtype
                unmatched.remove(best_j)
        for j in unmatched:
            vtype, bbox = boxes[j]
            self.tracks[self._next_id] = TrackedVehicle(
                track_id=self._next_id, vehicle_type=vtype, bbox=bbox, first_seen=now
            )
            self._next_id += 1

    # -- zone / dwell-time violation logic ---------------------------
    def _check_zones(self, now):
        events = []
        for tr in self.tracks.values():
            cx = (tr.bbox[0] + tr.bbox[2]) / 2
            cy = (tr.bbox[1] + tr.bbox[3]) / 2
            for zone in self.zones:
                inside = point_in_polygon((cx, cy), zone.polygon)
                if inside:
                    tr.in_zone_since.setdefault(zone.name, now)
                    dwell = now - tr.in_zone_since[zone.name]
                    if dwell >= self.dwell_seconds and zone.name not in tr.flagged_zones:
                        tr.flagged_zones.add(zone.name)
                        events.append({
                            "track_id": tr.track_id,
                            "vehicle_type": tr.vehicle_type,
                            "zone": zone.name,
                            "violation_tags": zone.violation_tags,
                            "latitude": zone.lat,
                            "longitude": zone.lon,
                            "dwell_seconds": round(dwell, 1),
                            "timestamp": now,
                        })
                else:
                    tr.in_zone_since.pop(zone.name, None)
        return events

    def process_frame(self, frame: np.ndarray, now: float = None):
        now = now or time.time()
        boxes = self.detect(frame)
        self._match_tracks(boxes, now)
        return self._check_zones(now)


def to_violation_record(event: dict) -> dict:
    """Reshape a live CV event into the same schema severity_scoring.py expects."""
    return {
        "latitude": event["latitude"],
        "longitude": event["longitude"],
        "vehicle_type": event["vehicle_type"],
        "violation_tags": event["violation_tags"],
        "violation_weight": 3 if "DOUBLE PARKING" in event["violation_tags"] else 2,
        "created_ist": event["timestamp"],
        "source": "cctv_live",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 for webcam, path, or rtsp:// URL")
    ap.add_argument("--model", default="yolov8n.pt")
    args = ap.parse_args()

    # demo zone — in production this is drawn once per camera via a setup UI
    demo_zone = RestrictedZone(
        name="demo_no_parking_zone",
        polygon=[(50, 400), (600, 400), (600, 480), (50, 480)],
        violation_tags=["NO PARKING"],
        lat=12.9716, lon=77.5946,
    )
    detector = IllegalParkingDetector(zones=[demo_zone], model_path=args.model)

    try:
        import cv2
    except ImportError:
        print("opencv-python not installed — install with `pip install opencv-python` to run on a live feed.")
        return

    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open source: {args.source}")
        return

    print("Streaming... press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        events = detector.process_frame(frame)
        for e in events:
            print("VIOLATION:", to_violation_record(e))
        cv2.imshow("ParkPulse AI - Live Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()


if __name__ == "__main__":
    main()
