from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple
from uuid import uuid4

import cv2
import numpy as np

from app.config import Settings, get_settings
from app.services.plates import coerce_plate_candidate


@dataclass
class PlateDetection:
    crop: np.ndarray
    box: tuple[int, int, int, int]
    confidence: float


@dataclass
class RecognitionResult:
    plate: Optional[str]
    confirmations: int
    confidence: Optional[float]
    frame_url: Optional[str]
    raw_candidates: list[str]
    detector_mode: str


class VisionService:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.settings.processed_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.reader = None
        self.detector_mode = "heuristic"

    def _load_detector(self):
        if self.model is not None:
            return
        if self.settings.model_path.exists():
            from ultralytics import YOLO

            self.model = YOLO(str(self.settings.model_path))
            self.detector_mode = "yolo11"

    def _load_reader(self):
        if self.reader is None:
            import easyocr

            self.settings.ocr_model_dir.mkdir(parents=True, exist_ok=True)
            self.settings.ocr_user_network_dir.mkdir(parents=True, exist_ok=True)
            self.reader = easyocr.Reader(
                ["en"],
                gpu=False,
                model_storage_directory=str(self.settings.ocr_model_dir),
                user_network_directory=str(self.settings.ocr_user_network_dir),
                detector=False,
            )

    def recognize_video(self, video_path: Path, direction: str) -> RecognitionResult:
        self._load_detector()
        self._load_reader()

        capture = cv2.VideoCapture(str(video_path))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        frame_step = max(1, int(round(fps * self.settings.sample_interval_seconds)))

        votes: Counter[str] = Counter()
        confidences: dict[str, list[float]] = {}
        raw_candidates: list[str] = []
        best_frame = None
        best_box = None
        last_frame = None
        frame_index = 0

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            last_frame = frame
            if frame_index % frame_step != 0:
                frame_index += 1
                continue

            detections = list(self._detect_plates(frame))
            for detection in detections:
                texts = self._read_text(detection.crop)
                for text, ocr_confidence in texts:
                    raw_candidates.append(text)
                    plate = coerce_plate_candidate(text)
                    if plate is None:
                        continue
                    combined_confidence = round(float(detection.confidence * ocr_confidence), 4)
                    previous_best = max(confidences.get(plate, [0]))
                    votes[plate] += 1
                    confidences.setdefault(plate, []).append(combined_confidence)
                    if best_frame is None or combined_confidence > previous_best:
                        best_frame = frame.copy()
                        best_box = detection.box

            frame_index += 1

        capture.release()

        plate = None
        confirmations = 0
        confidence = None
        if votes:
            plate, confirmations = votes.most_common(1)[0]
            confidence = round(sum(confidences[plate]) / len(confidences[plate]), 4)
            if confirmations < self.settings.min_confirmations:
                plate = None

        frame_url = self._save_preview_frame(
            frame=best_frame if best_frame is not None else last_frame,
            box=best_box,
            direction=direction,
        )

        return RecognitionResult(
            plate=plate,
            confirmations=confirmations,
            confidence=confidence,
            frame_url=frame_url,
            raw_candidates=raw_candidates[-10:],
            detector_mode=self.detector_mode,
        )

    def _detect_plates(self, frame: np.ndarray) -> Iterable[PlateDetection]:
        if self.model is not None:
            result = self.model.predict(frame, verbose=False)[0]
            for box in result.boxes:
                x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                yield PlateDetection(crop=crop, box=(x1, y1, x2, y2), confidence=float(box.conf[0]))
            return

        yield from self._heuristic_plate_detection(frame)

    def _heuristic_plate_detection(self, frame: np.ndarray) -> Iterable[PlateDetection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.bilateralFilter(gray, 11, 17, 17)
        _, threshold = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        height, width = gray.shape[:2]
        frame_area = height * width
        candidates: list[PlateDetection] = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            aspect_ratio = w / max(h, 1)
            if area < frame_area * 0.0007 or area > frame_area * 0.08:
                continue
            if not (2.2 <= aspect_ratio <= 7.5):
                continue
            x1, y1, x2, y2 = self._expand_plate_box(frame, x, y, x + w, y + h)
            crop = frame[y1:y2, x1:x2]
            candidates.append(
                PlateDetection(
                    crop=crop,
                    box=(x1, y1, x2, y2),
                    confidence=0.55,
                )
            )

        candidates.extend(self._edge_plate_candidates(frame, gray))
        candidates = self._deduplicate_candidates(candidates)
        candidates.sort(key=lambda item: (item.box[2] - item.box[0]) * (item.box[3] - item.box[1]), reverse=True)
        yield from candidates[:8]

    def _read_text(self, crop: np.ndarray) -> list[tuple[str, float]]:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        enlarged = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        normalized = cv2.equalizeHist(enlarged)
        _, otsu = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(
            normalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )

        texts: list[tuple[str, float]] = []
        for image in (normalized, otsu, adaptive):
            results = self.reader.recognize(
                image,
                detail=1,
                paragraph=False,
                allowlist="ABEKMHOPCTYX0123456789",
            )
            texts.extend((text, float(confidence)) for _, text, confidence in results)
        return texts

    @staticmethod
    def _expand_plate_box(
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> tuple[int, int, int, int]:
        width = x2 - x1
        height = y2 - y1
        frame_height, frame_width = frame.shape[:2]
        return (
            max(0, int(x1 - width * 0.06)),
            max(0, int(y1 - height * 0.12)),
            min(frame_width, int(x2 + width * 0.55)),
            min(frame_height, int(y2 + height * 0.12)),
        )

    def _edge_plate_candidates(self, frame: np.ndarray, gray: np.ndarray) -> list[PlateDetection]:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        gradient = cv2.Sobel(clahe, cv2.CV_8U, 1, 0, ksize=3)
        _, threshold = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5))
        closed = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        height, width = gray.shape[:2]
        frame_area = height * width
        detections: list[PlateDetection] = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            aspect_ratio = w / max(h, 1)
            if area < frame_area * 0.00045 or area > frame_area * 0.08:
                continue
            if not (2.1 <= aspect_ratio <= 8.5):
                continue
            x1, y1, x2, y2 = self._expand_plate_box(frame, x, y, x + w, y + h)
            crop = frame[y1:y2, x1:x2]
            detections.append(
                PlateDetection(
                    crop=crop,
                    box=(x1, y1, x2, y2),
                    confidence=0.48,
                )
            )

        return detections

    @staticmethod
    def _deduplicate_candidates(candidates: list[PlateDetection]) -> list[PlateDetection]:
        unique: list[PlateDetection] = []
        for candidate in candidates:
            if any(VisionService._iou(candidate.box, item.box) > 0.55 for item in unique):
                continue
            unique.append(candidate)
        return unique

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
        inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
        inter_width = max(0, inter_x2 - inter_x1)
        inter_height = max(0, inter_y2 - inter_y1)
        inter_area = inter_width * inter_height
        if inter_area == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter_area / float(area_a + area_b - inter_area)

    def _save_preview_frame(
        self,
        frame: Optional[np.ndarray],
        box: Optional[Tuple[int, int, int, int]],
        direction: str,
    ) -> Optional[str]:
        if frame is None:
            return None

        annotated = frame.copy()
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (68, 255, 170), 3)

        filename = f"{direction}-{uuid4().hex[:10]}.jpg"
        output_path = self.settings.processed_dir / filename
        cv2.imwrite(str(output_path), annotated)
        return f"/static/processed/{filename}"
