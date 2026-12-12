"""Task 3: Real-time facial expression recognition using OpenCV and the selected CNN.

Pipeline overview
-----------------
1. Load the trained checkpoint saved by Task 1 or Task 2 (defaults to the final
   selected Task 2 model in ``outputs/final_model/``), restoring ``BaselineCNN``
   from ``model_kwargs`` and retrieving the training-set normalisation stats.
2. Capture frames from a webcam (or an offline image/video for testing), convert
   each frame to greyscale, and detect faces with OpenCV's Haar cascade classifier.
3. For each detected face: crop from the un-equalised greyscale frame, resize to
   48x48, scale to [0, 1], and standardise with ``(x - mean) / std`` so inference
   preprocessing matches training preprocessing exactly.
4. Run a single batched forward pass through the CNN, apply softmax to obtain
   class confidence scores, optionally apply per-face EMA temporal smoothing to
   reduce frame-to-frame flicker, and render the annotated feed in real time.

Interpretation note
-------------------
Predictions represent classifications of visible facial expressions based on
FER2013 training labels, not definitive assessments of a person's internal
emotional state.

Examples
--------
Run live webcam inference with the selected final Task 2 model::

    python task3_webcam.py

Compare against the Task 1 baseline model::

    python task3_webcam.py --checkpoint outputs/task1_baseline/baseline_cnn.pt

Record a demo clip and log frame predictions to CSV::

    python task3_webcam.py --record outputs/task3_webcam/demo.mp4 --log-csv outputs/task3_webcam/predictions.csv

Run on a static image (no webcam required)::

    python task3_webcam.py --image path/to/photo.jpg --save-output outputs/task3_webcam/result.png --no-display
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from src.config import IMAGE_SIZE, OUTPUT_DIR
from src.model import BaselineCNN, count_parameters


FINAL_MODEL_DIR = OUTPUT_DIR / "final_model"
DEFAULT_OUTPUT_DIR = OUTPUT_DIR / "task3_webcam"
WINDOW_TITLE = "PUSL3123 Task 3 - Real-Time Facial Expression Recognition"

# Distinct BGR colours per FER2013 expression class for clear visual separation.
CLASS_COLOURS_BGR: dict[str, tuple[int, int, int]] = {
    "angry": (55, 65, 235),
    "disgust": (45, 165, 95),
    "fear": (205, 95, 185),
    "happy": (60, 200, 80),
    "neutral": (195, 180, 150),
    "sad": (225, 135, 55),
    "surprise": (40, 200, 245),
}
DEFAULT_COLOUR_BGR = (220, 220, 220)


@dataclass(frozen=True)
class LoadedModel:
    """Trained CNN together with the metadata needed for matching preprocessing."""

    model: BaselineCNN
    classes: list[str]
    mean: float
    std: float
    device: torch.device
    checkpoint_path: Path
    model_kwargs: dict
    num_parameters: int


@dataclass(frozen=True)
class FacePrediction:
    """Detection bounding box, probabilities, and preprocessed 48x48 preview crop."""

    box: tuple[int, int, int, int]  # (x, y, w, h)
    label: str
    confidence: float
    probabilities: np.ndarray
    raw_probabilities: np.ndarray
    crop_48: np.ndarray  # uint8 (48, 48) fed into the CNN before standardisation


def resolve_default_checkpoint(final_dir: Path = FINAL_MODEL_DIR) -> Path:
    """Locate the final selected model checkpoint in ``outputs/final_model/``."""
    preferred = final_dir / "dropout_25.pt"
    if preferred.is_file():
        return preferred

    candidates = sorted(final_dir.glob("*.pt")) if final_dir.is_dir() else []
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise FileNotFoundError(
            f"Multiple checkpoints found in {final_dir} ({names}). "
            "Pass --checkpoint explicitly to choose one."
        )
    raise FileNotFoundError(
        f"No model checkpoint found in {final_dir}. "
        "Pass --checkpoint pointing to a trained .pt file "
        "(e.g. outputs/task1_baseline/baseline_cnn.pt)."
    )


def load_model(checkpoint_path: Path, device: torch.device) -> LoadedModel:
    """Load a checkpoint saved in the shared Task 1 / Task 2 dictionary format."""
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    required_keys = {"model_state", "model_kwargs", "classes", "mean", "std"}
    missing = required_keys.difference(ckpt.keys())
    if missing:
        raise KeyError(
            f"Checkpoint {checkpoint_path.name} is missing required keys: {sorted(missing)}"
        )

    model = BaselineCNN(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    mean = float(ckpt["mean"])
    std = float(ckpt["std"])
    if std <= 0:
        raise ValueError(f"Invalid normalisation std in checkpoint: {std}")

    return LoadedModel(
        model=model,
        classes=list(ckpt["classes"]),
        mean=mean,
        std=std,
        device=device,
        checkpoint_path=checkpoint_path,
        model_kwargs=dict(ckpt["model_kwargs"]),
        num_parameters=count_parameters(model),
    )


class FaceDetector:
    """OpenCV Haar cascade frontal face detector.

    Histogram equalisation is applied only to the detector's greyscale input so
    face detection remains reliable under uneven lighting, while the CNN still
    receives raw (un-equalised) pixel intensities matching FER2013 training.
    """

    def __init__(
        self,
        cascade_path: Path | None = None,
        scale_factor: float = 1.15,
        min_neighbors: int = 5,
        min_face_size: int = 48,
    ) -> None:
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                f"Installed OpenCV ({cv2.__version__}) does not include CascadeClassifier "
                "(removed in OpenCV 5.x). Install opencv-python==4.14.0.94 from requirements.txt."
            )

        if cascade_path is None:
            resolved = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        else:
            resolved = cascade_path.resolve()

        if not resolved.is_file():
            raise FileNotFoundError(f"Haar cascade XML not found: {resolved}")

        self.cascade = cv2.CascadeClassifier(str(resolved))
        if self.cascade.empty():
            raise RuntimeError(f"OpenCV failed to load Haar cascade: {resolved}")

        self.cascade_path = resolved
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_size = min_face_size

    def detect(self, gray_frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect faces in a greyscale frame, ordered largest area first."""
        equalised = cv2.equalizeHist(gray_frame)
        raw_boxes = self.cascade.detectMultiScale(
            equalised,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_size, self.min_face_size),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(raw_boxes) == 0:
            return []
        boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in raw_boxes]
        # Largest face first so the probability panel tracks the primary subject.
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes


def crop_and_preprocess_face(
    gray_frame: np.ndarray,
    box: tuple[int, int, int, int],
    mean: float,
    std: float,
    padding: float = 0.0,
) -> tuple[torch.Tensor, np.ndarray, tuple[int, int, int, int]] | None:
    """Crop a face from a greyscale frame and apply training-matched preprocessing.

    Steps match ``src/data.py``:
      1. Crop the detected greyscale face region (clamped safely to frame bounds).
      2. Resize to 48x48 (``IMAGE_SIZE``) using area interpolation when downscaling.
      3. Scale pixel values from [0, 255] to float32 [0, 1] and standardise via
         ``(x - mean) / std`` using the checkpoint's training-partition statistics.

    Returns ``(tensor[1, 48, 48], crop_48_uint8[48, 48], clamped_box)`` or ``None``
    if the box is empty after clamping.
    """
    frame_h, frame_w = gray_frame.shape[:2]
    x, y, w, h = box
    pad_x = int(round(w * padding))
    pad_y = int(round(h * padding))

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_w, x + w + pad_x)
    y2 = min(frame_h, y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None

    face_gray = gray_frame[y1:y2, x1:x2]
    interp = (
        cv2.INTER_AREA
        if (face_gray.shape[0] > IMAGE_SIZE or face_gray.shape[1] > IMAGE_SIZE)
        else cv2.INTER_LINEAR
    )
    crop_48 = cv2.resize(face_gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interp)

    normalised = (crop_48.astype(np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(normalised).unsqueeze(0)  # (1, 48, 48)
    return tensor, crop_48, (x1, y1, x2 - x1, y2 - y1)


class ProbabilitySmoother:
    """Per-face exponential moving average (EMA) smoother for softmax probabilities.

    Raw frame-by-frame predictions on 48x48 greyscale crops can oscillate between
    adjacent classes (such as sad, fear and neutral). Tracking faces by nearest
    centroid allows smoothing to stabilise predictions without blending scores
    across different people in the same frame.
    """

    def __init__(self, alpha: float = 0.4, max_stale_frames: int = 10) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"EMA alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self.max_stale_frames = max_stale_frames
        self._tracks: dict[int, dict] = {}
        self._next_id = 0
        self._frame_idx = 0

    def reset(self) -> None:
        self._tracks.clear()

    def update(
        self,
        boxes: list[tuple[int, int, int, int]],
        raw_probs_list: list[np.ndarray],
        enabled: bool = True,
    ) -> list[np.ndarray]:
        """Update tracks for the current frame and return smoothed probabilities."""
        self._frame_idx += 1
        if not enabled or self.alpha >= 1.0:
            return [p.copy() for p in raw_probs_list]

        matched_track_ids: set[int] = set()
        smoothed_outputs: list[np.ndarray] = []

        for box, raw_probs in zip(boxes, raw_probs_list):
            x, y, w, h = box
            cx, cy = x + w / 2.0, y + h / 2.0
            max_dist = max(w, h) * 0.75

            best_id: int | None = None
            best_dist = float("inf")
            for track_id, track in self._tracks.items():
                if track_id in matched_track_ids:
                    continue
                tcx, tcy = track["center"]
                dist = float(np.hypot(cx - tcx, cy - tcy))
                if dist <= max_dist and dist < best_dist:
                    best_dist = dist
                    best_id = track_id

            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
                ema = raw_probs.copy()
            else:
                ema = self.alpha * raw_probs + (1.0 - self.alpha) * self._tracks[best_id]["probs"]

            self._tracks[best_id] = {
                "center": (cx, cy),
                "probs": ema,
                "last_seen": self._frame_idx,
            }
            matched_track_ids.add(best_id)
            smoothed_outputs.append(ema.copy())

        stale_ids = [
            tid
            for tid, track in self._tracks.items()
            if self._frame_idx - track["last_seen"] > self.max_stale_frames
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        return smoothed_outputs


@torch.no_grad()
def predict_frame(
    frame_bgr: np.ndarray,
    loaded: LoadedModel,
    detector: FaceDetector,
    smoother: ProbabilitySmoother | None = None,
    smooth_enabled: bool = True,
    face_padding: float = 0.0,
) -> list[FacePrediction]:
    """Detect all faces in a BGR frame and run batched CNN expression inference."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    boxes = detector.detect(gray)
    if not boxes:
        if smoother is not None:
            smoother.update([], [], enabled=smooth_enabled)
        return []

    tensors: list[torch.Tensor] = []
    crops_48: list[np.ndarray] = []
    valid_boxes: list[tuple[int, int, int, int]] = []

    for box in boxes:
        prepared = crop_and_preprocess_face(
            gray, box, loaded.mean, loaded.std, padding=face_padding
        )
        if prepared is None:
            continue
        tensor, crop_48, clamped_box = prepared
        tensors.append(tensor)
        crops_48.append(crop_48)
        valid_boxes.append(clamped_box)

    if not tensors:
        return []

    batch = torch.stack(tensors, dim=0).to(loaded.device)  # (N, 1, 48, 48)
    logits = loaded.model(batch)
    raw_probs_batch = torch.softmax(logits, dim=1).cpu().numpy()
    raw_probs_list = [raw_probs_batch[i] for i in range(len(valid_boxes))]

    if smoother is not None:
        final_probs_list = smoother.update(valid_boxes, raw_probs_list, enabled=smooth_enabled)
    else:
        final_probs_list = raw_probs_list

    predictions: list[FacePrediction] = []
    for box, crop_48, probs, raw_probs in zip(
        valid_boxes, crops_48, final_probs_list, raw_probs_list
    ):
        top_idx = int(np.argmax(probs))
        predictions.append(
            FacePrediction(
                box=box,
                label=loaded.classes[top_idx],
                confidence=float(probs[top_idx]),
                probabilities=probs,
                raw_probabilities=raw_probs,
                crop_48=crop_48,
            )
        )
    return predictions


def _draw_translucent_rect(
    image: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    colour: tuple[int, int, int],
    alpha: float,
) -> None:
    """Draw a semi-transparent filled rectangle directly onto ``image``."""
    h, w = image.shape[:2]
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(w, pt2[0]), min(h, pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = image[y1:y2, x1:x2]
    overlay = np.full_like(roi, colour, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def draw_overlay(
    frame_bgr: np.ndarray,
    predictions: list[FacePrediction],
    classes: list[str],
    model_name: str,
    fps: float,
    smooth_enabled: bool,
    smooth_alpha: float,
    show_prob_panel: bool = True,
    show_input_preview: bool = False,
    is_recording: bool = False,
    status_flash: str = "",
) -> np.ndarray:
    """Render face boxes, labels, probability bars, and status HUD onto a frame copy."""
    canvas = frame_bgr.copy()
    frame_h, frame_w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Bounding boxes and per-face expression labels.
    for pred in predictions:
        x, y, w, h = pred.box
        colour = CLASS_COLOURS_BGR.get(pred.label.lower(), DEFAULT_COLOUR_BGR)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, 2, cv2.LINE_AA)

        label_text = f"{pred.label.capitalize()} ({pred.confidence * 100:.1f}%)"
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, 0.62, 2)
        pill_h = text_h + baseline + 10
        pill_y1 = y - pill_h if y - pill_h >= 34 else y + h
        pill_y2 = pill_y1 + pill_h
        pill_x1 = max(0, min(x, frame_w - text_w - 14))
        pill_x2 = min(frame_w, pill_x1 + text_w + 14)

        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), colour, cv2.FILLED)
        cv2.putText(
            canvas,
            label_text,
            (pill_x1 + 7, pill_y2 - baseline - 4),
            font,
            0.62,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

    # 2. Top status bar (model, FPS, face count, smoothing state, REC indicator).
    _draw_translucent_rect(canvas, (0, 0), (frame_w, 32), (20, 20, 20), 0.72)
    smooth_tag = f"EMA({smooth_alpha:.2f})" if smooth_enabled and smooth_alpha < 1.0 else "RAW"
    face_word = "face" if len(predictions) == 1 else "faces"
    header = f"Model: {model_name}  |  {fps:4.1f} FPS  |  {len(predictions)} {face_word}  |  {smooth_tag}"
    cv2.putText(canvas, header, (10, 22), font, 0.50, (235, 235, 235), 1, cv2.LINE_AA)

    if is_recording:
        rec_x = frame_w - 78
        cv2.circle(canvas, (rec_x, 16), 6, (40, 40, 235), cv2.FILLED, cv2.LINE_AA)
        cv2.putText(canvas, "REC", (rec_x + 12, 21), font, 0.52, (80, 80, 255), 2, cv2.LINE_AA)

    # 3. Live probability breakdown panel for the primary (largest) face.
    if show_prob_panel:
        panel_w = 232
        row_h = 22
        panel_h = 30 + len(classes) * row_h + 10
        px1 = max(10, frame_w - panel_w - 10)
        py1 = 42
        px2 = px1 + panel_w
        py2 = min(frame_h - 36, py1 + panel_h)
        _draw_translucent_rect(canvas, (px1, py1), (px2, py2), (20, 20, 20), 0.72)
        cv2.putText(
            canvas,
            "Class Probabilities",
            (px1 + 10, py1 + 20),
            font,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        if predictions:
            primary = predictions[0]
            top_idx = int(np.argmax(primary.probabilities))
            bar_x = px1 + 82
            bar_max_w = panel_w - 144
            for i, cls_name in enumerate(classes):
                prob = float(primary.probabilities[i])
                ry = py1 + 38 + i * row_h
                if ry > py2 - 6:
                    break
                colour = CLASS_COLOURS_BGR.get(cls_name.lower(), DEFAULT_COLOUR_BGR)
                text_col = (255, 255, 255) if i == top_idx else (185, 185, 185)
                cv2.putText(
                    canvas,
                    f"{cls_name.capitalize():<8}",
                    (px1 + 10, ry),
                    font,
                    0.43,
                    text_col,
                    1,
                    cv2.LINE_AA,
                )
                cv2.rectangle(
                    canvas,
                    (bar_x, ry - 10),
                    (bar_x + bar_max_w, ry + 1),
                    (55, 55, 55),
                    cv2.FILLED,
                )
                fill_w = max(1, int(round(bar_max_w * prob))) if prob > 0.005 else 0
                if fill_w > 0:
                    cv2.rectangle(
                        canvas,
                        (bar_x, ry - 10),
                        (bar_x + fill_w, ry + 1),
                        colour,
                        cv2.FILLED,
                    )
                cv2.putText(
                    canvas,
                    f"{prob * 100:4.1f}%",
                    (bar_x + bar_max_w + 6, ry),
                    font,
                    0.40,
                    text_col,
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                canvas,
                "No face detected",
                (px1 + 10, py1 + 48),
                font,
                0.46,
                (170, 170, 170),
                1,
                cv2.LINE_AA,
            )

    # 4. Optional 48x48 CNN input preview inset (helpful for implementation demos).
    if show_input_preview and predictions:
        preview_size = 112
        preview_gray = cv2.resize(
            predictions[0].crop_48, (preview_size, preview_size), interpolation=cv2.INTER_NEAREST
        )
        preview_bgr = cv2.cvtColor(preview_gray, cv2.COLOR_GRAY2BGR)
        ix2 = frame_w - 12
        iy2 = frame_h - 42
        ix1 = ix2 - preview_size
        iy1 = iy2 - preview_size
        if ix1 >= 10 and iy1 >= 40:
            _draw_translucent_rect(canvas, (ix1 - 6, iy1 - 24), (ix2 + 6, iy2 + 6), (20, 20, 20), 0.78)
            cv2.putText(
                canvas,
                "CNN input 48x48",
                (ix1 + 2, iy1 - 8),
                font,
                0.38,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            canvas[iy1:iy2, ix1:ix2] = preview_bgr

    # 5. Bottom footer: controls + ethical interpretation note.
    footer_y1 = frame_h - 30
    _draw_translucent_rect(canvas, (0, footer_y1), (frame_w, frame_h), (20, 20, 20), 0.72)
    footer_text = (
        status_flash
        if status_flash
        else "Q/Esc: Quit | S: Smooth | P: Panel | I: 48x48 | M: Mirror | Space: Snap | R: Rec"
    )
    footer_scale = 0.42 if frame_w >= 720 else 0.39
    cv2.putText(canvas, footer_text, (10, frame_h - 10), font, footer_scale, (215, 215, 215), 1, cv2.LINE_AA)
    return canvas


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a webcam device with a Windows DirectShow fallback for reliable startup."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if platform.system() == "Windows" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            if width > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height > 0:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap
        cap.release()

    raise RuntimeError(
        f"Could not open webcam index {camera_index}. "
        "Check that the camera is connected, not in use by another app, and permitted in OS privacy settings, "
        "or pass --camera 1 / --image / --video."
    )


def create_video_writer(path: Path, width: int, height: int, fps: float) -> cv2.VideoWriter:
    """Create an MP4 VideoWriter, creating parent folders automatically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if 5.0 <= fps <= 60.0 else 20.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, safe_fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open MP4 video writer at {path}")
    return writer


def run_image_mode(
    args: argparse.Namespace, loaded: LoadedModel, detector: FaceDetector
) -> None:
    """Run detection, preprocessing and expression classification on a single image."""
    image_path = args.image.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"OpenCV could not decode image: {image_path}")

    t0 = time.perf_counter()
    predictions = predict_frame(
        frame,
        loaded,
        detector,
        smoother=None,
        smooth_enabled=False,
        face_padding=args.face_padding,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fps = 1000.0 / max(elapsed_ms, 1e-3)

    print(f"\nImage: {image_path}")
    print(f"Detected faces: {len(predictions)}  (inference + detection: {elapsed_ms:.1f} ms)")
    for idx, pred in enumerate(predictions, start=1):
        probs_str = ", ".join(
            f"{cls}={p * 100:.1f}%" for cls, p in zip(loaded.classes, pred.probabilities)
        )
        print(
            f"  Face {idx} box={pred.box} -> {pred.label} ({pred.confidence * 100:.1f}%) "
            f"[{probs_str}]"
        )

    annotated = draw_overlay(
        frame,
        predictions,
        loaded.classes,
        model_name=loaded.checkpoint_path.name,
        fps=fps,
        smooth_enabled=False,
        smooth_alpha=1.0,
        show_prob_panel=not args.no_panel,
        show_input_preview=args.show_input,
    )

    if args.save_output is not None:
        args.save_output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save_output), annotated)
        print(f"Annotated image written to {args.save_output.resolve()}")

    if not args.no_display:
        cv2.imshow(WINDOW_TITLE, annotated)
        print("Press any key in the image window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream_mode(
    args: argparse.Namespace, loaded: LoadedModel, detector: FaceDetector
) -> None:
    """Run real-time facial expression recognition on a webcam or video stream."""
    is_video_file = args.video is not None
    if is_video_file:
        video_path = args.video.resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {video_path}")
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    else:
        cap = open_camera(args.camera, args.width, args.height)
        source_fps = 20.0

    smoother = ProbabilitySmoother(alpha=args.smooth_alpha)
    smooth_enabled = not args.no_smooth and args.smooth_alpha < 1.0
    show_prob_panel = not args.no_panel
    show_input_preview = args.show_input
    mirror = (not args.no_mirror) and (not is_video_file)

    writer: cv2.VideoWriter | None = None
    record_path: Path | None = args.record
    csv_file = None
    csv_writer = None

    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        csv_file = args.log_csv.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            ["frame", "elapsed_s", "face_idx", "x", "y", "w", "h", "prediction", "confidence"]
            + [f"prob_{cls}" for cls in loaded.classes]
        )

    print(
        "\nStarting real-time inference. Controls: "
        "[Q/Esc] Quit, [S] Toggle smoothing, [P] Probability panel, "
        "[I] 48x48 input inset, [M] Mirror, [Space] Snapshot, [R] Record MP4"
    )
    print(
        "Note: Predictions classify visible facial expressions rather than "
        "internal emotional states."
    )

    frame_count = 0
    fps = source_fps
    start_time = time.perf_counter()
    prev_time = start_time
    status_flash = ""
    flash_until = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_video_file:
                    print(f"Finished processing video ({frame_count} frames).")
                else:
                    print("Warning: failed to read frame from webcam; exiting.")
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            frame_count += 1
            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            prev_time = now
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if frame_count > 1 else (1.0 / dt)

            predictions = predict_frame(
                frame,
                loaded,
                detector,
                smoother=smoother,
                smooth_enabled=smooth_enabled,
                face_padding=args.face_padding,
            )

            if csv_writer is not None:
                elapsed_s = now - start_time
                for face_idx, pred in enumerate(predictions):
                    x, y, w, h = pred.box
                    csv_writer.writerow(
                        [
                            frame_count,
                            f"{elapsed_s:.3f}",
                            face_idx,
                            x,
                            y,
                            w,
                            h,
                            pred.label,
                            f"{pred.confidence:.4f}",
                        ]
                        + [f"{float(p):.4f}" for p in pred.probabilities]
                    )

            active_flash = status_flash if now < flash_until else ""
            annotated = draw_overlay(
                frame,
                predictions,
                loaded.classes,
                model_name=loaded.checkpoint_path.name,
                fps=fps,
                smooth_enabled=smooth_enabled,
                smooth_alpha=args.smooth_alpha,
                show_prob_panel=show_prob_panel,
                show_input_preview=show_input_preview,
                is_recording=writer is not None or record_path is not None,
                status_flash=active_flash,
            )

            # Lazily initialise MP4 writer once we know the true camera frame size.
            if record_path is not None and writer is None:
                h, w = annotated.shape[:2]
                writer = create_video_writer(record_path, w, h, source_fps)
                print(f"Recording annotated video to {record_path.resolve()}")

            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow(WINDOW_TITLE, annotated)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("s"), ord("S")):
                    smooth_enabled = not smooth_enabled
                    smoother.reset()
                    status_flash = f"Temporal smoothing: {'ON' if smooth_enabled else 'OFF'}"
                    flash_until = time.perf_counter() + 2.0
                elif key in (ord("p"), ord("P")):
                    show_prob_panel = not show_prob_panel
                elif key in (ord("i"), ord("I")):
                    show_input_preview = not show_input_preview
                elif key in (ord("m"), ord("M")):
                    mirror = not mirror
                    smoother.reset()
                elif key == ord(" "):
                    snap_dir = args.output_dir / "snapshots"
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap_path = snap_dir / f"snapshot_{stamp}.png"
                    cv2.imwrite(str(snap_path), annotated)
                    print(f"Saved snapshot: {snap_path}")
                    status_flash = f"Saved snapshot: {snap_path.name}"
                    flash_until = time.perf_counter() + 2.5
                elif key in (ord("r"), ord("R")):
                    if writer is not None:
                        writer.release()
                        writer = None
                        record_path = None
                        print("Stopped recording.")
                        status_flash = "Recording saved and stopped"
                        flash_until = time.perf_counter() + 2.5
                    else:
                        rec_dir = args.output_dir / "recordings"
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        record_path = rec_dir / f"demo_{stamp}.mp4"
                        h, w = annotated.shape[:2]
                        writer = create_video_writer(record_path, w, h, max(fps, 15.0))
                        print(f"Recording annotated video to {record_path.resolve()}")
                        status_flash = f"Recording: {record_path.name}"
                        flash_until = time.perf_counter() + 2.5

                # Exit cleanly if the user clicks the window's close [X] button.
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if args.max_frames is not None and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if not args.no_display:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task 3: Real-time facial expression recognition with OpenCV and PyTorch."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Path to a trained model checkpoint (.pt). Defaults to the final "
            "Task 2 model in outputs/final_model/."
        ),
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=960,
        help="Requested webcam capture width in pixels (default: 960).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=540,
        help="Requested webcam capture height in pixels (default: 540).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Run inference on a single static image instead of the webcam.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Run inference on a pre-recorded video file instead of the webcam.",
    )
    parser.add_argument(
        "--save-output",
        type=Path,
        default=None,
        help="Optional output path for the annotated image when using --image.",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        help="Optional MP4 path to record the annotated webcam/video stream.",
    )
    parser.add_argument(
        "--log-csv",
        type=Path,
        default=None,
        help="Optional CSV path to log per-frame face predictions and confidences.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for interactive snapshots and recordings.",
    )
    parser.add_argument(
        "--cascade",
        type=Path,
        default=None,
        help="Optional custom Haar cascade XML path (defaults to OpenCV frontal face).",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=1.15,
        help="Haar cascade scaleFactor (> 1.0; default: 1.15).",
    )
    parser.add_argument(
        "--min-neighbors",
        type=int,
        default=5,
        help="Haar cascade minNeighbors (higher reduces false positives; default: 5).",
    )
    parser.add_argument(
        "--min-face-size",
        type=int,
        default=48,
        help="Minimum detected face width/height in pixels (default: 48).",
    )
    parser.add_argument(
        "--face-padding",
        type=float,
        default=0.0,
        help="Optional fractional margin around detected face boxes (default: 0.0).",
    )
    parser.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.4,
        help="EMA temporal smoothing factor in (0, 1]; lower is smoother (default: 0.4).",
    )
    parser.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable EMA temporal smoothing and show raw frame-by-frame probabilities.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirror flip in webcam mode.",
    )
    parser.add_argument(
        "--no-panel",
        action="store_true",
        help="Hide the live class probability panel at startup.",
    )
    parser.add_argument(
        "--show-input",
        action="store_true",
        help="Show the 48x48 greyscale CNN input preview inset at startup.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening an OpenCV GUI window (useful with --image/--video).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame cap for automated testing.",
    )
    args = parser.parse_args()

    if args.image is not None and args.video is not None:
        parser.error("Specify at most one of --image or --video.")
    if args.scale_factor <= 1.0:
        parser.error("--scale-factor must be greater than 1.0.")
    if args.min_neighbors < 1 or args.min_face_size < 1:
        parser.error("--min-neighbors and --min-face-size must be at least 1.")
    if not 0.0 < args.smooth_alpha <= 1.0:
        parser.error("--smooth-alpha must be in (0, 1].")
    if args.face_padding < 0.0 or args.face_padding >= 0.5:
        parser.error("--face-padding must be in [0.0, 0.5).")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be at least 1.")
    return args


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = (
        args.checkpoint if args.checkpoint is not None else resolve_default_checkpoint()
    )

    loaded = load_model(checkpoint_path, device)
    detector = FaceDetector(
        cascade_path=args.cascade,
        scale_factor=args.scale_factor,
        min_neighbors=args.min_neighbors,
        min_face_size=args.min_face_size,
    )

    print(f"Device: {loaded.device}")
    print(f"Loaded checkpoint: {loaded.checkpoint_path}")
    print(f"Model kwargs: {loaded.model_kwargs}  ({loaded.num_parameters:,} trainable params)")
    print(f"Classes: {loaded.classes}")
    print(f"Normalisation stats: mean={loaded.mean:.4f}, std={loaded.std:.4f}")

    if args.image is not None:
        run_image_mode(args, loaded, detector)
    else:
        run_stream_mode(args, loaded, detector)


if __name__ == "__main__":
    main()
