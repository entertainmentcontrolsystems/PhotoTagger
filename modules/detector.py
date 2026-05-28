"""
modules/detector.py
───────────────────
YOLOv8 detection. Now also returns raw bounding boxes so the focus
detector can measure sharpness on the actual subject region.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

ANIMAL_CLASSES = {
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe'
}
VEHICLE_CLASSES = {
    'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat'
}
NOTABLE_OBJECT_CLASSES = {
    'backpack', 'umbrella', 'handbag', 'suitcase',
    'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'bowl',
    'banana', 'apple', 'orange', 'pizza', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table',
    'tv', 'laptop', 'cell phone', 'keyboard',
    'microwave', 'oven', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'fire hydrant', 'stop sign', 'bench', 'traffic light'
}
PERSON_CLASS = 'person'

RAW_EXTENSIONS = {
    '.arw', '.cr2', '.cr3', '.nef', '.nrw', '.orf',
    '.rw2', '.dng', '.raf', '.pef', '.srw', '.x3f', '.mrw'
}


def _human_count_label(count: int) -> str:
    if count == 0:  return "No People"
    if count == 1:  return "1 Person"
    if count <= 4:  return f"{count} People"
    return "Group"


def _prepare_source(path: str):
    """
    Return the appropriate source for YOLO.
    RAW files → decoded numpy array (YOLO uses PIL internally, can't open ARW).
    Standard images → normalized path string.
    """
    if Path(path).suffix.lower() in RAW_EXTENSIONS:
        from modules.raw_loader import load_as_rgb_numpy
        rgb = load_as_rgb_numpy(path, half_size=True)
        if rgb is None:
            logger.warning(f"Could not decode RAW for YOLO: {Path(path).name}")
            return None
        return rgb
    else:
        return Path(path).as_posix()


class ObjectDetector:

    def __init__(self, model_name: str = "yolov8x.pt",
                 device: str = "cuda:0",
                 confidence: float = 0.35):
        from ultralytics import YOLO
        logger.info(f"Loading YOLO model '{model_name}' on {device} …")
        self.model      = YOLO(model_name)
        self.device     = device
        self.confidence = confidence
        logger.info("YOLO model ready.")

    def analyse_batch(self, image_paths: List[str]) -> List[dict | None]:
        """
        Run detection on a batch of images.

        Result dict now includes bounding boxes for use by focus detector:
            person_boxes: list of [x, y, w, h] for each detected person
            animal_boxes: list of [x, y, w, h] for each detected animal
        """
        if not image_paths:
            return []

        sources      = []
        source_index = []

        for i, path in enumerate(image_paths):
            src = _prepare_source(path)
            if src is not None:
                sources.append(src)
                source_index.append(i)
            else:
                logger.error(f"Skipping {Path(path).name} — could not prepare for YOLO")

        if not sources:
            return [None] * len(image_paths)

        try:
            results = self.model.predict(
                source  = sources,
                conf    = self.confidence,
                device  = self.device,
                verbose = False,
                stream  = False,
            )
        except Exception as e:
            logger.error(f"YOLO batch failed: {e}")
            return [None] * len(image_paths)

        output = [None] * len(image_paths)

        for result_idx, original_idx in enumerate(source_index):
            try:
                res          = results[result_idx]
                names        = res.names
                boxes        = res.boxes
                people_count = 0
                animals      = set()
                vehicles     = set()
                objects      = set()
                all_labels   = set()
                person_boxes = []
                animal_boxes = []

                for box in boxes:
                    cls_id     = int(box.cls[0])
                    class_name = names[cls_id].lower()
                    all_labels.add(class_name)

                    # xywh format: [x_centre, y_centre, width, height]
                    # Convert to [x_topleft, y_topleft, w, h] for crop operations
                    xc, yc, bw, bh = box.xywh[0].tolist()
                    x = xc - bw / 2
                    y = yc - bh / 2
                    bbox = [x, y, bw, bh]

                    if class_name == PERSON_CLASS:
                        people_count += 1
                        person_boxes.append(bbox)
                    elif class_name in ANIMAL_CLASSES:
                        animals.add(class_name.title())
                        animal_boxes.append(bbox)
                    elif class_name in VEHICLE_CLASSES:
                        vehicles.add(class_name.title())
                    elif class_name in NOTABLE_OBJECT_CLASSES:
                        objects.add(class_name.title())

                output[original_idx] = {
                    "people_count": people_count,
                    "people_label": _human_count_label(people_count),
                    "animals":      sorted(animals),
                    "vehicles":     sorted(vehicles),
                    "objects":      sorted(objects),
                    "all_labels":   sorted(all_labels),
                    # Bounding boxes for subject-aware focus detection
                    "person_boxes": person_boxes,
                    "animal_boxes": animal_boxes,
                }

            except Exception as e:
                logger.error(f"YOLO result parse error for index {original_idx}: {e}")

        return output
