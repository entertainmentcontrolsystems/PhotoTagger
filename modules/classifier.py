"""
modules/classifier.py
─────────────────────
Two-part image classification:

Part A — CLIP zero-shot (GPU):
  Identifies specific animal types when YOLO detects animals.
  Cat:  Tabby, Tuxedo, Calico, Black, White, Orange/Ginger, Grey, Tortoiseshell,
        Siamese, Persian, Bengal, Maine Coon, Ragdoll, British Shorthair…
  Dog:  Golden Retriever, German Shepherd, Husky, Labrador, Border Collie, Corgi…
  Bird: Eagle, Owl, Parrot, Flamingo, Peacock, Hummingbird, Robin…
  Horse: Black, White, Brown/Chestnut, Grey, Palomino, Pinto…

Part B — Numpy/HSV analysis (CPU, no model):
  Dominant colors  — top 3 chromatic colors + black/white if dominant
  Color mood       — Warm Tones / Cool Tones / Neutral Tones
  Saturation       — Vibrant Colors / Moderate Saturation / Muted Tones / Monochrome
  Exposure         — High Key / Bright / Normal / Dark / Low Key
"""

from __future__ import annotations
import logging
from typing import List

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ── CLIP label sets ───────────────────────────────────────────────────────────
# Phrased as "a photo of X" — CLIP performs best with this prefix.

CAT_LABELS = {
    "Tabby Cat":            "a photo of a tabby cat with striped markings",
    "Tuxedo Cat":           "a photo of a tuxedo cat with black and white fur",
    "Calico Cat":           "a photo of a calico cat with orange black and white patches",
    "Tortoiseshell Cat":    "a photo of a tortoiseshell cat with mottled brown and black fur",
    "Black Cat":            "a photo of a solid black cat",
    "White Cat":            "a photo of a solid white cat",
    "Grey Cat":             "a photo of a grey or silver cat",
    "Orange Cat":           "a photo of an orange or ginger cat",
    "Siamese Cat":          "a photo of a Siamese cat with light body and dark face and paws",
    "Persian Cat":          "a photo of a Persian cat with long fluffy fur and flat face",
    "Bengal Cat":           "a photo of a Bengal cat with spotted or marbled pattern",
    "Maine Coon Cat":       "a photo of a Maine Coon cat with large size and tufted ears",
    "Ragdoll Cat":          "a photo of a Ragdoll cat with blue eyes and colorpoint markings",
    "British Shorthair Cat":"a photo of a British Shorthair cat with round face",
    "Scottish Fold Cat":    "a photo of a Scottish Fold cat with folded ears",
    "Spotted Cat":          "a photo of a spotted cat",
    "Striped Cat":          "a photo of a striped or banded cat",
}

DOG_LABELS = {
    "Golden Retriever":     "a photo of a Golden Retriever dog with golden fur",
    "Labrador Retriever":   "a photo of a Labrador Retriever dog",
    "German Shepherd":      "a photo of a German Shepherd dog",
    "Siberian Husky":       "a photo of a Siberian Husky dog with blue eyes",
    "Bulldog":              "a photo of a Bulldog with wrinkled face",
    "Poodle":               "a photo of a Poodle dog with curly fur",
    "Beagle":               "a photo of a Beagle dog",
    "Yorkshire Terrier":    "a photo of a Yorkshire Terrier small dog",
    "Chihuahua":            "a photo of a Chihuahua small dog",
    "Border Collie":        "a photo of a Border Collie dog",
    "Dachshund":            "a photo of a Dachshund sausage dog",
    "Dalmatian":            "a photo of a Dalmatian dog with black spots",
    "Rottweiler":           "a photo of a Rottweiler dog",
    "Boxer":                "a photo of a Boxer dog",
    "Corgi":                "a photo of a Corgi dog with short legs",
    "Doberman":             "a photo of a Doberman dog",
    "Great Dane":           "a photo of a Great Dane large dog",
    "Cocker Spaniel":       "a photo of a Cocker Spaniel dog",
    "Shih Tzu":             "a photo of a Shih Tzu dog",
    "Australian Shepherd":  "a photo of an Australian Shepherd dog",
    "Black Dog":            "a photo of a solid black dog",
    "White Dog":            "a photo of a solid white dog",
    "Brown Dog":            "a photo of a brown dog",
    "Spotted Dog":          "a photo of a spotted or patched dog",
}

BIRD_LABELS = {
    "Eagle":                "a photo of an eagle bird of prey",
    "Owl":                  "a photo of an owl bird",
    "Parrot":               "a photo of a colorful parrot",
    "Flamingo":             "a photo of a pink flamingo",
    "Peacock":              "a photo of a peacock with tail feathers",
    "Hummingbird":          "a photo of a tiny hummingbird",
    "Hawk":                 "a photo of a hawk bird of prey",
    "Robin":                "a photo of a robin with red breast",
    "Bluebird":             "a photo of a bluebird",
    "Cardinal":             "a photo of a red cardinal bird",
    "Pelican":              "a photo of a pelican",
    "Penguin":              "a photo of a penguin",
    "Swan":                 "a photo of a white swan",
    "Duck":                 "a photo of a duck",
    "Seagull":              "a photo of a seagull",
    "Crow":                 "a photo of a black crow or raven",
}

HORSE_LABELS = {
    "Black Horse":          "a photo of a solid black horse",
    "White Horse":          "a photo of a white or grey horse",
    "Chestnut Horse":       "a photo of a chestnut or bay brown horse",
    "Palomino Horse":       "a photo of a palomino horse with golden coat",
    "Pinto Horse":          "a photo of a pinto or paint horse with patches",
    "Appaloosa Horse":      "a photo of an Appaloosa horse with spotted coat",
    "Grey Horse":           "a photo of a dapple grey horse",
}

ANIMAL_LABEL_MAP = {
    "cat":   CAT_LABELS,
    "dog":   DOG_LABELS,
    "bird":  BIRD_LABELS,
    "horse": HORSE_LABELS,
}

# Confidence threshold for CLIP — below this we won't add the keyword
CLIP_THRESHOLD = 0.18


# ── Color / exposure analysis constants ──────────────────────────────────────

# Hue bins in OpenCV HSV space (hue 0-179, i.e. degrees/2)
HUE_RANGES = [
    ("Red",    [(0, 10), (170, 180)]),
    ("Orange", [(10, 20)]),
    ("Yellow", [(20, 35)]),
    ("Green",  [(35, 75)]),
    ("Teal",   [(75, 95)]),
    ("Blue",   [(95, 130)]),
    ("Purple", [(130, 155)]),
    ("Pink",   [(155, 170)]),
]

EXPOSURE_LABELS = [
    (215, "High Key"),
    (175, "Bright"),
    (120, "Normal Exposure"),
    (75,  "Dark"),
    (0,   "Low Key"),
]

SATURATION_LABELS = [
    (160, "Vibrant Colors"),
    (80,  "Moderate Saturation"),
    (30,  "Muted Tones"),
    (0,   "Monochrome"),
]


# ─────────────────────────────────────────────────────────────────────────────
#  Part A — CLIP animal type classifier
# ─────────────────────────────────────────────────────────────────────────────

class ImageClassifier:

    def __init__(self, model_name: str = "openai/clip-vit-large-patch14",
                 device: str = "cuda:0"):
        from transformers import CLIPProcessor, CLIPModel
        import torch

        logger.info(f"Loading CLIP model '{model_name}' on {device} …")
        self.device    = device
        self.torch     = torch
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model     = CLIPModel.from_pretrained(
            model_name,
            torch_dtype       = torch.float16 if "cuda" in device else torch.float32,
            low_cpu_mem_usage = True,
        ).to(device)
        self.model.eval()
        logger.info("CLIP classifier ready.")

    @property
    def _th(self):
        return self.torch.float16 if "cuda" in self.device else self.torch.float32

    def _classify(self, pil_image: Image.Image,
                  label_dict: dict,
                  top_n: int = 2,
                  threshold: float = CLIP_THRESHOLD) -> List[str]:
        """
        Run zero-shot CLIP classification against a label dict.
        Returns list of matched keyword names (not the full CLIP prompts).
        """
        names   = list(label_dict.keys())
        prompts = list(label_dict.values())

        try:
            inputs = self.processor(
                text   = prompts,
                images = pil_image,
                return_tensors = "pt",
                padding        = True,
            ).to(self.device)

            with self.torch.inference_mode():
                outputs = self.model(**inputs)
                probs   = outputs.logits_per_image.softmax(dim=-1)[0].cpu().float()

            scored = sorted(zip(names, probs.tolist()), key=lambda x: -x[1])

            results = []
            for name, prob in scored[:top_n]:
                if prob >= threshold:
                    results.append(name)

            return results

        except Exception as e:
            logger.error(f"CLIP classification failed: {e}")
            return []

    def classify_animals(self, pil_image: Image.Image,
                         detected_animals: List[str]) -> dict[str, List[str]]:
        """
        For each detected animal type, run CLIP to identify specific type/breed.
        Returns dict: { "Cat": ["Tabby Cat", ...], "Dog": ["Golden Retriever"], ... }
        """
        results = {}
        for animal in detected_animals:
            key = animal.lower()
            if key in ANIMAL_LABEL_MAP:
                matches = self._classify(pil_image, ANIMAL_LABEL_MAP[key],
                                         top_n=2, threshold=CLIP_THRESHOLD)
                if matches:
                    results[animal] = matches

        return results


# ─────────────────────────────────────────────────────────────────────────────
#  Part B — Numpy/HSV color and exposure analysis (no model, very fast)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_colors_and_exposure(pil_image: Image.Image) -> dict:
    """
    Fast numpy analysis of:
      - Dominant chromatic colors (top 3)
      - Achromatic content (Black, White, Grey)
      - Color mood (Warm Tones / Cool Tones / Neutral Tones)
      - Saturation character
      - Exposure / brightness

    Returns a dict ready for keyword writing.
    """
    # Work on a small version for speed
    img  = pil_image.resize((200, 200)).convert("RGB")
    arr  = np.array(img)

    # ── Exposure ─────────────────────────────────────────────────────────────
    gray     = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    mean_lum = float(np.mean(gray))
    exposure = "Normal Exposure"
    for threshold, label in EXPOSURE_LABELS:
        if mean_lum >= threshold:
            exposure = label
            break

    # ── HSV colour analysis ───────────────────────────────────────────────────
    hsv    = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    h      = hsv[:, :, 0].flatten()   # 0-179
    s      = hsv[:, :, 1].flatten()   # 0-255
    v      = hsv[:, :, 2].flatten()   # 0-255
    n_px   = len(h)

    mean_s = float(np.mean(s))
    saturation = "Monochrome"
    for threshold, label in SATURATION_LABELS:
        if mean_s >= threshold:
            saturation = label
            break

    # Separate chromatic (s>50) and achromatic pixels
    chromatic_mask = s > 50
    h_chrom        = h[chromatic_mask]
    chrom_count    = len(h_chrom)

    dominant_colors = []

    if chrom_count > n_px * 0.08:   # at least 8% chromatic content
        # Count pixels per hue range
        hue_counts = {}
        for color_name, ranges in HUE_RANGES:
            count = sum(
                int(np.sum((h_chrom >= lo) & (h_chrom < hi)))
                for lo, hi in ranges
            )
            hue_counts[color_name] = count

        # Top chromatic colors (≥15% of chromatic pixels)
        for color_name, count in sorted(hue_counts.items(), key=lambda x: -x[1]):
            if count / chrom_count >= 0.15 and len(dominant_colors) < 3:
                dominant_colors.append(color_name)

        # Color mood: compare warm vs cool pixel counts
        warm_count = sum(hue_counts.get(c, 0) for c in ("Red", "Orange", "Yellow", "Pink"))
        cool_count = sum(hue_counts.get(c, 0) for c in ("Green", "Teal", "Blue", "Purple"))

        if warm_count > cool_count * 1.6:
            color_mood = "Warm Tones"
        elif cool_count > warm_count * 1.6:
            color_mood = "Cool Tones"
        else:
            color_mood = "Neutral Tones"
    else:
        color_mood = "Neutral Tones"

    # Achromatic: black and white based on value channel
    black_ratio = float(np.sum(v < 55) / n_px)
    white_ratio = float(np.sum(v > 210) / n_px)
    grey_ratio  = float(np.sum((v >= 55) & (v <= 210) & ~chromatic_mask) / n_px)

    if black_ratio > 0.25:
        dominant_colors.append("Black")
    if white_ratio > 0.25:
        dominant_colors.append("White")
    if grey_ratio > 0.35 and "Grey" not in dominant_colors:
        dominant_colors.append("Grey")

    if not dominant_colors:
        dominant_colors.append("Neutral")

    # Deduplicate, keep max 4
    seen = set()
    dominant_colors = [c for c in dominant_colors if not (c in seen or seen.add(c))][:4]

    return {
        "exposure":        exposure,
        "saturation":      saturation,
        "color_mood":      color_mood,
        "dominant_colors": dominant_colors,
    }
