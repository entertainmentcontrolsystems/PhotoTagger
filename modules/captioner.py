"""
modules/captioner.py
────────────────────
BLIP image captioner with conditional text prompt for more verbose output.
"""

from __future__ import annotations
import logging
from typing import List

import torch
from modules.raw_loader import load_any_as_pil

logger = logging.getLogger(__name__)

# Conditional text prefix — BLIP continues from this, producing richer detail
CAPTION_PREFIX = "A detailed photograph showing"


class ImageCaptioner:

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-large",
                 device: str = "cuda:0"):
        from transformers import BlipProcessor, BlipForConditionalGeneration

        logger.info(f"Loading BLIP captioner '{model_name}' on {device} …")
        self.device    = device
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model     = BlipForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype    = torch.float16 if "cuda" in device else torch.float32,
            low_cpu_mem_usage = True,   # load directly into half-precision — halves peak RAM
        ).to(device)
        self.model.eval()
        logger.info("BLIP captioner ready.")

    @torch.inference_mode()
    def caption_batch(self, image_paths: List[str],
                      max_new_tokens: int = 120) -> List[str | None]:
        """
        Generate detailed captions for a batch of images.
        Uses a conditional text prompt to steer BLIP toward richer descriptions.
        """
        captions = []

        for path in image_paths:
            try:
                pil_img = load_any_as_pil(path)
                if pil_img is None:
                    logger.warning(f"Caption skipped — could not read: {path}")
                    captions.append(None)
                    continue

                pil_img.thumbnail((512, 512))

                inputs = self.processor(
                    images = pil_img,
                    text   = CAPTION_PREFIX,   # conditional prompt for richer output
                    return_tensors = "pt",
                ).to(self.device,
                     torch.float16 if "cuda" in self.device else torch.float32)

                out = self.model.generate(
                    **inputs,
                    max_new_tokens = max_new_tokens,   # was 60, now 120
                    num_beams      = 5,                # was 3
                    repetition_penalty = 1.3,          # avoid repeating phrases
                    length_penalty     = 1.2,          # encourage longer output
                )

                # Decode and strip the prefix we injected so the stored
                # caption reads naturally
                full    = self.processor.decode(out[0], skip_special_tokens=True).strip()
                caption = full
                if full.lower().startswith(CAPTION_PREFIX.lower()):
                    caption = full[len(CAPTION_PREFIX):].strip().lstrip(",").strip()

                if caption:
                    caption = caption[0].upper() + caption[1:]

                captions.append(caption)

            except Exception as e:
                logger.error(f"Caption failed for {path}: {e}")
                captions.append(None)

        return captions
