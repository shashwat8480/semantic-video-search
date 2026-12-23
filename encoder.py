"""Turn images and text into vectors that can be compared with each other."""
import re
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

DEFAULT_MODEL = "google/siglip2-base-patch16-384"
CHECKPOINT_1_MODEL = "google/siglip2-base-patch16-256"
BASELINE_MODEL = "openai/clip-vit-base-patch16"

# "Find the bus" -> "the bus". The command word describes the user, not the picture.
COMMAND = re.compile(r"^\s*(please\s+)?(find|show|locate|search for|look for|give)(\s+me)?\s+",
                     re.IGNORECASE)


def clean_query(text):
    return COMMAND.sub("", text).strip().rstrip(".?!").lower()


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"


def weights_version(model_id, revision=None):
    """Commit ID of the downloaded weights, read from the local Hugging Face cache.

    Cached files live in .../snapshots/<commit id>/config.json.
    """
    if Path(model_id).is_dir():  # a local folder has no Hugging Face version
        return None
    cached = try_to_load_from_cache(model_id, "config.json", revision=revision)
    return Path(cached).parent.name if isinstance(cached, str) else revision


def _to_unit_vectors(output):
    # Newer transformers versions return an object, older ones a plain tensor.
    vectors = output if torch.is_tensor(output) else output.pooler_output
    vectors = vectors.float()
    vectors = vectors / vectors.norm(dim=-1, keepdim=True)
    return vectors.cpu().numpy().astype(np.float32)


class Encoder:
    def __init__(self, model_id=DEFAULT_MODEL, device="auto", revision=None):
        self.model_id = model_id
        self.device = pick_device(device)
        self.model = AutoModel.from_pretrained(model_id, revision=revision).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.image_processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
        # Exact version of the downloaded weights, saved for reproducibility.
        self.revision = weights_version(model_id, revision)
        self.is_siglip = "siglip" in self.model.config.model_type
        side = self.model.config.vision_config.image_size
        self.size = {"height": side, "width": side}
        self.max_text = self.model.config.text_config.max_position_embeddings

    @torch.inference_mode()
    def encode_images(self, images):
        # Resize the WHOLE frame to a square. CLIP's default centre crop would
        # throw away the left and right 22% of a 16:9 video.
        batch = self.image_processor(images=images, size=self.size, do_center_crop=False,
                                     return_tensors="pt").to(self.device)
        return _to_unit_vectors(self.model.get_image_features(pixel_values=batch["pixel_values"]))

    @torch.inference_mode()
    def encode_texts(self, texts):
        texts = [clean_query(t) for t in texts]
        # SigLIP was trained with every text padded to full length; CLIP was not.
        batch = self.tokenizer(texts, padding="max_length" if self.is_siglip else True,
                               truncation=True, max_length=self.max_text, return_tensors="pt")
        inputs = {"input_ids": batch["input_ids"].to(self.device)}
        if not self.is_siglip:
            inputs["attention_mask"] = batch["attention_mask"].to(self.device)
        return _to_unit_vectors(self.model.get_text_features(**inputs))
