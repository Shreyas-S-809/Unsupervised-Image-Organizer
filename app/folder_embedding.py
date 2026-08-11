"""Optional, local CLIP encoder for folder collections only."""
import hashlib
import json
from functools import lru_cache

import numpy as np
from PIL import Image

import playground

MODEL = playground.MODELS / 'clip-vit-base-patch32-quantized.onnx'
SHA256 = '583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299'
URL = 'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx'
CONFIG = playground.MODELS / 'folder_backend.json'
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def selected_settings():
    from folder_grouping import validate
    if not CONFIG.exists():
        return {'backend': 'mobilenet', 'grouping': validate()}
    try:
        config = json.loads(CONFIG.read_text(encoding='utf-8'))
        backend = config['backend']
        if backend not in {'mobilenet', 'clip'}:
            raise ValueError('Unknown encoder')
        return {'backend': backend, 'grouping': validate(config.get('grouping'))}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise playground.PlaygroundUnavailable('Invalid folder model configuration. Run the folder benchmark again.') from exc


def selected_backend():
    return selected_settings()['backend']


def preprocess(image):
    # Match the published CLIP processor: bicubic shortest-edge resize,
    # center crop, RGB / 255, then channel normalization (NCHW).
    image = image.convert('RGB')
    width, height = image.size
    if width <= height:
        size = (224, int(224 * height / width))
    else:
        size = (int(224 * width / height), 224)
    if size[0] * size[1] > playground.MAX_PIXELS:
        raise ValueError('This image is too narrow or tall for the folder model. Crop it first.')
    image = image.resize(size, Image.Resampling.BICUBIC)
    left, top = (size[0] - 224) // 2, (size[1] - 224) // 2
    image = image.crop((left, top, left + 224, top + 224))
    pixels = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


@lru_cache(maxsize=1)
def runtime():
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise playground.PlaygroundUnavailable('Install requirements-organize.txt and run python app/prepare_organizer.py.') from exc
    if not MODEL.exists():
        raise playground.PlaygroundUnavailable('Run python app/prepare_organizer.py to download the folder model.')
    with MODEL.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise playground.PlaygroundUnavailable('Folder model checksum failed. Run python app/prepare_organizer.py again.')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(MODEL), sess_options=options, providers=['CPUExecutionProvider'])
    if 'image_embeds' not in {output.name for output in session.get_outputs()}:
        raise playground.PlaygroundUnavailable('The folder model does not expose CLIP image embeddings.')
    return session


def extract(image):
    with playground.INFERENCE_LOCK:
        session = runtime()
        vector = session.run(['image_embeds'], {'pixel_values': preprocess(image)})[0][0]
    norm = np.linalg.norm(vector)
    if vector.shape != (512,) or not np.isfinite(vector).all() or norm <= 0:
        raise ValueError('No usable CLIP features found in this image.')
    return vector / norm
