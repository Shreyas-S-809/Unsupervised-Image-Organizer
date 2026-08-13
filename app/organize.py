"""Isolated, temporary folder organization; never changes the source collection."""
import io
import json
import re
import secrets
import shutil
import tempfile
import threading
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import playground
import folder_embedding
from folder_grouping import group as group_features

MAX_IMAGES = 500
MAX_TOTAL = 200 * 1024 * 1024
TTL = 3600
_sessions = {}
_lock = threading.RLock()


class Session:
    def __init__(self):
        settings = folder_embedding.selected_settings()
        self.backend = settings['backend']
        self.grouping = settings['grouping']
        self.directory = tempfile.TemporaryDirectory(prefix='image-organizer-')
        self.items = []
        self.bytes = 0
        self.updated = time.monotonic()
        self.lock = threading.RLock()
        self.labels = None
        self.groups = 0


def create():
    with _lock:
        for key, session in list(_sessions.items()):
            if time.monotonic() - session.updated > TTL and session.lock.acquire(blocking=False):
                try:
                    session.directory.cleanup()
                    del _sessions[key]
                finally:
                    session.lock.release()
        if len(_sessions) >= 3:
            raise ValueError('Three collections are already open. Clear one before starting another.')
        key = secrets.token_urlsafe(24)
        _sessions[key] = Session()
        return {'session': key}


def get(key):
    with _lock:
        session = _sessions.get(key)
        if session is None:
            raise ValueError('This collection is no longer available. Select your folder again.')
        session.updated = time.monotonic()
        return session


def discard(key):
    with _lock:
        session = _sessions.get(key)
        if session:
            with session.lock:
                session.directory.cleanup()
                del _sessions[key]
    return {'cleared': True}


@lru_cache(maxsize=1)
def model_runtime():
    if not playground.WEIGHTS.exists():
        raise playground.PlaygroundUnavailable('Run python app/prepare_playground.py once to install the image model.')
    tf, model = playground.tensorflow_model(None)
    model.load_weights(playground.WEIGHTS)
    return tf, model


def extract(image, backend=None):
    backend = backend or folder_embedding.selected_backend()
    if backend == 'clip':
        return folder_embedding.extract(image)
    if backend != 'mobilenet':
        raise ValueError('Unknown folder image encoder.')
    # This collection has its own feature space: no CIFAR resize or saved PCA.
    with playground.INFERENCE_LOCK:
        tf, model = model_runtime()
        pixels = tf.image.resize_with_pad(np.asarray(image, dtype=np.float32), 224, 224)
        pixels = tf.keras.applications.mobilenet_v2.preprocess_input(pixels)
        vector = model(pixels[None, ...], training=False).numpy()[0]
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm <= 0:
        raise ValueError('No usable visual features found in this image.')
    return vector / norm


def add(key, name, body):
    session = get(key)
    with session.lock:
        if len(session.items) >= MAX_IMAGES or session.bytes + len(body) > MAX_TOTAL:
            raise ValueError('Collection limit reached: 500 images or 200 MB.')
        image = playground.decode_image(body)
        vector = extract(image, session.backend)
        index = len(session.items)
        root = Path(session.directory.name)
        (root / f'{index}.original').write_bytes(body)
        image.thumbnail((160, 160))
        image.save(root / f'{index}.jpg', 'JPEG')
        session.items.append({'id': index, 'name': name[:1024], 'feature': vector})
        session.bytes += len(body)
        session.labels = None
        session.updated = time.monotonic()
        return {'id': index, 'name': name[:1024]}


def cluster(key):
    session = get(key)
    with session.lock:
        if not session.items:
            raise ValueError('No readable images were added to this collection.')
        labels, note = group_features(np.stack([item['feature'] for item in session.items]), session.grouping)
        session.labels = labels
        session.groups = len(set(labels) - {-1})
        return {'groups': session.groups, 'reviewCount': int(np.count_nonzero(labels == -1)), 'note': note,
                'items': [{'id': item['id'], 'name': item['name'], 'cluster': int(label) + 1}
                          for item, label in zip(session.items, labels)]}


def thumbnail(key, index):
    session = get(key)
    with session.lock:
        if not 0 <= index < len(session.items):
            raise ValueError('Image not found.')
        return (Path(session.directory.name) / f'{index}.jpg').read_bytes()


def export(key, assignments):
    session = get(key)
    with session.lock:
        if session.labels is None:
            raise ValueError('Organize the collection before exporting.')
        if not isinstance(assignments, list) or len(assignments) != len(session.items):
            raise ValueError('Every image needs one group assignment.')
        if any(type(group) is not int or not 0 <= group <= session.groups for group in assignments):
            raise ValueError('Invalid group assignment.')
        output = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024)
        try:
            with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED) as archive:
                manifest = []
                for item, group in zip(session.items, assignments):
                    basename = item['name'].replace('\\', '/').rsplit('/', 1)[-1]
                    basename = re.sub(r'[^\w. -]', '_', basename).strip(' .')[:120] or 'image'
                    folder = f'Cluster_{group}' if group else 'Review'
                    destination = f'{folder}/{item["id"] + 1:04d}_{basename}'
                    archive.write(Path(session.directory.name) / f'{item["id"]}.original', destination)
                    manifest.append({'source': item['name'], 'exported': destination})
                archive.writestr('manifest.json', json.dumps(manifest, indent=2, ensure_ascii=False))
            output.seek(0)
            return output
        except Exception:
            output.close()
            raise


def handle(handler, method, path):
    """Small route adapter to keep the existing app endpoints unchanged."""
    from urllib.parse import unquote
    parts = path.strip('/').split('/')
    try:
        if method == 'GET' and len(parts) == 5 and parts[3] == 'thumbnail':
            handler.send_content(thumbnail(parts[2], int(parts[4])), 'image/jpeg')
            return
        if method != 'POST':
            handler.send_error(404)
            return
        length = int(handler.headers.get('Content-Length', '0'))
        limit = playground.MAX_BYTES if parts[-1] == 'images' else 32768
        if not 0 <= length <= limit:
            raise ValueError('The upload exceeds the size limit.')
        body = handler.rfile.read(length)
        if parts == ['api', 'organize', 'create']:
            result = create()
        elif len(parts) == 4:
            key, action = parts[2:]
            if action == 'images':
                result = add(key, unquote(handler.headers.get('X-Image-Name', 'image')), body)
            elif action == 'cluster':
                result = cluster(key)
            elif action == 'discard':
                result = discard(key)
            elif action == 'export':
                data = json.loads(body)
                with export(key, data.get('assignments')) as output:
                    output.seek(0, 2)
                    size = output.tell()
                    output.seek(0)
                    handler.send_response(200)
                    handler.send_header('Content-Type', 'application/zip')
                    handler.send_header('Content-Disposition', 'attachment; filename="organized-images.zip"')
                    handler.send_header('Content-Length', str(size))
                    handler.end_headers()
                    shutil.copyfileobj(output, handler.wfile)
                return
            else:
                handler.send_error(404)
                return
        else:
            handler.send_error(404)
            return
        handler.send_content(json.dumps(result).encode(), 'application/json')
    except (ValueError, TypeError, KeyError) as exc:
        handler.send_content(json.dumps({'error': str(exc)}).encode(), 'application/json', 400)
    except playground.PlaygroundUnavailable as exc:
        handler.send_content(json.dumps({'error': str(exc)}).encode(), 'application/json', 503)
    except (BrokenPipeError, ConnectionResetError):
        pass
    except Exception:
        import traceback
        handler.log_error(traceback.format_exc())
        handler.send_content(json.dumps({'error': 'Could not process this collection. Check model setup and try again.'}).encode(), 'application/json', 500)
