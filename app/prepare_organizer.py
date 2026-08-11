"""Download and verify CLIP; activation requires a successful benchmark."""
import hashlib
import os
import tempfile
import urllib.request

import folder_embedding as clip


def main():
    import onnxruntime  # Fail before downloading if the runtime is missing.
    clip.MODEL.parent.mkdir(parents=True, exist_ok=True)
    if clip.MODEL.exists():
        with clip.MODEL.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() == clip.SHA256:
                clip.runtime()
                print('CLIP is ready. Run benchmark_organizer.py to compare and activate it.')
                return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=clip.MODEL.parent, suffix='.download', delete=False) as output:
            temporary = output.name
            digest = hashlib.sha256()
            print('Downloading the 89 MB CLIP image encoder...', flush=True)
            with urllib.request.urlopen(clip.URL, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != clip.SHA256:
                raise ValueError('Downloaded model checksum mismatch; model was not installed.')
        os.replace(temporary, clip.MODEL)
        temporary = None
        clip.runtime()
        print('CLIP is ready. The active folder model has not changed; benchmark it first.')
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        raise SystemExit(f'Folder model setup failed: {exc}')
