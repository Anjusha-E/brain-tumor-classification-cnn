from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import requests

from src.config import MODEL_PATH


MODEL_URL = (
    "https://github.com/Anjusha-E/brain-tumor-classification-cnn/"
    "releases/download/v1.0.0/brain_tumor_cnn.keras"
)
MODEL_SHA256 = "1fd54c4caf4373ac8c6f873512850b73e3c193dcf85dd169f337d219f2d6f00e"
model_lock = Lock()


def download_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    digest = sha256()
    try:
        with requests.get(MODEL_URL, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".download", delete=False) as file:
                temp_path = Path(file.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    file.write(chunk)
                    digest.update(chunk)

        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("The downloaded model failed its SHA-256 check.")
        temp_path.replace(MODEL_PATH)
    except (requests.RequestException, OSError) as error:
        raise RuntimeError("Unable to download the CNN model from GitHub Releases.") from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _load_model():
    from tensorflow.keras.models import load_model

    if not MODEL_PATH.is_file():
        download_model()
    return load_model(MODEL_PATH)


def get_model():
    with model_lock:
        return _load_model()
