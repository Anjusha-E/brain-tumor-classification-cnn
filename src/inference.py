import cv2
import numpy as np

from src.config import CLASS_TO_LABEL
from src.image_preprocessor import preprocess_image_array
from src.model_loader import get_model


LABEL_TO_CLASS = {label: name for name, label in CLASS_TO_LABEL.items()}


class InvalidImageError(ValueError):
    pass


def predict_mri_image(image_bytes):
    if not image_bytes:
        raise InvalidImageError("Invalid image file")
    try:
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise InvalidImageError("Invalid image file") from error
    if image is None:
        raise InvalidImageError("Invalid image file")

    image = preprocess_image_array(image)
    probabilities = get_model().predict(image[np.newaxis, ...], verbose=0)[0]
    label = int(np.argmax(probabilities))
    return {
        "predicted_class": LABEL_TO_CLASS[label],
        "confidence": round(float(probabilities[label]) * 100, 2),
    }
