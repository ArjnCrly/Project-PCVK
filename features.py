"""Modul deteksi wajah (Haar Cascade), preprocessing citra, dan ekstraksi fitur HOG."""

import threading
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np
from skimage.feature import hog

from config import (
    FACE_DETECTION_PARAMS,
    HAAR_CROP_TRIM,
    HOG_REGION_WEIGHTS,
    HOG_SCALES,
    HOG_VIS_PARAMS,
    IMAGE_SIZE,
)

_thread_local = threading.local()


def _get_hog_descriptors() -> Dict[str, object]:
    """Mengembalikan descriptor HOG full-face dan regional (mulut & alis/mata) per thread."""
    if not hasattr(_thread_local, "hog_bundle"):
        full_descriptors = [
            cv2.HOGDescriptor(
                _winSize=IMAGE_SIZE,
                _blockSize=scale["block_size"],
                _blockStride=scale["block_stride"],
                _cellSize=scale["cell_size"],
                _nbins=9,
            )
            for scale in HOG_SCALES
        ]
        mouth_desc = cv2.HOGDescriptor(
            _winSize=(32, 24),
            _blockSize=(16, 12),
            _blockStride=(8, 6),
            _cellSize=(8, 6),
            _nbins=9,
        )
        brow_desc = cv2.HOGDescriptor(
            _winSize=(36, 18),
            _blockSize=(12, 12),
            _blockStride=(6, 6),
            _cellSize=(6, 6),
            _nbins=9,
        )
        _thread_local.hog_bundle = {
            "full": full_descriptors,
            "mouth": mouth_desc,
            "brow": brow_desc,
        }
    return _thread_local.hog_bundle


def get_hog_feature_breakdown() -> Dict[str, int]:
    """Mengembalikan rincian jumlah fitur tiap komponen HOG."""
    bundle = _get_hog_descriptors()
    full_8x8 = int(bundle["full"][0].getDescriptorSize())
    full_6x6 = int(bundle["full"][1].getDescriptorSize())
    mouth = int(bundle["mouth"].getDescriptorSize())
    brow = int(bundle["brow"].getDescriptorSize())
    return {
        "image_pixels": int(IMAGE_SIZE[0] * IMAGE_SIZE[1]),
        "full_8x8": full_8x8,
        "full_6x6": full_6x6,
        "mouth": mouth,
        "brow": brow,
        "total": full_8x8 + full_6x6 + mouth + brow,
    }


def load_face_detector() -> cv2.CascadeClassifier:
    """Memuat model detektor wajah Haar Cascade bawaan OpenCV."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Gagal memuat Haar Cascade dari: {cascade_path}")
    return detector


def get_thread_face_detector() -> cv2.CascadeClassifier:
    """Mengembalikan Haar Cascade per thread agar aman untuk server web."""
    if not hasattr(_thread_local, "face_detector"):
        _thread_local.face_detector = load_face_detector()
    return _thread_local.face_detector


def resize_for_inference(frame: np.ndarray, max_side: int = 960) -> np.ndarray:
    """Mengecilkan citra beresolusi terlalu besar agar deteksi wajah cepat dan proporsional."""
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def detect_faces(
    frame: np.ndarray, detector: cv2.CascadeClassifier | None = None
) -> List[Tuple[int, int, int, int]]:
    """Mendeteksi wajah pada frame BGR/grayscale dan menyelaraskan crop ROI ke standar FER-2013."""
    if detector is None:
        detector = get_thread_face_detector()

    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=FACE_DETECTION_PARAMS["scaleFactor"],
        minNeighbors=FACE_DETECTION_PARAMS["minNeighbors"],
        minSize=FACE_DETECTION_PARAMS["minSize"],
    )
    if len(faces) == 0:
        return []

    h_img, w_img = gray.shape[:2]
    trim_top = HAAR_CROP_TRIM["top"]
    trim_bot = HAAR_CROP_TRIM["bottom"]
    trim_side = HAAR_CROP_TRIM["side"]

    boxes = []
    for x, y, w, h in faces:
        # Pangkas sedikit area rambut/dahi atas & tepi samping agar sejajar dengan crop FER-2013
        x1 = max(0, int(round(x + w * trim_side)))
        y1 = max(0, int(round(y + h * trim_top)))
        x2 = min(w_img, int(round(x + w * (1.0 - trim_side))))
        y2 = min(h_img, int(round(y + h * (1.0 - trim_bot))))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))

    # Urutkan dari wajah terbesar agar konsisten
    return sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)


def preprocess_face(face_img: np.ndarray) -> np.ndarray:
    """Mengubah ROI wajah menjadi grayscale dan resize ke 48x48 tanpa distorsi kontras lokal."""
    if face_img.ndim == 3:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_img

    return cv2.resize(gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def _compute_hog_vector(processed: np.ndarray) -> np.ndarray:
    """Menghitung vektor gabungan HOG full-face + regional (mulut dan alis/mata)."""
    bundle = _get_hog_descriptors()
    vectors = [desc.compute(processed).ravel() for desc in bundle["full"]]

    mouth_roi = cv2.resize(processed[24:46, 8:40], (32, 24), interpolation=cv2.INTER_AREA)
    brow_roi = cv2.resize(processed[8:26, 6:42], (36, 18), interpolation=cv2.INTER_AREA)

    vectors.append(bundle["mouth"].compute(mouth_roi).ravel() * HOG_REGION_WEIGHTS["mouth"])
    vectors.append(bundle["brow"].compute(brow_roi).ravel() * HOG_REGION_WEIGHTS["brow"])
    return np.concatenate(vectors).astype(np.float32)


def _render_hog_visualization(processed: np.ndarray) -> np.ndarray:
    """Membuat citra visualisasi orientasi gradien HOG untuk tampilan UI."""
    _, hog_image = hog(
        processed,
        orientations=HOG_VIS_PARAMS["orientations"],
        pixels_per_cell=HOG_VIS_PARAMS["pixels_per_cell"],
        cells_per_block=HOG_VIS_PARAMS["cells_per_block"],
        block_norm=HOG_VIS_PARAMS["block_norm"],
        visualize=True,
        feature_vector=True,
    )
    return cv2.normalize(hog_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def extract_hog_features(
    face_img: np.ndarray, visualize: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Mengekstrak vektor fitur multi-scale + regional HOG dari citra wajah."""
    processed = preprocess_face(face_img)
    features = _compute_hog_vector(processed)

    if visualize:
        hog_vis = _render_hog_visualization(processed)
        return features, hog_vis
    return features


def extract_hog_with_preview(
    face_img: np.ndarray, include_hog_vis: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Mengembalikan (vektor_fitur, citra_preprocessed, visualisasi_hog)."""
    processed = preprocess_face(face_img)
    features = _compute_hog_vector(processed)
    hog_vis = _render_hog_visualization(processed) if include_hog_vis else None
    return features, processed, hog_vis
