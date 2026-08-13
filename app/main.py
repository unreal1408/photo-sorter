import sys
import sqlite3
import hashlib
import time
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

from insightface.app import FaceAnalysis

from PIL import Image

from transformers import (
    CLIPModel,
    CLIPProcessor,
)


# ============================================================
# PATHS
# ============================================================

PHOTOS_ROOT = Path("/photos")
UPLOAD_DIR = PHOTOS_ROOT / "upload1"
SORTED_DIR = PHOTOS_ROOT / "sorted"

DB_PATH = Path("/data/photos.db")
MODELS_ROOT = Path("/models")


# ============================================================
# SETTINGS
# ============================================================

FACE_THRESHOLD = 0.45

CLIP_THRESHOLD = 0.55

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Wait until uploaded files stop changing.
FILE_STABLE_CHECK_INTERVAL = 3
FILE_STABLE_CHECKS = 2


# ============================================================
# PERSONS
# ============================================================

PERSONS = {
    "я": "я",
    "жена": "жена",
}


# ============================================================
# DATABASE
# ============================================================

def db_connect():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db


# ============================================================
# FILE HASH
# ============================================================

def calculate_sha256(image_path):
    sha256 = hashlib.sha256()

    with open(image_path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# WAIT FOR FILES TO BECOME STABLE
# ============================================================

def wait_for_files_stable(files):
    """
    Waits until all files have unchanged sizes for
    FILE_STABLE_CHECKS consecutive checks.

    This prevents the classifier from reading a JPG
    while SFTP is still uploading it.
    """

    if not files:
        return

    previous_sizes = None

    for _ in range(FILE_STABLE_CHECKS):
        current_sizes = {}

        for image_path in files:
            try:
                current_sizes[str(image_path)] = image_path.stat().st_size
            except FileNotFoundError:
                continue

        if previous_sizes is not None:
            if current_sizes == previous_sizes:
                return

        previous_sizes = current_sizes

        time.sleep(FILE_STABLE_CHECK_INTERVAL)


# ============================================================
# FACE PROFILES
# ============================================================

def load_face_profiles():
    """
    Loads reference embeddings from:

        persons
        face_samples

    Returns:

        {
            "я": [embedding1, embedding2, ...],
            "жена": [embedding1, embedding2, ...]
        }
    """

    db = db_connect()

    rows = db.execute(
        """
        SELECT
            p.name,
            fs.embedding
        FROM face_samples fs
        JOIN persons p ON p.id = fs.person_id
        ORDER BY p.name, fs.id
        """
    ).fetchall()

    db.close()

    profiles = {}

    for row in rows:
        name = row["name"]
        embedding_blob = row["embedding"]

        if not embedding_blob:
            continue

        embedding = np.frombuffer(
            embedding_blob,
            dtype=np.float32,
        )

        if embedding.size == 0:
            continue

        norm = np.linalg.norm(embedding)

        if norm > 0:
            embedding = embedding / norm

        profiles.setdefault(name, []).append(embedding)

    print("FACE PROFILES")

    for name in sorted(profiles):
        print(
            f"  {name}: "
            f"{len(profiles[name])} samples"
        )

    print()

    return profiles


# ============================================================
# INSIGHTFACE
# ============================================================

def create_face_app():
    """
    InsightFace uses /models as root.

    Real models are located under:

        /models/models/buffalo_l
    """

    app = FaceAnalysis(
        name="buffalo_l",
        root=str(MODELS_ROOT),
        providers=["CPUExecutionProvider"],
    )

    app.prepare(
        ctx_id=0,
        det_size=(640, 640),
    )

    return app


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 or nb == 0:
        return 0.0

    return float(
        np.dot(a, b) / (na * nb)
    )


# ============================================================
# PERSON MATCHING
# ============================================================

def best_person_match(embedding, profiles):
    """
    For each person find maximum cosine similarity
    among all reference samples.

    Returns:

        (person_name, score)

    or:

        (None, score)
    """

    best_name = None
    best_score = 0.0

    for name, samples in profiles.items():

        person_best = 0.0

        for sample in samples:

            score = cosine_similarity(
                embedding,
                sample,
            )

            if score > person_best:
                person_best = score

        if person_best > best_score:
            best_score = person_best
            best_name = name

    if best_score < FACE_THRESHOLD:
        return None, best_score

    return best_name, best_score


# ============================================================
# FILES
# ============================================================

def get_jpg_files():

    if not UPLOAD_DIR.exists():
        raise RuntimeError(
            f"Upload directory does not exist: "
            f"{UPLOAD_DIR}"
        )

    return sorted(
        p
        for p in UPLOAD_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in {
            ".jpg",
            ".jpeg",
        }
    )


# ============================================================
# DUPLICATE CHECK
# ============================================================

def find_existing_photo(db, sha256):
    """
    Returns an existing photo row for this SHA-256,
    or None if the image is new.
    """

    return db.execute(
        """
        SELECT
            id,
            filename,
            status,
            category
        FROM photos
        WHERE sha256 = ?
        LIMIT 1
        """,
        (sha256,),
    ).fetchone()


# ============================================================
# REGISTER CLASSIFIED PHOTO
# ============================================================

def register_classified_photo(
    db,
    image_path,
    sha256,
    category,
    reason,
):
    """
    Adds a newly classified photo to the database.

    The SHA-256 UNIQUE constraint provides an additional
    database-level protection against duplicates.
    """

    now = datetime.now().isoformat()

    db.execute(
        """
        INSERT INTO photos (
            filename,
            sha256,
            status,
            category,
            created_at,
            processed_at,
            reason
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            image_path.name,
            sha256,
            "classified",
            category,
            now,
            now,
            reason,
        ),
    )

    db.commit()


# ============================================================
# FACE CLASSIFICATION
# ============================================================

def classify_image(
    image_path,
    face_app,
    profiles,
):
    """
    Analyses faces on the photograph.

    Returns:

        [
            {
                "person": "я",
                "score": 0.91,
            },
            ...
        ]

    If there are no faces:

        []
    """

    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        raise RuntimeError(
            f"Unable to read image: "
            f"{image_path.name}"
        )

    faces = face_app.get(image)

    results = []

    for face in faces:

        embedding = getattr(
            face,
            "embedding",
            None,
        )

        if embedding is None:
            continue

        name, score = best_person_match(
            embedding,
            profiles,
        )

        results.append(
            {
                "person": name,
                "score": score,
            }
        )

    return results


# ============================================================
# CLIP CLASSIFIER
# ============================================================

class ClipClassifier:

    def __init__(self):

        print("=" * 60)
        print("LOADING CLIP")
        print("=" * 60)

        print(
            f"Model: {CLIP_MODEL_NAME}"
        )

        print(
            "First run may download the model."
        )

        print()

        self.processor = CLIPProcessor.from_pretrained(
            CLIP_MODEL_NAME
        )

        self.model = CLIPModel.from_pretrained(
            CLIP_MODEL_NAME
        )

        self.model.eval()

        self.labels = [
            "a photo of a cat",
            "a photo of a landscape, nature, outdoor scenery, buildings or monuments",
            "a photo showing actual garbage, litter, trash or discarded objects",
        ]

        self.categories = [
            "кошка",
            "пейзажи",
            "мусор",
        ]

        print(
            "CLIP loaded successfully."
        )

        print()

    def classify(self, image_path):

        image = Image.open(
            image_path
        ).convert("RGB")

        inputs = self.processor(
            text=self.labels,
            images=image,
            return_tensors="pt",
            padding=True,
        )

        import torch

        with torch.no_grad():

            outputs = self.model(
                **inputs
            )

        logits_per_image = (
            outputs.logits_per_image
        )

        probabilities = (
            logits_per_image
            .softmax(dim=1)
            .cpu()
            .numpy()[0]
        )

        best_index = int(
            np.argmax(probabilities)
        )

        best_score = float(
            probabilities[best_index]
        )

        category = (
            self.categories[best_index]
        )

        return {
            "category": category,
            "score": best_score,
            "scores": {
                self.categories[i]:
                    float(probabilities[i])
                for i in range(
                    len(self.categories)
                )
            },
        }


# ============================================================
# RECOGNITION TEST
# ============================================================

def run_recognition_test():

    print("=" * 60)
    print(
        "PHOTO SORTER - RECOGNITION TEST"
    )
    print("=" * 60)

    files = get_jpg_files()

    print(
        f"JPG files: {len(files)}"
    )

    print(
        f"Face threshold: "
        f"{FACE_THRESHOLD}"
    )

    print()

    profiles = load_face_profiles()

    if not profiles:

        print(
            "ERROR: no face profiles found"
        )

        return 1

    face_app = create_face_app()

    recognized_faces = 0
    unknown_faces = 0
    no_face_photos = 0

    total = len(files)

    for index, image_path in enumerate(
        files,
        start=1,
    ):

        print(
            f"[{index}/{total}] "
            f"{image_path.name}",
            flush=True,
        )

        try:

            results = classify_image(
                image_path,
                face_app,
                profiles,
            )

        except Exception as exc:

            print(
                f"  ERROR: {exc}"
            )

            continue

        if not results:

            print(
                "  -> NO_FACE"
            )

            no_face_photos += 1

            continue

        for face_index, result in enumerate(
            results,
            start=1,
        ):

            name = result["person"]
            score = result["score"]

            if name is None:

                print(
                    f"  Face {face_index}: "
                    f"UNKNOWN "
                    f"(score={score:.4f})"
                )

                unknown_faces += 1

            else:

                print(
                    f"  Face {face_index}: "
                    f"{name} "
                    f"(score={score:.4f})"
                )

                recognized_faces += 1

    print()

    print("=" * 60)
    print(
        "RECOGNITION TEST FINISHED"
    )
    print("=" * 60)

    print(
        f"Photos tested:     {total}"
    )

    print(
        f"Faces recognized:  "
        f"{recognized_faces}"
    )

    print(
        f"Unknown faces:     "
        f"{unknown_faces}"
    )

    print(
        f"No face:           "
        f"{no_face_photos}"
    )

    return 0


# ============================================================
# PERSON CATEGORY
# ============================================================

def classify_person_category(results):
    """
    Rules:

        only me       -> я
        only wife     -> жена
        me + wife     -> мы

    If there is at least one unknown face,
    return uncertain.

    If there are no faces, return None so CLIP
    can be used.
    """

    if not results:
        return None

    known = {
        result["person"]
        for result in results
        if result["person"] is not None
    }

    unknown = any(
        result["person"] is None
        for result in results
    )

    if unknown:
        return "uncertain"

    if known == {"я"}:
        return "я"

    if known == {"жена"}:
        return "жена"

    if known == {
        "я",
        "жена",
    }:
        return "мы"

    return "uncertain"


# ============================================================
# FULL PHOTO CLASSIFICATION
# ============================================================

def classify_photo_category(
    face_results,
    clip_classifier,
    image_path,
):
    """
    First stage:

        faces.

    If there are no faces:

        CLIP.

    Returns:

        category
        details
    """

    person_category = (
        classify_person_category(
            face_results
        )
    )

    # --------------------------------------------------------
    # KNOWN PERSON
    # --------------------------------------------------------

    if person_category is not None:

        return (
            person_category,
            {
                "method": "face",
            },
        )

    # --------------------------------------------------------
    # NO FACE -> CLIP
    # --------------------------------------------------------

    clip_result = (
        clip_classifier.classify(
            image_path
        )
    )

    category = clip_result[
        "category"
    ]

    score = clip_result[
        "score"
    ]

    # --------------------------------------------------------
    # LOW CONFIDENCE
    # --------------------------------------------------------

    if score < CLIP_THRESHOLD:

        return (
            "uncertain",
            {
                "method": "clip",
                "score": score,
                "scores": clip_result[
                    "scores"
                ],
            },
        )

    return (
        category,
        {
            "method": "clip",
            "score": score,
            "scores": clip_result[
                "scores"
            ],
        },
    )


# ============================================================
# CLASSIFICATION
# ============================================================

def run_classification(
    dry_run=True,
):

    print("=" * 60)

    if dry_run:

        print(
            "PHOTO SORTER - "
            "CLASSIFICATION DRY RUN"
        )

    else:

        print(
            "PHOTO SORTER - "
            "CLASSIFICATION"
        )

    print("=" * 60)

    files = get_jpg_files()

    print(
        f"JPG files: {len(files)}"
    )

    print(
        f"Face threshold: "
        f"{FACE_THRESHOLD}"
    )

    print(
        f"CLIP threshold: "
        f"{CLIP_THRESHOLD}"
    )

    if dry_run:

        print()
        print(
            "NO FILES WILL BE MOVED"
        )

        print(
            "NO DUPLICATES WILL BE DELETED"
        )

    else:

        print()
        print(
            "NEW FILES WILL BE CLASSIFIED"
        )

        print(
            "DUPLICATES WILL BE DELETED FROM upload1"
        )

    print()

    if not files:

        print("Nothing to process.")
        return 0

    # --------------------------------------------------------
    # WAIT FOR SFTP UPLOADS TO FINISH
    # --------------------------------------------------------

    print(
        "Waiting for files to become stable..."
    )

    wait_for_files_stable(files)

    print(
        "Files are stable."
    )

    print()

    # --------------------------------------------------------
    # PROFILES
    # --------------------------------------------------------

    profiles = load_face_profiles()

    if not profiles:

        print(
            "ERROR: no face profiles found"
        )

        return 1

    # --------------------------------------------------------
    # MODELS
    # --------------------------------------------------------

    face_app = create_face_app()

    clip_classifier = ClipClassifier()

    # --------------------------------------------------------
    # COUNTERS
    # --------------------------------------------------------

    counters = {
        "я": 0,
        "жена": 0,
        "мы": 0,
        "кошка": 0,
        "пейзажи": 0,
        "мусор": 0,
        "uncertain": 0,
    }

    duplicates = 0
    hash_errors = 0
    new_files = 0

    total = len(files)

    db = db_connect()

    # --------------------------------------------------------
    # PROCESS
    # --------------------------------------------------------

    for index, image_path in enumerate(
        files,
        start=1,
    ):

        print()

        print(
            f"[{index}/{total}] "
            f"{image_path.name}",
            flush=True,
        )

        # ----------------------------------------------------
        # SHA256
        # ----------------------------------------------------

        try:

            sha256 = calculate_sha256(
                image_path
            )

        except Exception as exc:

            print(
                f"  HASH ERROR: {exc}"
            )

            hash_errors += 1

            continue

        # ----------------------------------------------------
        # DUPLICATE
        # ----------------------------------------------------

        existing = find_existing_photo(
            db,
            sha256,
        )

        if existing is not None:

            print(
                "  -> DUPLICATE"
            )

            print(
                f"     Existing: "
                f"{existing['filename']}"
            )

            print(
                f"     Category: "
                f"{existing['category']}"
            )

            duplicates += 1

            if not dry_run:

                try:

                    image_path.unlink()

                    print(
                        "  -> duplicate deleted "
                        "from upload1"
                    )

                except Exception as exc:

                    print(
                        f"  DELETE ERROR: {exc}"
                    )

            continue

        new_files += 1

        try:

            # ------------------------------------------------
            # FACE
            # ------------------------------------------------

            face_results = (
                classify_image(
                    image_path,
                    face_app,
                    profiles,
                )
            )

            # ------------------------------------------------
            # CATEGORY
            # ------------------------------------------------

            category, details = (
                classify_photo_category(
                    face_results,
                    clip_classifier,
                    image_path,
                )
            )

            counters[category] += 1

            # ------------------------------------------------
            # FACE RESULT
            # ------------------------------------------------

            if face_results:

                descriptions = []

                for result in face_results:

                    if result["person"] is None:

                        descriptions.append(
                            "UNKNOWN:"
                            f"{result['score']:.4f}"
                        )

                    else:

                        descriptions.append(
                            f"{result['person']}:"
                            f"{result['score']:.4f}"
                        )

                print(
                    "  Faces: "
                    + " ".join(
                        descriptions
                    )
                )

            # ------------------------------------------------
            # CLIP RESULT
            # ------------------------------------------------

            if details["method"] == "clip":

                print(
                    "  CLIP:"
                )

                scores = details[
                    "scores"
                ]

                print(
                    f"    кошка: "
                    f"{scores['кошка']:.4f}"
                )

                print(
                    f"    пейзажи: "
                    f"{scores['пейзажи']:.4f}"
                )

                print(
                    f"    мусор: "
                    f"{scores['мусор']:.4f}"
                )

                print(
                    f"    best: "
                    f"{category} "
                    f"score={details['score']:.4f}"
                )

            # ------------------------------------------------
            # FINAL CATEGORY
            # ------------------------------------------------

            print(
                f"  -> {category}"
            )

            # ------------------------------------------------
            # DRY RUN
            # ------------------------------------------------

            if dry_run:
                continue

            # ------------------------------------------------
            # REAL MOVE
            # ------------------------------------------------

            destination_dir = (
                SORTED_DIR / category
            )

            destination_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            destination = (
                destination_dir
                / image_path.name
            )

            # Never overwrite existing destination.
            if destination.exists():

                print(
                    "  ERROR: destination "
                    "already exists, "
                    "file NOT moved"
                )

                continue

            # ------------------------------------------------
            # MOVE
            # ------------------------------------------------

            image_path.rename(
                destination
            )

            # ------------------------------------------------
            # DATABASE
            # ------------------------------------------------

            try:

                register_classified_photo(
                    db,
                    destination,
                    sha256,
                    category,
                    details["method"],
                )

            except sqlite3.IntegrityError:

                print(
                    "  ERROR: SHA256 already "
                    "exists in database"
                )

                # The file has already been moved.
                # Do not delete anything here.

                db.rollback()

                continue

            print(
                "  -> MOVED"
            )

        except Exception as exc:

            print(
                f"  ERROR: {exc}"
            )

    db.close()

    # ========================================================
    # SUMMARY
    # ========================================================

    print()

    print("=" * 60)

    if dry_run:

        print(
            "CLASSIFICATION DRY RUN FINISHED"
        )

    else:

        print(
            "CLASSIFICATION FINISHED"
        )

    print("=" * 60)

    print(
        f"я:         {counters['я']}"
    )

    print(
        f"жена:      {counters['жена']}"
    )

    print(
        f"мы:        {counters['мы']}"
    )

    print(
        f"кошка:     {counters['кошка']}"
    )

    print(
        f"пейзажи:   {counters['пейзажи']}"
    )

    print(
        f"мусор:     {counters['мусор']}"
    )

    print(
        f"uncertain: {counters['uncertain']}"
    )

    print()

    print(
        f"New files:     {new_files}"
    )

    print(
        f"Duplicates:    {duplicates}"
    )

    print(
        f"Hash errors:   {hash_errors}"
    )

    print(
        f"TOTAL:         {new_files}"
    )

    if dry_run:

        print()
        print(
            "NO FILES WERE MOVED"
        )

        print(
            "NO DUPLICATES WERE DELETED"
        )

    else:

        print()
        print(
            "Duplicates were deleted from upload1."
        )

    return 0


# ============================================================
# MAIN
# ============================================================

def main():

    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print()

        print(
            "  python main.py "
            "test-recognition"
        )

        print(
            "  python main.py "
            "classify-dry-run"
        )

        print(
            "  python main.py "
            "classify"
        )

        return 1

    command = sys.argv[1]

    if command == "test-recognition":

        return run_recognition_test()

    if command == "classify-dry-run":

        return run_classification(
            dry_run=True
        )

    if command == "classify":

        return run_classification(
            dry_run=False
        )

    print(
        f"Unknown command: {command}"
    )

    return 1


if __name__ == "__main__":
    sys.exit(main())
