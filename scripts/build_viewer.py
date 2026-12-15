"""Export static examples from fixed AI-generated sheets and the local epoch-8 model.

Run from the project root with python -m scripts.build_viewer. The contact
sheets are independent illustrations, without real MRI geometry or sequences.
"""
from pathlib import Path
import json
import tempfile

import numpy as np
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
import torch

from app.constants import MODEL_ID, TARGETS
from app.raw_preprocess import read_windows
from app.settings import Settings
from app.worker import load_engine, sha256

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
# Only these four generated assets may be used to produce the public scores.
SHEETS = {
    "sagittal": (3, "f3612bfcc8bfbb7eda1e81ac2d04cc5d5d85ca81fbc92492e1623df7477c5803"),
    "coronal": (4, "e8e85be26a4bf0c5f510d56d21816739c8ef3e9c41b689849cb88915806e2a67"),
    "axial": (2, "3f209df5b3609675c28947493d059b4b7d5479449e63dd16dfa6e284a4a35f2c"),
    "single": (0, "c7a3767e7764fdb5601bae7e51327c2c151e67e47fbe5d14703d70ec783bc6c1"),
}


def read_sheet(name):
    """Encode the eight tiles as temporary DICOM frames with synthetic spacing."""
    path = SITE / "assets" / f"{name}.webp"
    if sha256(path) != SHEETS[name][1]:
        raise ValueError(f"Unexpected demo input: {name}")
    pixels = np.asarray(Image.open(path).convert("L"))
    height, width = pixels.shape
    size = min(height // 2, width // 4)
    with tempfile.TemporaryDirectory() as folder:
        for i in range(8):
            top, left = i // 4 * height // 2, i % 4 * width // 4
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = MRImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            frame = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
            frame.Rows = frame.Columns = size
            frame.BitsAllocated = frame.BitsStored = 8
            frame.HighBit, frame.PixelRepresentation = 7, 0
            frame.PhotometricInterpretation, frame.SamplesPerPixel = "MONOCHROME2", 1
            frame.PixelSpacing = [140 / size] * 2
            frame.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            frame.ImagePositionPatient = [0, 0, 3 * i]
            frame.PixelData = pixels[top:top+size, left:left+size].tobytes()
            frame.save_as(Path(folder) / f"{i}.dcm", enforce_file_format=True)
        images, valid, details = read_windows(Path(folder))
        if not valid.all() or details["errors"]:
            raise ValueError(f"Incomplete generated sequence: {name}")
        return images


@torch.inference_mode()
def predict(model, sheets, names):
    images = torch.zeros(1, 40, 3, 224, 224, dtype=torch.uint8)
    valid = torch.zeros(1, 40, dtype=torch.bool)
    slots = torch.arange(5).repeat_interleave(8)[None]
    for name in names:
        start = SHEETS[name][0] * 8
        images[0, start:start+8] = torch.from_numpy(sheets[name])
        valid[0, start:start+8] = True
    # Read pre-softmax attention without changing the forward pass.
    captured = []
    handle = model.attention.register_forward_hook(lambda layer, args, out: captured.append(out))
    try:
        scores = model(images, valid, slots, chunk=8).sigmoid()[0]
    finally:
        handle.remove()
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    peak = captured[0][0].masked_fill(~valid[0, :, None], -torch.inf).argmax(dim=0)
    # read_windows samples eight centers from the six interior tiles.
    centers = np.rint(np.linspace(1, 6, 8)).astype(int)
    by_slot = {SHEETS[n][0]: n for n in names}
    return [
        {"score": round(float(score), 6), "plane": by_slot[k // 8], "slice": int(centers[k % 8])+1}
        for score, k in zip(scores, peak.tolist(), strict=True)
    ]


def main():
    model = load_engine(Settings.from_env())
    sheets = {name: read_sheet(name) for name in SHEETS}
    report = json.loads((ROOT / "docs/epoch8_weak_validation.json").read_text())
    assert [row["target"] for row in report["per_target"]] == TARGETS
    examples = {name: predict(model, sheets, [name]) for name in sheets}
    examples["all"] = predict(model, sheets, ["sagittal", "coronal", "axial"])
    payload = {
        "model": MODEL_ID, "synthetic": True, "targets": TARGETS,
        "validation": [{key: row[key] for key in ("known", "positives", "auc")}
                       for row in report["per_target"]],
        "examples": examples,
    }
    (SITE / "scores.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
