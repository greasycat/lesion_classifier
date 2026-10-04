# purpose:     Shen 2019 End2end reference (released DDSM ResNet50 [512-512-1024]x2 whole-image model) on the
#              real CC test sets, image level, following the meta-repo's End2end predict recipe
# expectation: End2end was trained on DDSM, so on CBIS-DDSM Mass-Test CC it should rank malignant above
#              benign (meta-repo 0.904 on Shen's DDSM test, breast level, all lesions) and be weakest on
#              CMMD (meta-repo 0.534); an AUROC near 0.5 on CBIS would point at the preprocessing first
# created:     2026-10-03
"""Meta-repo recipe (models/end2end/predict/{preprocess,generate_predictions}.py):
  1. ImageMagick auto_level (stretch to the full 16-bit range), forced resize to 896x1152 (w x h,
     aspect not kept), PNG; here: (x - min)/(max - min) * 65535, cv2 INTER_AREA resize (ImageMagick's
     default filter is not reproduced exactly).
  2. x * 0.003891 (-> 0..255), minus the data set's mean pixel intensity (DDSM 52.18, CMMD 18.01),
     replicated to 3 channels; no flip, no crop.
  3. score = softmax output [1] (malignant).
Weights: third_party/end2end/ddsm_resnet50_s10_[512-512-1024]x2.h5 (Google Drive id
0B1PVLadG_dCKSUJYdzNyZjVsZHc, sha1 acd05c43a1d9ca85962dc0746556cededa312880), Keras 2.0.4 h5 loaded with
tf_keras 2.18 on CPU. TensorFlow is not a project dependency; run in an isolated uv environment:

  uv run --no-project --python 3.12 --with "tensorflow-cpu==2.18.*" --with "tf_keras==2.18.*" \
      --with h5py --with pydicom --with pandas --with opencv-python-headless --with pyyaml \
      python scripts/gmic_msynth/eval_end2end.py
Writes experiments/mammography-lesion-classification-r1B/preds/end2end/real_<set>.csv
"""

import os
import sys
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pydicom  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

WEIGHTS = PROJECT / "third_party" / "end2end" / "ddsm_resnet50_s10_[512-512-1024]x2.h5"
OUT = PROJECT / "experiments" / "mammography-lesion-classification-r1B" / "preds" / "end2end"
SETS = {"cbis_ddsm": (PROJECT / "manifests" / "cbis_ddsm" / "mass_test_cc.csv", 52.18),
        "cmmd": (PROJECT / "manifests" / "cmmd" / "mass_cc.csv", 18.01)}


def prep(path, mean):
    d = pydicom.dcmread(path)
    x = d.pixel_array.astype(np.float32)
    if d.PhotometricInterpretation == "MONOCHROME1":
        x = x.max() - x
    x = (x - x.min()) / max(x.max() - x.min(), 1e-6) * 65535.0
    x = cv2.resize(x, (896, 1152), interpolation=cv2.INTER_AREA)
    x = x * 0.003891 - mean
    return np.repeat(x[..., None], 3, axis=2)


def main():
    import tensorflow as tf
    import tf_keras
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model = tf_keras.models.load_model(str(WEIGHTS), compile=False)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (man, mean) in SETS.items():
        df = pd.read_csv(man)
        root = dataset_dir(name)
        preds, t0 = [], time.time()
        for k, p in enumerate(df.image):
            preds.append(float(model.predict(prep(str(root / p), mean)[None], verbose=0)[0, 1]))
            if (k + 1) % 100 == 0:
                print(f"{name} {k + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
        out = df[["image", "patient_id", "laterality", "malignant"]].copy()
        out["prob"] = preds
        out.to_csv(OUT / f"real_{name}.csv", index=False, float_format="%.6g")
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
