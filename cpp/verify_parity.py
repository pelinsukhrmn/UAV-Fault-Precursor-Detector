# C++ ileri geçişinin gerçek modellerle sayısal olarak eşleştiğini doğrulamak için referans veri üretir.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import os
os.chdir(Path(__file__).resolve().parent.parent)

from inference_common import load_artifacts, build_windows
from ardupilot_log import load_flight_log
from synthetic_flights import generate_flight

N_WINDOWS = 1000
LOG = "data/sitl_motor_out_1.bin"

# Gerçek log repoda yoksa (CI) sentetik uçuşlar kullanılır: burada ölçülen model doğruluğu değil,
# C++ ile Keras'ın aynı girdide aynı çıktıyı vermesidir.
if Path(LOG).exists():
    source = LOG
    data = load_flight_log(LOG)
else:
    source = "synthetic flights"
    rng = np.random.default_rng(0)
    data = pd.concat([generate_flight(i, rng, n_faults_range=(2, 2)) for i in range(12)], ignore_index=True)

lines = []
for prefix in ["fault", "fault_next"]:
    meta, scaler, model = load_artifacts(prefix)
    windows, window_end_idx = build_windows(data.copy(), meta)
    # Uçuşun yalnızca başını değil tamamını kapsamak için eşit aralıklı örnekle.
    windows = windows[np.unique(np.linspace(0, len(windows) - 1, N_WINDOWS).astype(int))]

    n, w, f = windows.shape
    scaled = scaler.transform(windows.reshape(-1, f)).reshape(n, w, f)
    probs = model.predict(scaled, verbose=0)
    predicted = sorted({str(meta["classes"][k]) for k in probs.argmax(axis=1)})
    print(f"{prefix}: {n} windows, predicted classes: {', '.join(predicted)}")

    lines.append(f"MODEL {prefix} {n} {f} {w} {len(meta['classes'])}")
    for i in range(n):
        row_floats = " ".join(f"{v:.9g}" for v in windows[i].flatten())
        prob_floats = " ".join(f"{v:.9g}" for v in probs[i])
        lines.append(f"{row_floats} | {prob_floats}")

out_path = Path(__file__).resolve().parent / "parity_data.txt"
out_path.write_text("\n".join(lines) + "\n")
print(f"Wrote {out_path} from {source}")
