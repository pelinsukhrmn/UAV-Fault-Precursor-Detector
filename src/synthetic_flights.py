# Arıza segmentleri eklenmiş sentetik uçuşlar üretir (eğitim ve C++ parity kontrolü ortak kullanır).
import numpy as np
import pandas as pd

from flight_data import FEATURES, MODE_CYCLE as CYCLE, MODE_PARAMS, SPEED_SCALE_RANGE, PITCH_TRIM_RANGE, randomize_mode_params
from fault_injection import FAULT_CLASSES, FAULT_GENERATORS

N_FAULTS_RANGE = (0, 2)


def sample_mode_segment(mode, n, rng, mode_params):
    params = mode_params[mode]
    return {f: rng.normal(params[f][0], params[f][1], n) for f in FEATURES}


def sample_transition_segment(mode_a, mode_b, n, rng, mode_params):
    params_a, params_b = mode_params[mode_a], mode_params[mode_b]
    alphas = np.linspace(1.0, 0.0, n)
    out = {}
    for f in FEATURES:
        mean_a, std_a = params_a[f]
        mean_b, std_b = params_b[f]
        blended_mean = alphas * mean_a + (1 - alphas) * mean_b
        noise_std = max(std_a, std_b) * 1.2
        out[f] = rng.normal(blended_mean, noise_std)
    return out


def generate_flight(flight_id, rng, n_faults_range=N_FAULTS_RANGE):
    mission_scale = rng.uniform(*SPEED_SCALE_RANGE)
    pitch_trim = rng.uniform(*PITCH_TRIM_RANGE)
    mode_params = randomize_mode_params(MODE_PARAMS, mission_scale, pitch_trim)

    segments = []
    context_modes = []
    for i, mode in enumerate(CYCLE):
        n = int(rng.integers(15, 30))
        segments.append(("normal", sample_mode_segment(mode, n, rng, mode_params)))
        context_modes.append(mode)
        next_mode = CYCLE[(i + 1) % len(CYCLE)]
        n_t = int(rng.integers(5, 10))
        segments.append(("normal", sample_transition_segment(mode, next_mode, n_t, rng, mode_params)))
        context_modes.append(mode)

    n_faults = int(rng.integers(n_faults_range[0], n_faults_range[1] + 1))
    for _ in range(n_faults):
        fault_type = rng.choice(FAULT_CLASSES)
        insert_at = int(rng.integers(0, len(segments) + 1))
        context_mode = context_modes[min(insert_at, len(context_modes) - 1)]
        n_f = int(rng.integers(30, 70))
        fault_values = FAULT_GENERATORS[fault_type](n_f, rng, mode_params[context_mode])
        segments.insert(insert_at, (fault_type, fault_values))
        context_modes.insert(insert_at, context_mode)

    labels = []
    feature_arrays = {f: [] for f in FEATURES}
    for label, values in segments:
        n = len(values[FEATURES[0]])
        labels.extend([label] * n)
        for f in FEATURES:
            feature_arrays[f].append(values[f])

    df = pd.DataFrame({f: np.concatenate(feature_arrays[f]) for f in FEATURES})
    df["fault"] = labels
    df["flight_id"] = flight_id
    return df
