import numpy as np

from fault_injection import FAULT_CLASSES
from flight_data import FEATURES
from synthetic_flights import generate_flight


def test_same_seed_gives_same_flight():
    a = generate_flight(3, np.random.default_rng(7))
    b = generate_flight(3, np.random.default_rng(7))
    assert a.equals(b)
    assert (a["flight_id"] == 3).all()
    assert not a[FEATURES].isna().any().any()


def test_fault_count_controls_labels():
    clean = generate_flight(0, np.random.default_rng(0), n_faults_range=(0, 0))
    faulty = generate_flight(0, np.random.default_rng(0), n_faults_range=(2, 2))
    assert set(clean["fault"]) == {"normal"}
    assert set(faulty["fault"]) & set(FAULT_CLASSES)
