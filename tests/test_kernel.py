"""The compiled kernel must agree with the readable reference on every file."""

import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.classification import classify_file
from src.parallel.batch import Batch
from src.parallel.kernel import classify
from src.utils import FileMetadata, SensitivityLevel, generate_synthetic_dataset

FRAGMENTS = [
    "123-45-6789", "4532 1234 5678 9010", "4532-12345678-9010", "555.123.4567", "5551234567",
    "a@b.co", "x.y+z@mail.example.org", "@", ".", "-", "_", " ", "\n", "%", ":", "=", "password",
    "Password:", "secret", "SECRET", "secrets", "confidential", "restricted", "classified", "internal",
    "1", "12", "a", "Z", "é", "co", "/", "word",
]


def make(content, path="/shared/a.txt", permissions=0o644, owner="user"):
    return FileMetadata("a.txt", len(content), content, permissions, path, 0.0, owner)


def reference(files):
    results = [classify_file(f) for f in files]
    return np.array([
        [r.rule_score, r.content_score, r.metadata_score, r.entropy_score, r.final_score] for r in results
    ])


def test_matches_the_reference_on_random_text():
    rng = random.Random(7)
    paths = ["/HR/a", "/hr", "/legal/x/y", "/shared/", "/x/finance/b", ""]
    files = [
        make("".join(rng.choices(FRAGMENTS, k=rng.randint(0, 8))), rng.choice(paths),
             rng.choice([0o600, 0o640, 0o644, 0o755]), rng.choice(["root", "user"]))
        for _ in range(40_000)
    ]
    expected, actual = reference(files), classify(Batch.from_files(files), threads=1)
    wrong = np.flatnonzero(np.abs(expected - actual).max(axis=1) > 1e-9)
    assert not len(wrong), (files[wrong[0]], expected[wrong[0]], actual[wrong[0]])


def test_threads_and_reference_agree_on_the_dataset():
    files = generate_synthetic_dataset(3000)
    expected = reference(files)
    for threads in (1, 2):
        np.testing.assert_allclose(classify(Batch.from_files(files), threads), expected, atol=1e-9)


@pytest.mark.parametrize("processes", [2, 3])
def test_mpi_returns_every_score_in_file_order(processes):
    code = (
        "from mpi4py import MPI; import numpy as np\n"
        "from src.parallel import Batch, classify_batch\n"
        "from src.parallel.kernel import classify\n"
        "from src.utils import generate_synthetic_dataset\n"
        "c = MPI.COMM_WORLD\n"
        "b = Batch.from_files(generate_synthetic_dataset(1001)) if c.rank == 0 else None\n"
        "s = classify_batch(c, b, 1)\n"
        "if c.rank == 0: np.testing.assert_array_equal(s, classify(b, 1)); print('same')\n"
    )
    mpiexec = Path(sys.executable).with_name("mpiexec")
    run = subprocess.run(
        [str(mpiexec), "-n", str(processes), sys.executable, "-c", code], capture_output=True, text=True,
    )
    assert "same" in run.stdout, run.stderr


@pytest.mark.parametrize("content, level", [
    ("Lunch menu for Friday.", SensitivityLevel.PUBLIC),
    ("Write to ana@example.com.", SensitivityLevel.INTERNAL),
    ("Employee record, SSN 123-45-6789.", SensitivityLevel.CONFIDENTIAL),
    ("Password: hunter2", SensitivityLevel.SECRET),
])
def test_each_level_is_reachable(content, level):
    assert classify_file(make(content)).sensitivity_level is level
