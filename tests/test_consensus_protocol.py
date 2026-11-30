"""distributed coordination study: message-based consensus equals the matrix implementation (lossless) and preserves mass."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ncp_paths  # noqa: E402,F401
from consensus_engine import average_consensus, random_connected_graph  # noqa: E402
from mas import ConsensusAgent, run_consensus  # noqa: E402
from mqtt_communication import InMemoryBus  # noqa: E402


def test_message_consensus_equals_matrix_consensus():
    rng = np.random.default_rng(4)
    n = 9
    A = random_connected_graph(n, 4, rng)
    x0 = rng.random((n, 3))
    bus = InMemoryBus(delay=0.001, jitter=0.002, seed=1)
    ids = [f"c{i}" for i in range(n)]
    ags = [ConsensusAgent(ids[i], [ids[j] for j in np.flatnonzero(A[i])], bus, lambda: bus.now) for i in range(n)]
    x, msgs = run_consensus(ags, x0, 12, lambda: bus.advance(bus.now + 0.001), "s1")
    ref = average_consensus(x0, A, 12)
    assert np.allclose(x, ref.estimates, atol=1e-12)
    assert np.allclose(x.sum(0), x0.sum(0)) and msgs == 12 * n
