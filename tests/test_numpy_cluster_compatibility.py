"""Model-free compatibility checks for the production speaker clustering paths."""

import numpy as np
import pytest
import torch

from funasr.models.campplus.cluster_backend import ClusterBackend, UmapHdbscan


@pytest.fixture(autouse=True)
def preserve_numpy_random_state():
    # The production sklearn/UMAP calls use NumPy's global random state.
    state = np.random.get_state()
    np.random.seed(17)
    try:
        yield
    finally:
        np.random.set_state(state)


def _speaker_embeddings(num_speakers, dtype, samples_per_speaker=24):
    rng = np.random.default_rng(20260909)
    expected = np.repeat(np.arange(num_speakers), samples_per_speaker)
    centers = np.eye(num_speakers, 8)
    embeddings = centers[expected] + rng.normal(0.0, 0.015, (len(expected), 8))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    order = rng.permutation(len(expected))
    return embeddings[order].astype(dtype), expected[order]


def _assert_same_partition(labels, expected):
    labels = np.asarray(labels)
    assert labels.shape == expected.shape
    assert np.issubdtype(labels.dtype, np.integer)
    assert np.all(labels >= 0), "Separated speakers must not be classified as noise"
    np.testing.assert_array_equal(
        labels[:, None] == labels[None, :],
        expected[:, None] == expected[None, :],
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_speakers", [2, 3])
def test_spectral_partition_survives_dtype_and_input_order(dtype, num_speakers):
    embeddings, expected = _speaker_embeddings(num_speakers, dtype)
    original = embeddings.copy()
    # This range selects the real spectral branch, not the <20 zero-label path.
    assert 20 <= len(embeddings) < 2048
    backend = ClusterBackend()
    labels = backend(embeddings, oracle_num=num_speakers)
    _assert_same_partition(labels, expected)

    permutation = np.random.default_rng(91).permutation(len(embeddings))
    permuted_labels = backend(embeddings[permutation], oracle_num=num_speakers)
    _assert_same_partition(permuted_labels, expected[permutation])
    np.testing.assert_array_equal(embeddings, original)


def test_spectral_oracle_can_override_two_natural_speakers():
    embeddings, expected = _speaker_embeddings(2, np.float32)
    assert np.unique(expected).size == 2
    labels = ClusterBackend()(embeddings, oracle_num=1)
    _assert_same_partition(labels, np.zeros_like(expected))


def test_umap_hdbscan_preserves_separated_speakers():
    import numba

    embeddings, expected = _speaker_embeddings(2, np.float32, samples_per_speaker=32)
    original = embeddings.copy()
    # Exercise the real wrapper on a small fixture, not the >=2048 dispatcher.
    cluster = UmapHdbscan(
        n_neighbors=10, n_components=2, min_samples=3, min_cluster_size=12
    )
    previous_threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        labels = cluster(embeddings)
    finally:
        numba.set_num_threads(previous_threads)
    _assert_same_partition(labels, expected)
    np.testing.assert_array_equal(embeddings, original)


@pytest.mark.parametrize("input_kind", ["numpy", "tensor", "tensor_with_grad", "bfloat16"])
def test_large_backend_umap_accepts_numpy_and_tensor(input_kind):
    import numba

    # Reach the production UMAP dispatcher with four well-separated speakers.
    expected = np.repeat(np.arange(4), 512)
    rng = np.random.default_rng(0)
    embeddings = np.eye(4, 192, dtype=np.float32)[expected]
    embeddings += rng.normal(0, 0.01, embeddings.shape).astype(np.float32)
    original = embeddings.copy()
    inputs = embeddings
    if input_kind == "bfloat16":
        inputs = torch.from_numpy(embeddings).bfloat16()
    elif input_kind != "numpy":
        inputs = torch.from_numpy(embeddings).requires_grad_(input_kind == "tensor_with_grad")

    previous_threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        labels = ClusterBackend()(inputs)
    finally:
        numba.set_num_threads(previous_threads)

    _assert_same_partition(labels, expected)
    np.testing.assert_array_equal(embeddings, original)


@pytest.mark.parametrize("samples_per_speaker", [24, 1024])
@pytest.mark.parametrize("dtype, with_grad", [(torch.bfloat16, False), (torch.float32, True)])
def test_known_count_tensor_inputs_across_clustering_paths(samples_per_speaker, dtype, with_grad):
    # Exercise spectral clustering below 2048 embeddings and fixed-K at that boundary.
    data, expected = _speaker_embeddings(2, np.float32, samples_per_speaker)
    inputs = torch.tensor(data, dtype=dtype, requires_grad=with_grad)
    original = inputs.detach().clone()

    labels = ClusterBackend()(inputs, oracle_num=2)

    _assert_same_partition(labels, expected)
    assert inputs.requires_grad is with_grad
    assert torch.equal(inputs, original)


def test_short_bfloat16_without_speaker_hint_stays_single_speaker():
    labels = ClusterBackend()(torch.ones(19, 192, dtype=torch.bfloat16))

    np.testing.assert_array_equal(labels, np.zeros(19, dtype=int))
