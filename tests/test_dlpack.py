'''
Tests of the clustering of arrays in the memory of a device, which the estimator receives through
DLPack. The bindings of the CPU backends accept host arrays in the same function, so the code
of the bindings is tested also without a GPU.
'''

import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(1, '../CLUEstering/')
import CLUEstering as clue
from CLUEstering import clue_kernels, cpu_omp, cpu_serial, cpu_tbb
from _estimator import _canonical_labels, _gpu_device

CPU_MODULES = [pytest.param(module, id=name)
               for name, module in [("serial", cpu_serial), ("openmp", cpu_omp), ("tbb", cpu_tbb)]
               if module is not None]


@pytest.fixture
def sissa():
    '''
    Returns the coordinates and weights of the sissa dataset with 1000 points
    '''
    df = pd.read_csv("../data/sissa_1000.csv")
    return df[["x", "y"]].to_numpy(), df["weight"].to_numpy()


class FakeGpuArray:
    '''
    Array that reports to be in the memory of a GPU through the DLPack protocol
    '''

    def __init__(self, shape, device_type=2, device_id=0):
        self.shape = shape
        self._device = (device_type, device_id)

    def __dlpack_device__(self):
        return self._device


def _outputs(n_points):
    return (np.zeros(n_points, dtype=np.int32), np.empty(n_points, dtype=np.float32),
            np.empty(n_points, dtype=np.float32), np.empty(n_points, dtype=np.int32))


def _run_separate(module, coords, weights):
    outputs = _outputs(len(coords))
    module.mainRunSeparate(np.float32(20), np.float32(10), np.float32(20), np.float32(20), [0, 0],
                           np.asfortranarray(coords, dtype=np.float32),
                           np.ascontiguousarray(weights, dtype=np.float32), *outputs,
                           clue_kernels.FlatKernel(.5), None, 0, clue_kernels.EuclideanMetric(),
                           None)
    return outputs


def _run_device(module, coords, weights):
    outputs = _outputs(len(coords))
    module.mainRunDevice(np.float32(20), np.float32(10), np.float32(20), np.float32(20), [0, 0],
                         coords, weights, *outputs, clue_kernels.FlatKernel(.5), None,
                         clue_kernels.EuclideanMetric(), None)
    return outputs


def _check_same_results(result, expected):
    labels, rho, delta, _ = result
    expected_labels, expected_rho, expected_delta, _ = expected
    # the parallel backends number the clusters in a different order at each run
    assert np.array_equal(_canonical_labels(labels), _canonical_labels(expected_labels))
    assert np.allclose(rho, expected_rho)
    assert np.allclose(delta, expected_delta)


@pytest.mark.parametrize("module", CPU_MODULES)
@pytest.mark.parametrize("layout", ["fortran float32", "c float32", "c float64", "strided"])
def test_device_coordinates_layouts(sissa, module, layout):
    '''
    The coordinates are used in place or copied into a structure of arrays, with the same results
    '''
    coords, weights = sissa
    if layout == "fortran float32":
        device_coords = np.asfortranarray(coords, dtype=np.float32)
    elif layout == "c float32":
        device_coords = np.ascontiguousarray(coords, dtype=np.float32)
    elif layout == "c float64":
        device_coords = np.ascontiguousarray(coords, dtype=np.float64)
    else:
        # every other column of a wider array
        wide = np.ascontiguousarray(np.c_[coords[:, 0], coords[:, 0], coords[:, 1]])
        device_coords = wide[:, ::2]
    expected = _run_separate(module, coords, weights)
    _check_same_results(_run_device(module, device_coords, weights.astype(np.float32)), expected)


@pytest.mark.parametrize("module", CPU_MODULES)
def test_device_weights(sissa, module):
    '''
    The weights can be float64, strided or None, which gives weight 1 to all the points
    '''
    coords, weights = sissa
    device_coords = np.asfortranarray(coords, dtype=np.float32)
    expected = _run_separate(module, coords, weights)
    _check_same_results(_run_device(module, device_coords, weights.astype(np.float64)), expected)
    strided = np.repeat(weights.astype(np.float32), 2)[::2]
    _check_same_results(_run_device(module, device_coords, strided), expected)

    expected_unit = _run_separate(module, coords, np.ones(len(coords)))
    _check_same_results(_run_device(module, device_coords, None), expected_unit)


def test_device_invalid_arrays(sissa):
    '''
    The bindings reject unsupported types, too many dimensions and inconsistent sizes
    '''
    coords, _ = sissa
    n_points = len(coords)
    with pytest.raises(ValueError, match="float32 or float64"):
        _run_device(cpu_serial, np.zeros((n_points, 2), dtype=np.int32), None)
    with pytest.raises(ValueError, match="up to 4 dimensions"):
        _run_device(cpu_serial, np.zeros((n_points, 5), dtype=np.float32), None)
    with pytest.raises(ValueError, match="same number of points"):
        _run_device(cpu_serial, np.asfortranarray(coords, dtype=np.float32),
                    np.ones(n_points - 1, dtype=np.float32))


def test_gpu_device():
    '''
    Only the arrays in the memory of a CUDA or ROCm GPU are clustered on the device
    '''
    assert _gpu_device(np.zeros((3, 2))) is None
    assert _gpu_device([[0., 1.]]) is None
    assert _gpu_device(FakeGpuArray((3, 2), device_type=2, device_id=1)) == ("gpu cuda", 1)
    assert _gpu_device(FakeGpuArray((3, 2), device_type=10)) == ("gpu hip", 0)
    # CUDA host memory
    assert _gpu_device(FakeGpuArray((3, 2), device_type=3)) is None


def test_gpu_array_checks():
    '''
    The estimator checks the GPU arrays against the backend and the device before clustering them
    '''
    X = FakeGpuArray((100, 2), device_type=2, device_id=1)
    with pytest.raises(ValueError, match="needs the 'gpu cuda' backend"):
        clue.CLUEstering(backend="cpu serial", device_id=1).fit(X)
    with pytest.raises(ValueError, match="Invalid backend"):
        clue.CLUEstering(backend="gpu", device_id=1).fit(X)
    with pytest.raises(ValueError, match="device 1, but device_id is 0"):
        clue.CLUEstering().fit(X)
    with pytest.raises(ValueError, match="2D array"):
        clue.CLUEstering().fit(FakeGpuArray((100,)))
    with pytest.raises(ValueError, match="up to 4 features"):
        clue.CLUEstering().fit(FakeGpuArray((100, 5)))
    if not clue.is_cuda_available():
        with pytest.raises(RuntimeError, match="'gpu cuda' backend is not available"):
            clue.CLUEstering(device_id=1).fit(X)


@pytest.mark.skipif(not clue.is_cuda_available(), reason="no CUDA device")
def test_cupy_array(sissa):    # pragma: no cover
    '''
    A CuPy array is clustered on its GPU with the same results as the host array
    '''
    cupy = pytest.importorskip("cupy")
    coords, weights = sissa
    expected = clue.CLUEstering(density_radius=20, min_density=10, backend="cpu serial")
    expected.fit(coords, sample_weight=weights)

    # cupy.asfortranarray accepts only CuPy arrays, so the coordinates are copied to the GPU first
    fortran_coords = cupy.asfortranarray(cupy.asarray(coords, dtype=cupy.float32))
    for device_coords in (cupy.asarray(coords), fortran_coords):
        for device_weights in (weights, cupy.asarray(weights)):
            est = clue.CLUEstering(density_radius=20, min_density=10)
            est.fit(device_coords, sample_weight=device_weights)
            assert isinstance(est.labels_, np.ndarray)
            assert np.array_equal(est.labels_, expected.labels_)
            assert np.allclose(est.rho_, expected.rho_)
            assert np.array_equal(est.seed_indices_, expected.seed_indices_)
