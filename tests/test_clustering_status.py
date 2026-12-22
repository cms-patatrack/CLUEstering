'''
Test that the results of the clustering can only be accessed after it has run successfully
'''

import sys
import numpy as np
import pytest
sys.path.insert(1, '../CLUEstering/')
import CLUEstering as clue

rng = np.random.default_rng(0)


def blobs_2d():
    '''
    Two well separated blobs of 100 points each, plus the weights
    '''
    coords = np.hstack([rng.normal(0., .1, (2, 100)), rng.normal(5., .1, (2, 100))])
    return np.vstack([coords, np.ones(200)])


def results_accessors(c):
    '''
    Callables that read the results of the clustering
    '''
    return [lambda: c.n_clusters,
            lambda: c.cluster_ids,
            lambda: c.labels,
            lambda: c.cluster_points,
            lambda: c.points_per_cluster,
            lambda: c.output_df,
            lambda: c.cluster_centroid(0),
            c.cluster_centroids]


def assert_results_not_available(c):
    for accessor in results_accessors(c):
        with pytest.raises(RuntimeError, match="results are not available"):
            accessor()


def test_results_before_reading_data():
    '''
    Test that the results can't be accessed before reading any data
    '''
    c = clue.clusterer(.5, 5.)
    assert_results_not_available(c)


def test_results_before_clustering():
    '''
    Test that the results can't be accessed after reading the data but before the clustering
    '''
    c = clue.clusterer(.5, 5.)
    c.read_data(blobs_2d())
    assert_results_not_available(c)
    with pytest.raises(RuntimeError, match="results are not available"):
        c.to_csv('.', 'never_written.csv')
    with pytest.raises(RuntimeError, match="results are not available"):
        c.cluster_plotter()


def test_run_without_data():
    '''
    Test that running the clustering without data raises an error
    '''
    c = clue.clusterer(.5, 5.)
    with pytest.raises(RuntimeError, match="No data to cluster"):
        c.run_clue(backend="cpu serial")


def test_results_after_clustering():
    '''
    Test that the results are available after the clustering
    '''
    c = clue.clusterer(.5, 5.)
    c.read_data(blobs_2d())
    c.run_clue(backend="cpu serial")
    assert c.n_clusters == 2
    assert len(c.cluster_ids) == 200
    for accessor in results_accessors(c):
        accessor()


def test_unsupported_dimensions():
    '''
    Test that clustering data with more dimensions than the bindings support raises an error
    and leaves no results, instead of assigning all the points to cluster 0 (issue #689)
    '''
    c = clue.clusterer(.5, 5.)
    c.read_data(np.vstack([rng.random((5, 200)), np.ones(200)]))
    with pytest.raises(ValueError, match="up to 4 dimensions"):
        c.run_clue(backend="cpu serial")
    assert_results_not_available(c)


def test_failed_run_invalidates_results():
    '''
    Test that a failed clustering invalidates the results of a previous successful one
    '''
    c = clue.clusterer(.5, 5.)
    c.read_data(np.vstack([rng.random((5, 200)), np.ones(200)]))
    c.run_clue(backend="cpu serial", dimensions=[0, 1])
    assert len(c.cluster_ids) == 200

    with pytest.raises(ValueError, match="up to 4 dimensions"):
        c.run_clue(backend="cpu serial")
    assert_results_not_available(c)


def test_new_data_invalidates_results():
    '''
    Test that reading new data invalidates the results of the previous clustering
    '''
    c = clue.clusterer(.5, 5.)
    c.read_data(blobs_2d())
    c.run_clue(backend="cpu serial")
    c.read_data(blobs_2d())
    assert_results_not_available(c)


def test_results_after_import(tmp_path):
    '''
    Test that the results are available after importing a previous clustering
    '''
    c = clue.clusterer(.5, 5.)
    c.read_data(blobs_2d())
    c.run_clue(backend="cpu serial")
    c.to_csv(str(tmp_path), 'clustered.csv')

    d = clue.clusterer(.5, 5.)
    d.import_clusterer(str(tmp_path) + '/', 'clustered.csv')
    assert d.n_clusters == c.n_clusters
    assert np.array_equal(d.cluster_ids, c.cluster_ids)
