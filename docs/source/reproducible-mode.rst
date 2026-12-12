Reproducible clustering
=======================

On parallel backends the threads fill the tiles and find the seeds in an order that changes between
runs. The densities are sums of floating point numbers, so their last bits depend on that order, and
the numbering of the clusters depends on it too. In the default mode two runs on the same input can
therefore give different densities, different nearest highers and a different numbering of the
clusters.

The reproducible mode gives results that are bit-identical between runs on the same input and on the
same backend. It is enabled with the last template parameter of ``Clusterer``, or with the alias
``ReproducibleClusterer``:

.. code-block:: cpp

  clue::ReproducibleClusterer<2> algo(dc, rhoc, outlier);
  // same as clue::Clusterer<2, float, clue::DefaultAllocator, true>
  algo.make_clusters(queue, points);

In this mode:

- the points of each tile are visited in index order, so the densities are summed in the same order;
- the clusters are numbered by the order of their seeds in the points: the seed with the smallest
  index is the seed of cluster ``0``;
- the maps returned by ``getClusters`` and ``getSampleAssociations`` on device points have their
  values sorted in increasing order.

The results are not guaranteed to be the same on different backends, because the compilers can
evaluate the floating point operations in a different way.

Exact ties
----------

In both modes, when two points have exactly the same density, the point with the higher tag ranks
higher. When two candidate nearest highers are at exactly the same distance, the one with the higher
density wins, and the tag decides only when the density is also the same. When the points have no
tags, or the same tag, the point with the higher index ranks higher. Up to version 2.14.3 two points
with the same density and the same tag did not rank higher than each other, so both could become
seeds.
