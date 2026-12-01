Python Package
==============

In most cases, moDiNA can be conveniently used as a standalone Python package. 
For users interested in systematically comparing results across multiple moDiNA configurations, 
a dedicated :doc:`Nextflow pipeline <nextflow>` is provided.



Installation 
--------------

moDiNA can be installed using Conda, Docker of from source. If you face any issues, feel free to open an issue on `GitHub <https://github.com/DyHealthNet/moDiNA/issues>`_. 


.. _conda:

With Conda
~~~~~~~~~~

Currently, the **moDiNA** package is only available on `GitHub <https://github.com/DyHealthNet/moDiNA>`_.
**moDiNA** requires Python version 3.11.

It is recommended to install **moDiNA** in a clean conda (`Miniconda <https://www.anaconda.com/docs/getting-started/miniconda/main>`_) environment.
We suggest using `mamba <https://mamba.readthedocs.io/en/latest/installation/mamba-installation.html>`_, a faster drop-in replacement for conda that
improves dependency resolution. Mamba is automatically installed when
using `Miniforge <https://github.com/conda-forge/miniforge>`_.

First, follow the installation instructions for your operating system.
Then create and activate a new environment:

.. code-block:: bash

   mamba create -n modina_env python=3.11
   mamba activate modina_env


Next, install the package:

.. code-block:: bash

   pip install git+https://github.com/DyHealthNet/moDiNA.git


.. _docker:

With Docker
~~~~~~~~~~~

moDiNA is available as Docker image.

Pull the image:

.. code-block:: bash

   docker pull ghrc.io/dyhealthnet/modina:latest


Run the image:

.. code-block:: bash

   docker run -it ghrc.io/dyhealthnet/modina:latest


.. _source:

From Source
~~~~~~~~~~~

To install moDiNA from source, clone the repository and install the package using pip:

.. code-block:: bash

   git clone https://github.com/DyHealthNet/moDiNA.git
   pip install -e .


Data Input
--------------

.. _real_world:

Real-World Data
~~~~~~~~~~~~~~~

To run **moDiNA** on your own data, you need two ``pandas`` DataFrames containing
the sample data from two biological conditions (e.g. healthy and diseased). 
Each row represents a sample, while each column corresponds to a variable.

Both DataFrames must contain the same set of variables. However, they may differ
in the number of samples, as samples are generally assumed to be independent.

The data type of each variable must be specified in a metadata file containing
two columns: ``label`` and ``type``. Supported variable types are
``continuous``, ``binary``, ``nominal``, and ``ordinal``. 
Categorical variables must be encoded as numerical values.

The tables below show an example of a context DataFrame and the corresponding metadata file.

.. table:: Context Data

   +--------+-----------+-----------+--------+---------------+-----------+
   |        | Protein_A | Protein_B | Gender | Disease_Stage | Ethnicity |
   +========+===========+===========+========+===============+===========+
   | S1     | 2.31      | 5.12      | 0      | 1             | 2         |
   +--------+-----------+-----------+--------+---------------+-----------+
   | S2     | 3.04      | 4.87      | 1      | 2             | 0         |
   +--------+-----------+-----------+--------+---------------+-----------+
   | S3     | 2.76      | 5.33      | 0      | 3             | 1         |
   +--------+-----------+-----------+--------+---------------+-----------+
   | S4     | 3.18      | 4.95      | 1      | 2             | 2         |
   +--------+-----------+-----------+--------+---------------+-----------+


.. table:: Metadata

   +----------------+-----------+
   | label          | type      |
   +================+===========+
   | Protein_A      | continuous|
   +----------------+-----------+
   | Protein_B      | continuous|
   +----------------+-----------+
   | Gender         | binary    |
   +----------------+-----------+
   | Disease_Stage  | ordinal   |
   +----------------+-----------+
   | Ethnicity      | nominal   |
   +----------------+-----------+


.. _simulations:

Simulated Data
~~~~~~~~~~~~~~

Alternatively, the ``simulate_copula`` function allows you to generate two synthetic biological contexts
with continuous, binary, and ordinal categorical variables, using Gaussian copula sampling.
The occurrence and magnitude of differential effects can be controlled via the input parameters, 
allowing users to introduce both differential abundance and differential associations between variables.
This approach is particularly useful for benchmarking **moDiNA** under controlled conditions.

Parameters:

- ``name1``, ``name2``: Names of the two biological contexts.
- ``n_cont``, ``n_bi``, ``n_cat``: Number of continuous, binary and ordinal variables per context, respectively.
- ``n_samples_1``, ``n_samples_2``: Number of samples for the first and second context, respectively.
- ``n_shift_*``: Number of variables with an artificial mean shift. Replace ``*`` with the variable type, e.g., ``n_shift_cont``, ``n_shift_bi``, ``n_shift_cat``.
- ``n_corr_*``: Number of variable pairs with a correlation difference. ``*`` represents the variable type combinations, e.g., ``n_corr_cont_cont``, ``n_corr_bi_cat``, etc.
- ``n_both_*``: Number of variable pairs with both a mean shift and a correlation difference. ``*`` represents variable type combinations as above.
- ``shift``: Approximate magnitude of the mean shift measured in standard deviations (differential abundance). Defaults to 0.5.
- ``corr``: Approximate magnitude of the correlation difference measured as correlation coefficient between 0 and 1 (differential association). Defaults to 0.7.
- ``path``: Optional path to save simulated contexts, metadata, and ground truth.

Returns:

A tuple ``(context1, context2, meta, ground_truth)``:

- ``context1``: pandas DataFrame of the first simulated context.
- ``context2``: pandas DataFrame of the second simulated context.
- ``meta``: pandas DataFrame containing the data type for each variable.
- ``ground_truth``: Tuple of three lists specifying the nodes with differential effects:
  
  - nodes with mean shifts,
  - nodes with correlation differences,
  - nodes with both mean shifts and correlation differences.

Example:

.. code-block:: python

    from modina.context_simulation import simulate_copula

    context1, context2, meta, ground_truth = simulate_copula(
        n_cont=30,
        n_bi=20,
        n_cat=10,
        n_samples_1=200,
        n_samples_2=200,
        n_shift_cont=5,
        n_corr_bi_cat=2,
        n_both_cont_cat=2,
        shift=0.8,
        corr=0.6
    )


.. _analysis:
Differential Network Analysis
-----------------------------
The recommended way to use **moDiNA** is to execute the complete analysis pipeline via the ``diffnet_analysis()`` function.
It performs :ref:`context network inference <net_inference>`, :ref:`edge filtering <filtering>`, 
:ref:`differential network construction <diffnet>`, and :ref:`ranking <ranking>` of nodes and edges.
All configuration options can be specified directly through the function arguments.

Parameters:

- ``context1``, ``context2``: pandas DataFrames containing the observed data for the two contexts (rows: samples, columns: variables).
- ``meta_file``: pandas DataFrame specifying the variable metadata. Must contain the columns ``label`` and ``type`` describing each variable and its data type.
- ``edge_metric``: Edge-level metric used to compute the differential network. Options are ``'diff-P'``, ``'diff-LP'``, ``'diff-VE'``, ``'diff-LPxVE'``, ``'sum-LP-VE'`` and ``'diff-Z'`` (see :ref:`diffnet`).
- ``node_metric``: Node-level metric used to compute the differential network. Options are ``'STC-<score>'`` (statistical test centrality) with score ``P``, ``LP``, ``VE`` or ``LPxVE`` (e.g. ``'STC-P'``, ``'STC-LPxVE'``) (see :ref:`diffnet`).
- ``ranking_alg``: Ranking algorithm applied to the differential network. Options include ``'PageRank+'``, ``'PageRank'``, ``'MeanEdgeRank'``, ``'MedianEdgeRank'``, ``'MaxEdgeRank'``, ``'nodeRank'``, ``'MeanProductRank'``, ``'MedianProductRank'``, ``'MaxProductRank'``, ``'MeanMinRank'``, ``'MedianMinRank'`` and ``'MaxMinRank'``. Defaults to ``'PageRank+'``.
- ``filter_method``: Filtering method. Options include ``'degree'``, ``'density'``, and with ``filter_target='differential'`` also ``'permutation'`` (keep the edges significant in the permutation test; requires ``n_permutations > 0``). Required when ``filter_target`` is not ``None``.
- ``filter_param``: Parameter controlling the filtering strength. For ``'permutation'`` the family-wise error rate; ``0.0`` (default) means ``alpha``.
- ``filter_target``: Which network to filter. ``None`` (default) performs no filtering. ``'context-specific'`` filters the two context networks *before* constructing the differential network (using ``filter_metric`` and ``filter_rule``); ``'differential'`` filters the differential network *after* its construction, directly on the computed ``edge_metric`` (in this case ``filter_metric`` and ``filter_rule`` are ignored). When ``filter_target`` is not ``None``, ``filter_method`` must be provided.
- ``filter_metric``: Edge metric used for filtering. Options include ``'raw-P'`` (unadjusted p-value), ``'adj-P'`` (multiple testing-adjusted p-value) and ``'transformed-E'`` (variance-explained effect size, ``VE``). Only used when ``filter_target='context-specific'``.
- ``filter_rule``: Rule used to integrate the two networks during filtering. Options include ``'union'`` and ``'zero'``. Only used when ``filter_target='context-specific'``.
- ``test_type``: Statistical test used for association score calculation. Options include ``'parametric'`` and ``'nonparametric'``. Defaults to ``'nonparametric'``.
- ``nan_value``: Numerical value used to replace missing values in the context data. If ``None``, an error is raised when missing values are present.
- ``correction``: Multiple testing correction method. Options include ``'bh'`` (Benjamini-Hochberg) or ``'by'`` (Benjamini–Yekutieli). Defaults to ``'bh'``.
- ``metric_pvalue``: P-value the p-value based scores (``P``, ``LP``, ``LPxVE`` and ``diff-Z``) are computed from: ``'adj-P'`` (multiple testing-adjusted) or ``'raw-P'`` (unadjusted). Both p-values are always stored, so the adjusted p-values remain available when the metrics use ``'raw-P'``. For the ``STC`` node metrics it selects the adjusted or unadjusted node test p-value; both are kept in the node output. Defaults to ``'adj-P'``.
- ``num_workers``: Number of parallel workers used during score computation. Defaults to ``1``.
- ``n_min_valid``: Minimum number of samples, after pairwise removal of missing values, that a pairwise association test must be based on. Edges tested on fewer samples in either context are removed from both context networks. Defaults to ``10``.
- ``n_permutations``: Number of context-label permutations for the permutation test of the differential edges (see :ref:`permutation`). ``0`` (default) skips the test. With ``n_permutations > 0``, the differential edges get the columns ``p_perm`` and ``significant`` and the ranking the column ``supported``. Cannot be combined with ``filter_target='context-specific'``.
- ``permutation_seed``: Seed of the permutations. ``None`` draws one; it is stored in the returned configuration.
- ``permutation_strata``: Optional group of every sample (samples of ``context1`` first) to permute the context labels only within groups, e.g. a confounder.
- ``permutation_jobs``: Number of processes for the permutation test. Defaults to ``1``.
- ``alpha``: Family-wise error rate of the permutation test and significance level of the node tests for ``supported``. Defaults to ``0.05``.
- ``project_path``: Optional directory where intermediate results and output files will be stored.
- ``name1``, ``name2``: Names of the two contexts used for labeling and output file generation.


.. tip::

    Based on an extensive benchmark analysis performed on simulated data, we recommend the following pipeline configuration:

    - Edge Metric: ``diff-Z``
    - Node Metric: ``STC-LPxVE``
    - Ranking Algorithm: ``MaxMinRank``


Returns:

A tuple ``(ranking, rankings_per_type, edges_diff, nodes_diff, config)``:

- ``ranking``: List containing the overall ranking of nodes or edges based on the selected ranking algorithm.
- ``rankings_per_type``: Dictionary containing rankings stratified by variable type. Type-specific rankings can be accessed using the keys ``'cont'``, ``'cat'``, and ``'bi'``.
- ``edges_diff``: pandas DataFrame containing the differential edge scores.
- ``nodes_diff``: pandas DataFrame containing the differential node scores.
- ``config``: Dictionary containing the configuration parameters used in the analysis.

Example:

.. code-block:: python

    from modina.pipeline import diffnet_analysis

    ranking, rankings_per_type, edges_diff, nodes_diff, config = diffnet_analysis(
        context1=context1,
        context2=context2,
        meta_file=meta,
        edge_metric='diff-Z',
        node_metric='STC-LPxVE',
        ranking_alg='MaxMinRank',
        filter_target='context-specific',
        filter_method='density',
        filter_param=0.5,
        filter_metric='raw-P',
        filter_rule='zero'
    )


.. note::
    If a specific step of the pipeline needs to be recomputed or adjusted, it may be useful to execute
    the analysis steps separately instead of rerunning the entire pipeline. 
    The individual steps are descibed below.


.. _net_inference:
Context Network Inference
~~~~~~~~~~~~~~~~~~~~~~~~~

To infer context-specific networks, the ``compute_context_scores`` function calculates association scores for a single biological context. 
Parametric (P) or non-parametric (NP) data type-specific tests are performed using `NApy <https://github.com/DyHealthNet/NApy>`_, 
which efficiently computes pairwise statistical tests and provides enhanced support 
for missing data. Missing values must be encoded as a common numerical value.
The resulting effect sizes and p-values quantify the strength of the relationships between variables 
and are used to construct a context-specific network, where variables are represented as nodes and association scores as weighted edges.
The table below provides an overview of all implemented statistical tests.

.. list-table::
   :header-rows: 1
   :widths: 25 20 15 40 10

   * - Test
     - Effect Size
     - Range
     - Data
     - Type
   * - Pearson
     - r
     - [-1, 1]
     - Cont–Cont
     - P
   * - Spearman
     - ρ
     - [-1, 1]
     - Cont–Cont, Cont–Ord, Ord–Ord
     - NP
   * - t-test
     - Cohen's d
     - (-∞, ∞)
     - Cont–Bin
     - P
   * - Mann–Whitney U
     - Cohen's d
     - (-∞, ∞)
     - Cont–Bin, Bin–Ord
     - NP
   * - ANOVA
     - Partial η²
     - [0, 1]
     - Cont–Nom
     - P
   * - Kruskal–Wallis
     - η²
     - [0, 1]
     - Cont–Nom, Ord–Nom
     - NP
   * - χ²-test
     - Cramer's V
     - [0, 1]
     - Bin–Bin, Bin–Nom, Nom–Nom
     - P, NP


Parameters:

- ``context_data``: pandas DataFrame containing the observed data (rows: samples, columns: variables).
- ``meta_file``: pandas DataFrame specifying the variable metadata. Must contain the columns ``label`` and ``type`` describing each variable and its data type.
- ``test_type``: Statistical tests used for network inference. Options include ``'parametric'`` and ``'nonparametric'``. Defaults to ``'nonparametric'``.
- ``correction``: Multiple testing correction method. Options include ``'bh'`` (Benjamini-Hochberg) or ``'by'`` (Benjamini–Yekutieli). Defaults to ``'bh'``.
- ``num_workers``: Number of parallel workers for computation. Defaults to ``1``.
- ``n_min_valid``: Minimum number of samples, after pairwise removal of missing values, that a pairwise association test must be based on. Pairs below this are excluded from the returned scores and listed in the ``scores_na`` diagnostics with ``reason='low_n'``. Defaults to ``10``.
- ``path``: Optional file path to save the computed scores as a CSV file. Defaults to ``None``.
- ``nan_value``: Numerical value used to replace missing values in the context data. If ``None``, an error is raised when missing values are present.

Returns:

A pandas DataFrame containing the computed association scores for all variable pairs, with the columns
``label1``, ``label2``, ``raw-P`` (unadjusted p-value), ``adj-P`` (p-value adjusted for multiple testing with
``correction`` across all edges, or per test type with ``correction_scope='local'``), ``raw-E`` (effect size),
``test_type`` and ``n`` (number of samples the test is based on). ``log-P`` and ``inv-P`` are
:math:`-\log_{10}` and :math:`1 -` the adjusted p-value.

Example:

.. code-block:: python

    from modina.context_net_inference import compute_context_scores

    scores = compute_context_scores(
        context_data=context1,
        meta_file=meta,
        test_type='nonparametric',
        correction='bh',
        num_workers=4,
        path='context1_scores.csv',
        nan_value=-999
    )


.. _filtering:
Edge Filtering
~~~~~~~~~~~~~~
The statistical network inference step produces fully connected networks, where every pair of variables is linked by an edge.
To reduce network complexity, insignificant edges with large p-values or small effect sizes can be removed. All filtering
functions share the same basic principle: edges are first ordered according to a score and then thresholded to achieve a
desired network characteristic. The ``degree`` method reduces a network to a specified average node degree, while the
``density`` method enforces a predefined network density by keeping only a certain percentage of all possible edges.

**moDiNA** offers three filtering functions depending on *what* is filtered:

- ``filter``: filters the two **context-specific** networks *before* the differential network is built. This is the
  ``filter_target='context-specific'`` behaviour of :func:`diffnet_analysis`.
- ``filter_single``: filters a **single** context network. Useful when you are only interested in filtering one network
  outside of a full differential analysis.
- ``filter_differential``: filters the **differential** network *after* it has been constructed, directly on the
  already-computed ``edge_metric``. This is the ``filter_target='differential'`` behaviour of :func:`diffnet_analysis`.

Filtering the context-specific networks (``filter`` / ``filter_single``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Context-specific filtering orders the edges of each context network according to a ``filter_metric`` — either the
unadjusted p-value (``'raw-P'``), the multiple testing-adjusted p-value (``'adj-P'``) or the absolute
variance-explained effect size (``'transformed-E'``, see ``VE`` below).

When filtering the two context networks jointly with ``filter``, there are two alternative rules for integrating them.
The ``union`` rule retains all edges that are present in either network, preserving their original association scores.
This approach can recover edges that were eliminated in one network. However, the resulting context-specific networks remain structurally identical.
If the node metrics should also reflect edges that are only present in one context, use the ``zero`` rule instead.
Under the ``zero`` rule, removed edges are treated as missing and will be assigned insignificant p-values of 1.0 and effect sizes of 0.0 in downstream calculations.

The ``filter_single`` function filters a single network with the same ``filter_method``/``filter_param``/``filter_metric``
options, but without a ``filter_rule`` (there is only one network, so nothing has to be integrated). The
variance-explained effect size is computed per network, so a single network can be filtered on it as well.

Parameters:

- ``scores1``, ``scores2``: pandas DataFrames containing the statistical association scores for Context 1 and Context 2.
- ``context1``, ``context2``: pandas DataFrames with the raw context data for Context 1 and Context 2.
- ``filter_method``: Filtering method to apply. Options include ``'degree'`` or ``'density'``. Defaults to None (no filtering).
- ``filter_param``: Parameter controlling the strength or threshold of the filtering method.
- ``filter_metric``: Edge metric used as the basis for filtering. Options include the unadjusted p-value (use ``'raw-P'``), the multiple testing-adjusted p-value (use ``'adj-P'``) or the absolute variance-explained effect size (use ``'transformed-E'``).
- ``filter_rule``: Rule used to integrate the two networks during filtering. Options include ``'union'`` and ``'zero'`` .
- ``path``: Optional path to save the filtered scores and context data as CSV files. Defaults to None.

Returns:

A tuple ``(scores1_filtered, scores2_filtered, context1_filtered, context2_filtered)``:

- ``scores1_filtered``, ``scores2_filtered``: pandas DataFrames containing the filtered association scores for each context.
- ``context1_filtered``, ``context2_filtered``: pandas DataFrames containing the raw context data for all variables that remain connected by at least one edge in the filtered networks.

Examples:

.. code-block:: python

    from modina.edge_filtering import filter

    # Degree filtering
    scores1_filtered, scores2_filtered, context1_filtered, context2_filtered = filter(
        scores1=scores1,
        scores2=scores2,
        context1=context1,
        context2=context2,
        filter_method='degree',
        filter_param=5,
        filter_metric='raw-P',
        filter_rule='zero'
    )

    # Density filtering
    scores1_filtered, scores2_filtered, context1_filtered, context2_filtered = filter(
        scores1=scores1,
        scores2=scores2,
        context1=context1,
        context2=context2,
        filter_method='density',
        filter_param=0.8,
        filter_metric='transformed-E',
        filter_rule='zero'
    )

    # Filtering a single context network
    from modina.edge_filtering import filter_single

    scores_filtered, context_filtered = filter_single(
        scores=scores1,
        context=context1,
        filter_method='degree',
        filter_param=5,
        filter_metric='raw-P'
    )


Filtering the differential network (``filter_differential``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Instead of filtering the context-specific networks, the **differential** network itself can be filtered after it has
been constructed. Because the differential network is a single graph whose edges already carry the chosen ``edge_metric``
(e.g. ``diff-Z``, ``diff-LP``), there is nothing to integrate across contexts and no p-value-vs-effect-size choice to make:
filtering always keeps the strongest edges according to the computed ``edge_metric``. Consequently, ``filter_metric`` and
``filter_rule`` do not apply here.

Parameters:

- ``edges_diff``: pandas DataFrame containing the differential edge scores (as returned by :func:`compute_diff_edges`).
- ``edge_metric``: Name of the differential edge-metric column to filter on.
- ``filter_method``: Filtering method to apply. Options include ``'degree'``, ``'density'`` or ``'permutation'`` (keep the edges with ``p_perm < filter_param``; requires the ``p_perm`` column of :ref:`permutation`).
- ``filter_param``: Parameter controlling the strength or threshold of the filtering method.
- ``path``: Optional path to save the filtered edges and per-node statistics as CSV files. Defaults to None.

Returns:

A tuple ``(edges_filtered, edge_node_stats)``:

- ``edges_filtered``: pandas DataFrame containing the retained differential edges.
- ``edge_node_stats``: pandas DataFrame with the per-node statistics recomputed over the retained edges.

Example:

.. code-block:: python

    from modina.edge_filtering import filter_differential

    edges_filtered, edge_node_stats = filter_differential(
        edges_diff=edges_diff,
        edge_metric='diff-Z',
        filter_method='degree',
        filter_param=5
    )


.. note::
    Edge filtering can substantially reduce the runtime of **moDiNA** for large datasets.


.. _permutation:

Permutation Test of the Differential Edges (``permutation_test``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
A differential edge metric measures how much an association changes between the contexts, but it is not a calibrated
test statistic: ``diff-Z``, for instance, is built from multiple testing-adjusted p-values. How large a difference has
to be to exceed chance depends on the data (sample sizes, density of the association background, rare categories,
missing values). The permutation test answers this for the data at hand. The context labels are permuted (keeping the
context sizes), both context networks and the edge metric are recomputed with the same settings, and the largest edge
value of every permuted network is recorded. The adjusted p-value of an edge is the share of permutations whose largest
edge value reaches the observed value of the edge,

.. math::

   p_{\text{perm}}(e) = \frac{1 + \#\{b : \max_{e'} T^*_b(e') \ge T(e)\}}{1 + B},

the single-step maxT procedure of Westfall and Young (1993), which controls the family-wise error rate over all edges.
Comparing with the maximum of the permuted network, rather than with each edge's own permutation distribution, keeps
the test valid for edges of variables with very rare categories, whose own permutation distribution is degenerate.

The edge metric itself is not changed: it remains the measure of how much an association changes, and the permutation
test adds whether the change exceeds chance. The test assumes that the samples are exchangeable between the contexts
under the null hypothesis (use ``strata`` to permute only within groups, e.g. of a confounder), and it also flags
differences that arise from a different composition of the contexts. It requires an edge metric on a comparable scale
across test types, such as ``diff-Z`` (other metrics give a warning). Every permutation repeats the context network
inference, so the runtime grows with ``n_permutations``; the smallest attainable p-value is
:math:`1 / (B + 1)`, and a p-value near ``alpha`` needs more permutations to be decided.

Parameters:

- ``context1``, ``context2``, ``meta_file``: as for :func:`diffnet_analysis`.
- ``edge_metric``: Edge metric to test. Defaults to ``'diff-Z'``.
- ``n_permutations``: Number of permutations. Defaults to ``1000``.
- ``alpha``: Family-wise error rate for the ``significant`` column. Defaults to ``0.05``.
- ``seed``: Seed of the permutations. Permutation *i* uses a generator seeded with ``(seed, i)``, so the result does not depend on ``n_jobs``.
- ``n_jobs``: Number of processes. Defaults to ``1``.
- ``strata``: Optional group of every sample (samples of ``context1`` first) to permute only within groups.
- ``test_type``, ``correction``, ``correction_scope``, ``nan_value``, ``n_min_valid``, ``metric_pvalue``: the settings of the analysis whose edges are tested.

Returns:

A DataFrame with the columns ``label1``, ``label2``, the edge metric, ``p_perm`` and ``significant``, one row per
edge. ``attrs['null_max']`` holds the largest edge value of every permutation.

Example:

.. code-block:: python

    from modina import permutation_test, filter_differential

    perm = permutation_test(context1, context2, meta_file=meta, edge_metric='diff-Z',
                            n_permutations=10000, seed=1, n_jobs=8, nan_value=-99)
    significant_edges = perm[perm['significant']]

    # or within the full analysis, ranking on the significant edges only
    ranking, edges_diff, nodes_diff, config = diffnet_analysis(
        context1, context2, meta, edge_metric='diff-Z', node_metric='STC-LPxVE', ranking_alg='MaxMinRank',
        nan_value=-99, n_permutations=10000, permutation_seed=1, permutation_jobs=8,
        filter_target='differential', filter_method='permutation')


.. _diffnet:
Differential Network Construction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
.. figure:: _static/node_edge_metrics.png
   :alt: Differential edge and node metrics
   :width: 800px
   :align: center

   **Figure 1:** (A) Effect size normalization and (B) definition of differential edge and node metrics. 
   Created with BioRender.com.


Two context-specific networks are aggregated into a differential network using a 
variety of node- and edge-level metrics provided in the ``compute_diff_network`` function. 
All metrics are built from the same per-context scores, so every score can be compared across the
edge and node metric families. For each edge (association test) in a context, with :math:`p` the
p-value and :math:`E` the effect size:

- ``P`` :math:`= 1 - p`: linear significance.
- ``LP`` :math:`= -\log_{10}(p)`: log significance, which resolves p-values across orders of magnitude.
- ``VE``: variance-explained effect size. Correlation-like effect sizes (Pearson, Spearman,
  rank-biserial, point-biserial, Cramér's V) are squared with their sign retained; partial
  :math:`\eta^2` and :math:`\eta^2` are already variance-explained and used as is. Since effect sizes from
  data type-specific tests are located on different scales, this puts them on a common scale: a given value has
  the same interpretation for every test and dataset.
- ``LPxVE`` :math:`= LP \cdot VE`: combines the evidence for an
  association with its strength and direction, so that only significant *and* substantial
  associations obtain a high score.

By default, :math:`p` is the multiple testing-adjusted p-value (``adj-P``). With ``metric_pvalue='raw-P'`` the
unadjusted p-value (``raw-P``) is used instead. Both are always kept, in the score tables and in the differential
edge output (``raw-P_<context>`` and ``adj-P_<context>``), so the adjusted p-values can be reported without
entering the metrics.

.. note::
   ``LP`` (and therefore ``LPxVE``) depends on the sample size as well as on the effect
   size. Differential metrics built on it assume comparable effective (complete-case) sample sizes in
   both contexts. Because :math:`-\log_{10}(p)` grows roughly with the square of the test statistic, a small
   difference between two strong associations also gives a large ``diff-LP``. With imbalanced contexts or
   strong, stable associations, prefer ``diff-Z`` (or the effect-size based score ``VE``).

Edge metrics:

- ``diff-<score>``: absolute difference of a score between the two contexts, for every score above.
- ``sum-LP-VE``: sum of ``diff-LP`` and ``diff-VE``, an additive alternative to the product.
- ``diff-Z``: change of the standardised effect size between the contexts, in units of its standard error,

  .. math::

     \text{diff-Z} = \frac{\left| z_1 / \sqrt{n_1} - z_2 / \sqrt{n_2} \right|}{\sqrt{1/n_1 + 1/n_2}},
     \qquad z_c = \Phi^{-1}(1 - p_c / 2) \cdot \operatorname{sign}(E_c),

  with :math:`p_c` the p-value (see ``metric_pvalue``) and :math:`n_c` the number of samples of the test in context
  :math:`c` (unsigned effect sizes, Cramér's V and :math:`\eta^2`, keep a positive sign).
  :math:`z_c / \sqrt{n_c}` is a standardised effect size (for a correlation approximately
  :math:`\operatorname{atanh}(r)`), so an association of equal strength gives ``diff-Z`` close to 0
  whatever the sample sizes, and a difference between two strong associations is not inflated. Each test
  keeps its own p-value, so the metric applies to every test type. With adjusted p-values, non-significant
  associations are shrunk towards 0 as in ``diff-LP``. It needs the per-edge sample size column ``n``, which
  ``compute_context_scores`` writes. It uses no effect-size rescaling and can be combined with every node metric.

Node metrics (``STC-<score>``, for every score above):

- ``STC-<score>``: statistical test centrality. Each node is tested directly for a difference between the
  contexts (chi-squared test for nominal and binary nodes, Mann-Whitney U test for ordinal nodes, and t-test
  or Mann-Whitney U test for continuous nodes depending on ``test_type``), with multiple testing correction
  across nodes. The node output keeps both the unadjusted (``raw-P``) and the adjusted (``adj-P``) p-value of the
  node test; ``metric_pvalue`` selects which one the scores are derived from. The scores use that p-value and the absolute effect size (Cramér's V,
  rank-biserial or point-biserial correlation), with ``VE`` the squared effect size.

Parameters:

- ``scores1``, ``scores2``: pandas DataFrames containing the statistical association scores of the two context-specific networks.
- ``context1``, ``context2``: pandas DataFrames containing the observed data for the two contexts (rows: samples, columns: variables).
- ``edge_metric``: Edge-level metric used to compute the differential network. Options are ``'diff-P'``, ``'diff-LP'``, ``'diff-VE'``, ``'diff-LPxVE'``, ``'sum-LP-VE'`` and ``'diff-Z'`` (see :ref:`diffnet`).
- ``node_metric``: Node-level metric used to compute the differential network. Options are ``'STC-<score>'`` (statistical test centrality) with score ``P``, ``LP``, ``VE`` or ``LPxVE`` (e.g. ``'STC-P'``, ``'STC-LPxVE'``) (see :ref:`diffnet`).
- ``nan_value``: Numerical value used to replace missing values in the context data. If ``None``, an error is raised when missing values are present.
- ``correction``: Multiple testing correction method. Options include ``'bh'`` (Benjamini-Hochberg) or ``'by'`` (Benjamini–Yekutieli). Defaults to ``'bh'``.
- ``metric_pvalue``: P-value the p-value based scores are computed from: ``'adj-P'`` (multiple testing-adjusted) or ``'raw-P'`` (unadjusted). For the ``STC`` node metrics it selects the adjusted or unadjusted node test p-value; both are kept in the node output. Defaults to ``'adj-P'``.
- ``path``: Optional directory where the computed differential scores will be saved.
- ``format``: Output format used when saving the differential network. Options include ``'csv'`` and ``'graphml'``. Defaults to ``'csv'``.
- ``meta_file``: pandas DataFrame containing metadata about the variables. Must include the columns ``label`` and ``type``. Required when using the ``STC`` node metrics.
- ``test_type``: Statistical test used for continuous nodes in the ``STC`` metrics. Options include ``'parametric'`` and ``'nonparametric'``. Defaults to ``'nonparametric'``.


Returns:

A tuple ``(edges_diff, nodes_diff, edge_node_stats)``:

- ``edges_diff``: pandas DataFrame containing the computed differential edge scores.
- ``nodes_diff``: pandas DataFrame containing the computed differential node scores.
- ``edge_node_stats``: node-indexed pandas DataFrame with summary statistics (min, max, median, mean, sd) of the (absolute) edge metric over the edges incident to each node, plus ``edge-percentile-mean`` (mean percentile rank of a node's edges within the global distribution of all edges). ``None`` if no ``edge_metric`` was provided.

Example:

.. code-block:: python

    from modina.diff_network import compute_diff_network

    edges_diff, nodes_diff, edge_node_stats = compute_diff_network(
        scores1=scores_context1,
        scores2=scores_context2,
        context1=data_context1,
        context2=data_context2,
        edge_metric='diff-Z',
        node_metric='STC-LPxVE',
        test_type='nonparametric',
        meta_file=meta
    )


.. _ranking:
Ranking
~~~~~~~

The final step in differential network analysis with **moDiNA** is to rank nodes or edges 
according to their differential activity using the ``compute_ranking`` function. 
Several ranking algorithms are available, which differ in the type of evidence they incorporate. 
In particular, algorithms may use differential edge and/or node scores. 
The table below summarizes the implemented ranking methods and their required inputs.

+-----------------------+-------------------+------------------+
| Ranking Algorithm     |       Input       | Output           |
+                       +---------+---------+                  +
|                       | Edges   | Nodes   |                  |
+=======================+=========+=========+==================+
| ``MeanEdgeRank``      | ✓       |         | node ranking     |
+-----------------------+---------+---------+------------------+
| ``MedianEdgeRank``    | ✓       |         | node ranking     |
+-----------------------+---------+---------+------------------+
| ``MaxEdgeRank``       | ✓       |         | node ranking     |
+-----------------------+---------+---------+------------------+
| ``PageRank``          | ✓       |         | node ranking     |
+-----------------------+---------+---------+------------------+
| ``PageRank+``         | ✓       | ✓       | node ranking     |
+-----------------------+---------+---------+------------------+
| ``nodeRank``          |         | ✓       | node ranking     |
+-----------------------+---------+---------+------------------+
| ``MeanProductRank``   | ✓       | ✓       | node ranking     |
+-----------------------+---------+---------+------------------+
| ``MedianProductRank`` | ✓       | ✓       | node ranking     |
+-----------------------+---------+---------+------------------+
| ``MaxProductRank``    | ✓       | ✓       | node ranking     |
+-----------------------+---------+---------+------------------+
| ``MeanMinRank``       | ✓       | ✓       | node ranking     |
+-----------------------+---------+---------+------------------+
| ``MedianMinRank``     | ✓       | ✓       | node ranking     |
+-----------------------+---------+---------+------------------+
| ``MaxMinRank``        | ✓       | ✓       | node ranking     |
+-----------------------+---------+---------+------------------+

``MeanEdgeRank``, ``MedianEdgeRank`` and ``MaxEdgeRank`` score each node by the mean (``edge-mean``),
median (``edge-median``) or maximum (``edge-max``) of the edge metric over its incident edges. The maximum
scores a node by its single strongest change; unlike the mean, it is not diluted when only a few of a
node's many edges change.

``MeanProductRank``, ``MedianProductRank`` and ``MaxProductRank`` rank the nodes by their node metric and by
the mean (``edge-mean``), median (``edge-median``) or maximum (``edge-max``) of their incident edge metric,
and score each node by the
product of both ranks. Their score is therefore better when lower; the ``rank`` column is 1 for the top
node for every algorithm. The two component ranks are returned as ``rank_node`` and ``rank_edge``.
A node needs to stand out in both.

``MeanMinRank``, ``MedianMinRank`` and ``MaxMinRank`` use the same two ranks but score each node by the better
(smaller) of them, so a node is ranked high when it stands out in either: by its node metric (for instance a
mean shift) or by its edges (an association change). Ties between equal minima are broken by the other rank.
``MaxMinRank`` combines this with the undiluted maximum edge statistic and finds both kinds of effect without
filtering the differential network.

Parameters:

- ``nodes_diff``: pandas DataFrame containing differential node scores.
- ``edges_diff``: pandas DataFrame containing differential edge scores.
- ``ranking_alg``: Ranking algorithm to compute. Options include ``'PageRank+'``, ``'PageRank'``, ``'MeanEdgeRank'``, ``'MedianEdgeRank'``, ``'MaxEdgeRank'``, ``'nodeRank'``, ``'MeanProductRank'``, ``'MedianProductRank'``, ``'MaxProductRank'``, ``'MeanMinRank'``, ``'MedianMinRank'`` and ``'MaxMinRank'``.
- ``meta_file``: Optional pandas DataFrame specifying node metadata (columns ``label`` and ``type``), used to generate type-specific rankings.
- ``path``: Optional file path to save the resulting ranking as a CSV file.
- ``edge_node_stats``: Optional precomputed per-node edge statistics (as returned by ``compute_diff_edges`` / ``compute_diff_network``). If omitted but an edge metric was employed, the statistics are computed on the fly.

.. note::

   For the node-indexed rankings the output is additionally enriched with the node-metric value (when a node metric was employed) and with per-node edge statistics ``edge-min``, ``edge-max``, ``edge-median``, ``edge-mean``, ``edge-sd`` over the absolute edge metric, plus ``edge-percentile-mean`` (the mean percentile rank of a node's edges within the global distribution of all edges) when an edge metric was employed.

Returns:

A tuple ``(ranks, rank_dict)``:

- ``ranks``: List containing the ranked nodes, sorted in descending order.
- ``rank_dict``: Dictionary containing rankings per data type:

  - ``'cont'``: Continuous variables  
  - ``'ord'``: Ordinal variables
  - ``'nom'``: Nominal variables 
  - ``'bi'``: Binary variables  

Example:

.. code-block:: python

    from ranking import compute_ranking

    # Personalized PageRank
    rankings, rank_dict = compute_ranking(
        nodes_diff=nodes_diff,
        edges_diff=edges_diff,
        ranking_alg='PageRank+',
        meta_file=meta
    )
