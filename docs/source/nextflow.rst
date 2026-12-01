Nextflow Pipeline
========

For users interested in systematically comparing results across multiple moDiNA configurations, 
the :doc:`Nextflow pipeline <nextflow>` is the correct choice as it enables parallel, local execution using conda, Docker, Singularity, and distributed execution on HPC clusters using SLURM. 



Installation 
--------------

.. note::
    If you are new to Nextflow, please refer to `this page <https://nf-co.re/docs/usage/installation>`_ on how to set-up Nextflow. 

Then you need to clone the moDiNA Nextflow pipeline repository:

.. code-block:: bash

    git clone https://github.com/DyHealthNet/moDiNA_nf_pipeline.git


TODO: create conda environments if this is not working automatically...

Parameters 
--------------

The Nextflow pipeline is designed to run multiple configurations in parallel, allowing users to systematically evaluate different settings and their impact on the results. 
To specify the configurations, you can either change the parameters in the nextflow.config file or create a configuration file (e.g., `params.yml`) that contains the parameters for each configuration you want to run.


Pipeline Parameters
--------------

This page documents all configurable parameters of the moDiNA Nextflow pipeline.
Parameters are set in ``nextflow.config`` or via a YAML params file (``-params-file params.yml``).


General Parameters
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 40

   * - Parameter
     - Type
     - Default
     - Description
   * - ``name_context_1``
     - ``string``
     - ``'context1'``
     - Label assigned to the first context (e.g. ``"Female"`` or ``"Control"``).
   * - ``name_context_2``
     - ``string``
     - ``'context2'``
     - Label assigned to the second context (e.g. ``"Male"`` or ``"Disease"``).
   * - ``run_type``
     - ``string``
     - ``'file'``
     - Determines how moDiNA configurations are specified. One of ``single`` (one fixed configuration), ``all`` (all valid combinations), or ``file`` (read from a CSV samplesheet).
   * - ``data_type``
     - ``string``
     - ``'simulation'``
     - Source of input data. Either ``simulation`` (generate synthetic data via copula) or ``real`` (provide real-world data files).
   * - ``out_dir``
     - ``path``
     - ``''``
     - Absolute path to the directory where all pipeline outputs are written.
   * - ``work_dir``
     - ``path``
     - ``''``
     - Absolute path to the work directory of the Nextflow pipeline.
   * - ``evaluation``
     - ``boolean``
     - ``true``
     - Boolean specifying whether evaluation plots should be generated.
 
Environment Parameters
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Type
     - Description
   * - ``conda_modina_env``
     - ``path``
     - Absolute path to the conda environment used for all core moDiNA processes (network inference, ranking, …).
   * - ``conda_eval_env``
     - ``path``
     - Absolute path to the conda environment used for R-based evaluation processes.


Simulation Parameters (``simulation.*``)
~~~~~~~~~~~~~~~

Only required when ``data_type = 'simulation'``.

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 40

   * - Parameter
     - Type
     - Default
     - Description
   * - ``simulation.n_simulations``
     - ``integer``
     - ``3``
     - Number of independent simulation replicates to run.
   * - ``simulation.n_bi``
     - ``integer``
     - ``50``
     - Number of binary nodes to simulate.
   * - ``simulation.n_cont``
     - ``integer``
     - ``50``
     - Number of continuous nodes to simulate.
   * - ``simulation.n_cat``
     - ``integer``
     - ``50``
     - Number of categorical nodes to simulate.
   * - ``simulation.n_samples_1``
     - ``integer``
     - ``500``
     - Number of samples (observations) for the first context.
   * - ``simulation.n_samples_2``
     - ``integer``
     - ``500``
     - Number of samples (observations) for the second context.
   * - ``simulation.n_shift_cont``
     - ``integer``
     - ``4``
     - Number of continuous nodes with an artificially introduced mean shift between contexts.
   * - ``simulation.n_shift_bi``
     - ``integer``
     - ``4``
     - Number of binary nodes with an artificially introduced mean shift between contexts.
   * - ``simulation.n_shift_cat``
     - ``integer``
     - ``4``
     - Number of categorical nodes with an artificially introduced mean shift between contexts.
   * - ``simulation.n_corr_cont_cont``
     - ``integer``
     - ``2``
     - Number of continuous–continuous node pairs with an artificially introduced correlation difference between contexts.
   * - ``simulation.n_corr_bi_bi``
     - ``integer``
     - ``2``
     - Number of binary–binary node pairs with an artificially introduced correlation difference between contexts.
   * - ``simulation.n_corr_cat_cat``
     - ``integer``
     - ``2``
     - Number of categorical–categorical node pairs with an artificially introduced correlation difference between contexts.
   * - ``simulation.n_corr_bi_cont``
     - ``integer``
     - ``2``
     - Number of binary–continuous node pairs with an artificially introduced correlation difference between contexts.
   * - ``simulation.n_corr_bi_cat``
     - ``integer``
     - ``2``
     - Number of binary–categorical node pairs with an artificially introduced correlation difference between contexts.
   * - ``simulation.n_corr_cont_cat``
     - ``integer``
     - ``2``
     - Number of continuous–categorical node pairs with an artificially introduced correlation difference between contexts.
   * - ``simulation.n_both_cont_cont``
     - ``integer``
     - ``2``
     - Number of continuous–continuous node pairs with both a mean shift and a correlation difference.
   * - ``simulation.n_both_bi_bi``
     - ``integer``
     - ``2``
     - Number of binary–binary node pairs with both a mean shift and a correlation difference.
   * - ``simulation.n_both_cat_cat``
     - ``integer``
     - ``2``
     - Number of categorical–categorical node pairs with both a mean shift and a correlation difference.
   * - ``simulation.n_both_bi_cont``
     - ``integer``
     - ``2``
     - Number of binary–continuous node pairs with both a mean shift and a correlation difference.
   * - ``simulation.n_both_bi_cat``
     - ``integer``
     - ``2``
     - Number of binary–categorical node pairs with both a mean shift and a correlation difference.
   * - ``simulation.n_both_cont_cat``
     - ``integer``
     - ``2``
     - Number of continuous–categorical node pairs with both a mean shift and a correlation difference.
   * - ``simulation.shift``
     - ``float``
     - ``0.5``
     - Magnitude of the mean shift introduced in shifted nodes. Must be ≥ 0.
   * - ``simulation.corr``
     - ``float``
     - ``0.7``
     - Target correlation difference introduced in correlated node pairs. Must be in [0, 1].


Real-World Data Parameters (``real_world_data.*``)
~~~~~~~~~~~~~~~

Only required when ``data_type = 'real'``.

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 40

   * - Parameter
     - Type
     - Default
     - Description
   * - ``real_world_data.path_context_1``
     - ``path``
     - ``''``
     - Absolute path to the CSV data file for context 1 (rows: samples, columns: variables).
   * - ``real_world_data.path_context_2``
     - ``path``
     - ``''``
     - Absolute path to the CSV data file for context 2 (rows: samples, columns: variables).
   * - ``real_world_data.path_meta``
     - ``path``
     - ``''``
     - Absolute path to the metadata CSV file containing variable labels and data types.


Differential Network Analysis Parameters (``diff_net_analysis.*``)
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 40

   * - Parameter
     - Type
     - Default
     - Description
   * - ``diff_net_analysis.path_config``
     - ``path``
     - ``'input_samplesheet.csv'``
     - Path to the CSV samplesheet listing moDiNA configurations to run. Required when ``run_type = 'file'``. Columns: ``node_metric``, ``edge_metric``, ``ranking_algorithm``.
   * - ``diff_net_analysis.node_metric``
     - ``string``
     - ``'STC-P'``
     - Node-level differential metric. Used when ``run_type = 'single'``. One of: ``STC-<score>`` with score ``P``, ``LP``, ``VE``, ``LPxVE`` (e.g. ``STC-P``), or ``None``.
   * - ``diff_net_analysis.edge_metric``
     - ``string``
     - ``'diff-LPxVE'``
     - Edge-level differential metric. Used when ``run_type = 'single'``. One of: ``diff-P``, ``diff-LP``, ``diff-VE``, ``diff-LPxVE``, ``sum-LP-VE``, ``diff-Z``, or ``None``. See the score definitions in the Python package documentation.
   * - ``diff_net_analysis.ranking_algorithm``
     - ``string``
     - ``'PageRank+'``
     - Algorithm used to rank nodes and edges in the differential network. Used when ``run_type = 'single'``. One of: ``PageRank+``, ``PageRank``, ``MeanEdgeRank``, ``MedianEdgeRank``, ``MaxEdgeRank``, ``nodeRank``, ``MeanProductRank``, ``MedianProductRank``, ``MaxProductRank``, ``MeanMinRank``, ``MedianMinRank``, ``MaxMinRank``.
   * - ``diff_net_analysis.filter_method``
     - ``string``
     - ``''``
     - Method to filter edges. One of: ``degree``, ``density``, and with ``filter_target = 'differential'`` also ``permutation`` (keep the edges significant in the permutation test at ``alpha``; requires ``n_permutations > 0``). Required when ``filter_target`` is set.
   * - ``diff_net_analysis.filter_param``
     - ``integer / float``
     - ``2``
     - Parameter for the chosen filter method. Integer for ``degree``; float in (0, 1) for ``density``.
   * - ``diff_net_analysis.filter_target``
     - ``string``
     - ``''``
     - Which network to filter. Leave empty to skip filtering. ``context-specific`` filters the two context networks before differential analysis (using ``filter_metric`` and ``filter_rule``); ``differential`` filters the differential network on the computed ``edge_metric`` (``filter_metric`` and ``filter_rule`` are ignored). When set, ``filter_method`` is required.
   * - ``diff_net_analysis.filter_metric``
     - ``string``
     - ``'raw-P'``
     - Edge score used as the basis for filtering. One of: ``raw-P`` (unadjusted p-value), ``adj-P`` (adjusted p-value), ``transformed-E`` (variance-explained effect size). Required when ``filter_method`` is set and ``filter_target`` is ``context-specific``.
   * - ``diff_net_analysis.filter_rule``
     - ``string``
     - ``'zero'``
     - Rule applied when filtering edges. One of: ``zero`` (set filtered edges to zero), ``union`` (keep edges present in at least one context). Required when ``filter_method`` is set and ``filter_target`` is ``context-specific``.
   * - ``diff_net_analysis.test_type``
     - ``string``
     - ``'nonparametric'``
     - Type of statistical test used during context network inference. One of: ``parametric``, ``nonparametric``.
   * - ``diff_net_analysis.nan_value``
     - ``integer``
     - ``-89``
     - Sentinel value in input data that represents missing / NA values.
   * - ``diff_net_analysis.n_min_valid``
     - ``integer``
     - ``10``
     - Minimum number of samples (after pairwise removal of missing values) a pairwise association test must be based on. Edges below this in either context are removed from both.
   * - ``diff_net_analysis.multiple_testing``
     - ``string``
     - ``'bh'``
     - Multiple testing correction method applied to association p-values. One of: ``bh`` (Benjamini–Hochberg), ``by`` (Benjamini–Yekutieli). The unadjusted p-value is stored as ``raw-P``, the adjusted one as ``adj-P``.
   * - ``diff_net_analysis.n_permutations``
     - ``integer``
     - ``0``
     - Number of context-label permutations for the permutation test of the differential edges (single-step maxT, Westfall & Young); ``0`` skips it. With ``n_permutations > 0``, every differential edge file (``permutation/*_perm_edge_metrics.csv``) gets ``p_perm`` (family-wise error adjusted) and ``significant`` (``p_perm < alpha``), the rankings get ``supported`` (node test with adjusted p < ``alpha``, or a significant edge), and ``permutation/permutation_null.csv`` holds the largest edge value of every permutation and edge metric. Requires an edge metric on a comparable scale across test types (``diff-Z``; others give a warning). Cannot be combined with ``filter_target = 'context-specific'``.
   * - ``diff_net_analysis.permutation_seed``
     - ``integer``
     - ``1``
     - Seed of the permutations. Permutation *i* is seeded with (``permutation_seed``, *i*), so the result does not depend on ``permutation_chunks``.
   * - ``diff_net_analysis.permutation_chunks``
     - ``integer``
     - ``10``
     - Number of jobs the permutations are split into (each uses the process cpus, 8 by default).
   * - ``diff_net_analysis.alpha``
     - ``float``
     - ``0.05``
     - Family-wise error rate of the permutation test (``significant``, ``filter_method = 'permutation'``) and significance level of the node tests for ``supported``.
   * - ``diff_net_analysis.metric_pvalue``
     - ``string``
     - ``'adj-P'``
     - P-value the p-value based edge and node scores (P, LP, LPxVE, diff-Z) are computed from. One of: ``adj-P`` (adjusted), ``raw-P`` (unadjusted). Both stay in the score and edge files. For STC it selects the adjusted or unadjusted node test p-value; both are kept in the node metric files.


Usage 
--------------

You can choose between the following profiles: conda, docker, singularity, slurm. The respective profile will be used to execute the pipeline with the appropriate containerization or job scheduling system.
You can specify the profile using the `-profile` flag when running the Nextflow pipeline. For example, to run the pipeline using conda for package management and SLURM for distributed execution, you would use the following command:

Now, you can run the Nextflow pipeline using the following command:

.. code-block:: bash

    nextflow run main.nf -profile conda,slurm

If you have stored the parameters in a params.yml file instead of the nextflow.config file, you can specify the path to this file using the `-params-file` flag:

.. code-block:: bash

    nextflow run main.nf -profile conda,slurm -params-file path/to/your/params.yml


Pipeline Output
--------------

The results are stored in the specified output directory, which is organized by differential network analysis steps and evaluation steps.

The main output of the pipeline includes:

- Simulated datasets for each simulation replicate (if ``data_type = 'simulation'``).
- Inferred context-specific networks for each context and simulation.
- Node and edge metrics files for each configuration and simulation.
- Ranking results for each configuration and simulation.
- Evaluation results.

In the following, we provide some examples of evaluation results generated by the Nextflow pipeline.

For evaluating the strength of the simulation, we can check the distribution of the introduced mean shifts and correlation differences across the simulated nodes and node pairs.

.. image:: _static/mean_shift_point_plot.png
   :alt: Mean shift point plot
   :width: 600px
   :align: center

.. image:: _static/association_scores_point_plot.png
   :alt: Association scores point plot
   :width: 600px
   :align: center


The performance of the different configurations can be evaluated using for example the AUC heatmap, which shows the AUC values for each configuration averaged across all simulation replicates.

.. image:: _static/overall_heatmap_auc.png
   :alt: AUC heatmap
   :width: 600px
   :align: center
