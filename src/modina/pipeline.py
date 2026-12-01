from modina.context_net_inference import compute_context_scores
from modina.diff_net_construction import compute_diff_network
from modina.edge_filtering import filter, filter_differential
from modina.ranking import compute_ranking, check_pagerank_damping
from modina.metrics import check_edge_metric, check_node_metric, check_ranking_alg, check_metric_pvalue
from modina.permutation import permutation_test

import json
import logging
import os
from typing import Tuple, Optional
import pandas as pd


# Wrapper function to perform the whole moDiNA pipeline
def diffnet_analysis(context1: pd.DataFrame, context2: pd.DataFrame, meta_file: pd.DataFrame, edge_metric: Optional[str] = None, node_metric: Optional[str] = None, ranking_alg: str = 'PageRank+',
                     pagerank_damping: float = 0.85,
                     filter_method: Optional[str] = None, filter_param: float = 0.0, filter_metric: Optional[str] = None, filter_rule: Optional[str]=None, filter_target: Optional[str] = None,
                     test_type: str = 'nonparametric', nan_value: Optional[int] = None,
                     correction: str = 'bh', correction_scope: str = 'global', metric_pvalue: str = 'adj-P',
                     num_workers: int=1, n_min_valid: int = 10,
                     n_permutations: int = 0, permutation_seed: Optional[int] = None, permutation_strata=None,
                     permutation_jobs: int = 1, alpha: float = 0.05,
                     project_path: Optional[str] = None, name1: str = 'context1', name2: str = 'context2'):
    """
    Wrapper function to perform an end-to-end differential network analysis following the moDiNA pipeline.

    :param context1: Observed data of Context 1 (rows: samples, columns: variables).
    :param context2: Observed data of Context 2 (rows: samples, columns: variables).
    :param meta_file: Metadata file containing a 'label' and 'type' column to specify the data type of each variable.
    :param test_type: Type of statistical tests to use for association score calculation. Defaults to 'nonparametric'.
    :param nan_value: Numerical value used for NaN values in the context data. If None, an error will be raised if such values are present. Defaults to None.
    :param correction: Correction method for multiple testing. Defaults to 'bh'.
    :param correction_scope: Scope of the multiple-testing correction. 'global' pools all edges (and all nodes for STC) into one family; 'local' corrects separately within each statistical test type and, for STC, within each test type used to compare nodes across contexts (chi-squared for nominal/binary nodes, Mann-Whitney U for ordinal nodes, and t-test or Mann-Whitney U for continuous nodes). Defaults to 'global'.
    :param metric_pvalue: P-value the p-value based scores (P, LP, LPxVE, Z) of the edge and node metrics are computed from: 'adj-P' (multiple-testing adjusted) or 'raw-P' (unadjusted). Both are always stored in the score tables, so the adjusted p-values stay available with 'raw-P'. For STC it selects the adjusted or unadjusted node test p-value; both are kept in the node output. Defaults to 'adj-P'.
    :param num_workers: Number of workers for parallel processing. Defaults to 1.
    :param n_min_valid: Minimum number of samples (after pairwise removal of missing values) a pairwise association test must be based on. Edges below this in either context are removed from both. Defaults to 10.
    :param filter_method: Method used for filtering: 'degree' or 'density', or with filter_target 'differential' also
                          'permutation' (keep the edges significant in the permutation test; requires
                          n_permutations > 0). Defaults to None.
    :param filter_param: Parameter for the specified filtering method. For 'permutation' the family-wise error rate;
                         0.0 (default) means alpha. Defaults to 0.0.
    :param filter_metric: Edge metric used for filtering. Only used when filter_target is 'context-specific'. Defaults to None.
    :param filter_rule: Rule to integrate the networks during filtering. Only used when filter_target is 'context-specific'. Defaults to None.
    :param filter_target: Which network to filter. None (default) performs no filtering. 'context-specific' filters the two context networks before building the differential network (using filter_metric and filter_rule); 'differential' filters the differential network on the computed edge_metric (filter_metric and filter_rule are ignored). When filter_target is not None, filter_method must be provided.
    :param edge_metric: Edge metric used to construct the differential network: 'diff-<score>' with score P, LP, VE or LPxVE, 'sum-LP-VE', or 'diff-Z'.
    :param node_metric: Node metric used to construct the differential network: 'STC-<score>' (statistical test centrality) with score P, LP, VE or LPxVE.
    :param ranking_alg: Ranking algorithm to compute. Options are 'PageRank+', 'PageRank', 'MeanEdgeRank', 'MedianEdgeRank', 'MaxEdgeRank', 'nodeRank', 'MeanProductRank', 'MedianProductRank', 'MaxProductRank', 'MeanMinRank', 'MedianMinRank' and 'MaxMinRank'. Defaults to 'PageRank+'.
    :param pagerank_damping: Damping factor (alpha) of 'PageRank+' and 'PageRank', in [0, 1). Ignored by the other ranking algorithms. Defaults to 0.85.
    :param n_permutations: Number of context-label permutations for the permutation test of the differential edges
                           (modina.permutation.permutation_test, single-step maxT). 0 (default) skips the test.
                           With n_permutations > 0, the differential edges get the columns 'p_perm' (family-wise
                           error adjusted) and 'significant' (p_perm < alpha), and the ranking the column
                           'supported' (node test with adjusted p < alpha, or at least one significant edge).
                           Cannot be combined with filter_target 'context-specific'.
    :param permutation_seed: Seed of the permutations. None draws one; it is stored in the returned config.
    :param permutation_strata: Optional group of every sample (samples of context1 first) to permute the context
                               labels only within groups, e.g. a confounder. Defaults to None.
    :param permutation_jobs: Number of processes for the permutation test. Defaults to 1.
    :param alpha: Significance level of the permutation test (family-wise error rate) and of the node tests for the
                  'supported' column. Defaults to 0.05.
    :param name1: Name of Context 1. Used for saving files. Defaults to 'context1'.
    :param name2: Name of Context 2. Used for saving files. Defaults to 'context2'.
    :param project_path: Optional path to save results. Defaults to None.
    :return: A tuple (ranking, edges_diff, nodes_diff, config) containing the computed ranking, differential edges, differential nodes, and configuration parameters.
    """

    # Validate the metric configuration before any (expensive) score computation
    if edge_metric is not None:
        check_edge_metric(edge_metric)
    if node_metric is not None:
        check_node_metric(node_metric)
    check_ranking_alg(ranking_alg)
    check_pagerank_damping(pagerank_damping)
    check_metric_pvalue(metric_pvalue)
    if n_permutations:
        if edge_metric is None:
            raise ValueError("The permutation test (n_permutations > 0) requires an 'edge_metric'.")
        if filter_target == 'context-specific':
            raise ValueError("The permutation test cannot be combined with filter_target 'context-specific', as the "
                             "filtering of the context networks would have to be repeated for every permutation. Use "
                             "filter_target 'differential' (e.g. with filter_method 'permutation') instead.")
    if filter_method == 'permutation':
        if filter_target != 'differential' or not n_permutations:
            raise ValueError("filter_method 'permutation' requires filter_target 'differential' and n_permutations > 0.")
        if not filter_param:
            filter_param = alpha

    if project_path is not None:
        os.makedirs(project_path, exist_ok=True)
        config_path = os.path.join(project_path, 'config.json')
        ranking_path = os.path.join(project_path, f'{ranking_alg}.csv')
    else:
        config_path = None
        ranking_path = None

    # Score calculation
    logging.info('Computing association scores...')
    scores1 = compute_context_scores(context_data=context1, meta_file=meta_file, test_type=test_type, correction=correction,
                                     num_workers=num_workers, path=project_path, name=name1, nan_value=nan_value,
                                     n_min_valid=n_min_valid, correction_scope=correction_scope)
    scores2 = compute_context_scores(context_data=context2, meta_file=meta_file, test_type=test_type, correction=correction,
                                     num_workers=num_workers, path=project_path, name=name2, nan_value=nan_value,
                                     n_min_valid=n_min_valid, correction_scope=correction_scope)
    logging.info('Done.')

    if filter_target is not None:
        if filter_target not in ('context-specific', 'differential'):
            raise ValueError(f"Invalid filter_target '{filter_target}'. Choose from: 'context-specific', 'differential', or None (no filtering).")
        if filter_method is None:
            raise ValueError("Please provide a 'filter_method' when 'filter_target' is set.")

    # Context-specific filtering (before differential network construction)
    if filter_target == 'context-specific':
        logging.info('Edge filtering (context-specific networks)...')
        scores1_filtered, scores2_filtered, context1_filtered, context2_filtered = filter(context1=context1, context2=context2, scores1=scores1, scores2=scores2,
                                                                                            filter_method=filter_method, filter_param=filter_param, filter_metric=filter_metric, filter_rule=filter_rule)
        logging.info('Done.')
    else:
        if filter_target is None:
            logging.warning('The differential network will be computed based on unfiltered data. No filtering will be performed (filter_target is None).')
        scores1_filtered = scores1.copy()
        scores2_filtered = scores2.copy()
        context1_filtered = context1.copy()
        context2_filtered = context2.copy()

    # Differential network computation
    logging.info('Computing differential network...')
    edges_diff, nodes_diff, edge_node_stats = compute_diff_network(scores1=scores1_filtered, scores2=scores2_filtered,
                                                  context1=context1_filtered, context2=context2_filtered,
                                                  edge_metric=edge_metric, node_metric=node_metric,
                                                  num_workers=num_workers,
                                                  correction=correction, correction_scope=correction_scope,
                                                  path=project_path, format='csv',
                                                  meta_file=meta_file, test_type=test_type, nan_value=nan_value,
                                                  name1=name1, name2=name2, metric_pvalue=metric_pvalue)
    logging.info('Done.')

    # Permutation test of the differential edges (before any filtering of the differential network)
    permutation = None
    if n_permutations:
        logging.info('Permutation test of the differential edges...')
        permutation = permutation_test(context1=context1, context2=context2, meta_file=meta_file,
                                       edge_metric=edge_metric, n_permutations=n_permutations, alpha=alpha,
                                       seed=permutation_seed, n_jobs=permutation_jobs, strata=permutation_strata,
                                       test_type=test_type, correction=correction, correction_scope=correction_scope,
                                       nan_value=nan_value, n_min_valid=n_min_valid, metric_pvalue=metric_pvalue,
                                       observed_edges=edges_diff)
        permutation_seed = permutation.attrs['seed']
        attrs = edges_diff.attrs
        edges_diff = edges_diff.merge(permutation[['label1', 'label2', 'p_perm', 'significant']],
                                      on=['label1', 'label2'], how='left')
        edges_diff.attrs.update(attrs, null_max=permutation.attrs['null_max'])
        if project_path is not None:
            edges_diff.to_csv(os.path.join(project_path, 'diff_edges.csv'))
            pd.DataFrame({'max_' + edge_metric: permutation.attrs['null_max']}).to_csv(
                os.path.join(project_path, 'permutation_null.csv'), index_label='permutation')
        logging.info('Done.')

    # Differential filtering (after differential network construction)
    if filter_target == 'differential':
        if edge_metric is None:
            raise ValueError("Differential filtering (filter_target='differential') requires an 'edge_metric' to filter on.")
        if filter_metric is not None or filter_rule is not None:
            logging.warning("filter_metric and filter_rule are ignored when filter_target is 'differential'; "
                            "filtering always uses the computed edge_metric.")
        logging.info('Edge filtering (differential network)...')
        edges_diff, edge_node_stats = filter_differential(edges_diff=edges_diff, edge_metric=edge_metric,
                                                           filter_method=filter_method, filter_param=filter_param)
        # Overwrite the differential-network files saved by compute_diff_network with the filtered versions
        if project_path is not None:
            edges_path = os.path.join(project_path, 'diff_edges.csv')
            edges_diff.to_csv(edges_path)
            edge_node_stats.to_csv(os.path.join(project_path, 'diff_edges_node_stats.csv'))
        logging.info('Done.')

    # Ranking
    logging.info('Computing ranking...')
    ranking = compute_ranking(edges_diff=edges_diff, nodes_diff=nodes_diff, ranking_alg=ranking_alg,
                              path=ranking_path, meta_file=meta_file, edge_node_stats=edge_node_stats,
                              pagerank_damping=pagerank_damping)
    # Supported nodes: own difference significant (node test) or at least one edge significant in the permutation test
    if permutation is not None:
        sig = permutation[permutation['significant']]
        with_edge = set(sig['label1']) | set(sig['label2'])
        node_sig = set()
        if nodes_diff is not None and 'adj-P' in nodes_diff.columns:
            node_sig = set(nodes_diff.index[nodes_diff['adj-P'] < alpha])
        ranking['supported'] = ranking['node'].isin(with_edge | node_sig)
        if ranking_path is not None:
            ranking.to_csv(ranking_path, index=False)
    logging.info('Done.')

    # Create config dict
    params = {
        'name1': name1,
        'name2': name2,
        'test_type': test_type,
        'correction':  correction,
        'correction_scope': correction_scope,
        'metric_pvalue': metric_pvalue,
        'n_min_valid': n_min_valid,
        'filter_method': filter_method,
        'filter_metric': filter_metric,
        'filter_rule': filter_rule,
        'filter_param': filter_param,
        'filter_target': filter_target,
        'edge_metric': edge_metric,
        'node_metric': node_metric,
        'ranking_alg': ranking_alg,
        'pagerank_damping': pagerank_damping,
        'n_permutations': n_permutations,
        'permutation_seed': permutation_seed,
        'permutation_strata': permutation_strata is not None,
        'alpha': alpha
    }

    if config_path is not None:
        with open(config_path, 'w') as f:
            json.dump(params, f, indent=4)

    return ranking, edges_diff, nodes_diff, params