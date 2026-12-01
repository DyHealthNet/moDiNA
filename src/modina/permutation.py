"""Context-label permutation test of the differential edges (single-step maxT, Westfall & Young 1993).

The differential edge metric is not a calibrated test statistic (diff-Z, for instance, is built from multiple-testing
adjusted p-values), so it does not tell which edges differ between the contexts beyond chance. The permutation test
answers this for the data at hand: the context labels are permuted (context sizes kept, optionally only within
strata), both context networks and the edge metric are recomputed with the same settings as the observed analysis,
and the largest edge value of every permuted network is recorded. The adjusted p-value of an edge is the share of
permutations whose largest edge value reaches the observed value of the edge,

    p_perm = (1 + #{b : max_e T*_b(e) >= T(e)}) / (1 + B),

which controls the family-wise error rate over all edges. Comparing with the maximum over the network (rather than
with the edge's own permutation distribution) keeps the test valid for edges whose own distribution is degenerate,
e.g. edges of variables with very rare categories.

Assumptions: the samples are exchangeable between the contexts under the null hypothesis (use strata to permute only
within groups of samples, e.g. a confounder), and the edge metric is on a comparable scale across edges (true for
diff-Z, not for diff-LP, whose scale depends on the test type).

Building blocks (used by the Nextflow pipeline to split the permutations into jobs):
  permutation_null     largest value of every edge metric for a set of permutation numbers
  permutation_pvalues  maxT p-values of the observed edges from the null maxima
  supported_nodes      nodes with a significant node test or at least one significant edge
permutation_test combines the first two for one edge metric.
"""
import logging
import multiprocessing
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from modina.context_net_inference import compute_context_scores
from modina.diff_net_construction import compute_diff_edges
from modina.metrics import check_edge_metric, check_metric_pvalue

# Edge metrics for which the maxT comparison across edges is meaningful (comparable scale across test types)
CALIBRATED_EDGE_METRICS = frozenset({'diff-Z'})

_WORKER = {}


def _edge_values(context1, context2, meta_file, edge_metrics, settings):
    """Every edge metric of the differential network of two contexts, each indexed by (label1, label2). The context
    networks are inferred once and shared by all edge metrics."""
    s1 = compute_context_scores(context1.reset_index(drop=True), meta_file, num_workers=1, **settings['inference'])
    s2 = compute_context_scores(context2.reset_index(drop=True), meta_file, num_workers=1, **settings['inference'])
    out = {}
    for metric in edge_metrics:
        edges = compute_diff_edges(s1, s2, metric, metric_pvalue=settings['metric_pvalue'])[0]
        out[metric] = edges.set_index(['label1', 'label2'])[metric]
    return out


def _permuted_labels(labels, groups, rng):
    """Context labels permuted within each group of samples (all samples form one group without strata)."""
    out = labels.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = rng.permutation(labels[idx])
    return out


def _init_worker(state):
    _WORKER.clear()
    _WORKER.update(state)
    logging.disable(logging.WARNING)  # the context inference warns about every permuted network


def _run_permutation(i):
    w = _WORKER
    rng = np.random.default_rng([w['seed'], i])
    labels = _permuted_labels(w['labels'], w['groups'], rng)
    pooled = w['pooled']
    values = _edge_values(pooled[labels == 0], pooled[labels == 1], w['meta_file'], w['edge_metrics'], w['settings'])
    # Family = the observed edges; an edge missing in a permuted network (e.g. a chi-squared table violating
    # Cochran's rule, or fewer than n_min_valid samples) carries no difference there
    return [i] + [float(values[m].reindex(w['observed_index'][m]).fillna(0.0).max()) for m in w['edge_metrics']]


def _settings(test_type, correction, correction_scope, nan_value, n_min_valid, metric_pvalue):
    return {'inference': dict(test_type=test_type, correction=correction, correction_scope=correction_scope,
                              nan_value=nan_value, n_min_valid=n_min_valid),
            'metric_pvalue': metric_pvalue}


def _groups(strata, n):
    if strata is None:
        return np.zeros(n, dtype=int)
    strata = np.asarray(strata)
    if len(strata) != n:
        raise ValueError(f'strata must have one entry per sample ({n}), got {len(strata)}.')
    return pd.factorize(strata)[0]


def permutation_null(context1: pd.DataFrame, context2: pd.DataFrame, meta_file: pd.DataFrame,
                     edge_metrics: Sequence[str] = ('diff-Z',), permutations: Optional[Iterable[int]] = None,
                     n_permutations: Optional[int] = None, seed: int = 0, n_jobs: int = 1, strata=None,
                     test_type: str = 'nonparametric', correction: str = 'bh', correction_scope: str = 'global',
                     nan_value: Optional[float] = None, n_min_valid: int = 10, metric_pvalue: str = 'adj-P',
                     observed_edges: Optional[dict] = None) -> pd.DataFrame:
    """
    Largest value of every edge metric in permuted differential networks (the null distribution of the maxT test).

    Permutation i permutes the context labels with the generator seeded by (seed, i), so a set of permutation
    numbers can be split into chunks (e.g. jobs of a pipeline) and combined: the result equals that of one run over
    all numbers. Every permutation infers the context networks once and computes all edge_metrics from them.

    :param context1: Observed data of Context 1 (rows: samples, columns: variables).
    :param context2: Observed data of Context 2, with the same columns.
    :param meta_file: Metadata file containing a 'label' and 'type' column.
    :param edge_metrics: Edge metrics to record. Defaults to ('diff-Z',).
    :param permutations: Permutation numbers to run. Defaults to range(n_permutations).
    :param n_permutations: Number of permutations, if permutations is not given.
    :param seed: Seed of the permutations. Defaults to 0.
    :param n_jobs: Number of processes. Defaults to 1.
    :param strata: Optional group of every sample (samples of context1 first); labels are permuted only within groups.
    :param test_type, correction, correction_scope, nan_value, n_min_valid, metric_pvalue: settings of the analysis
           whose edges are tested.
    :param observed_edges: Optional {edge metric: differential edges of the observed contexts}. The maximum of a
                           permuted network is taken over the observed edges; they are computed if not given.
    :return: A DataFrame with the column 'permutation' and one column per edge metric (the largest value of that
             metric over the observed edges in the permuted network), sorted by permutation number.
    """
    edge_metrics = list(edge_metrics)
    for metric in edge_metrics:
        check_edge_metric(metric)
    check_metric_pvalue(metric_pvalue)
    if not context1.columns.equals(context2.columns):
        raise ValueError('Context a and b need to have the same structure.')
    if permutations is None:
        if n_permutations is None or n_permutations < 1:
            raise ValueError('Provide the permutation numbers or a positive n_permutations.')
        permutations = range(n_permutations)
    permutations = list(permutations)
    n1, n2 = len(context1), len(context2)
    settings = _settings(test_type, correction, correction_scope, nan_value, n_min_valid, metric_pvalue)

    if observed_edges is None:
        observed = _edge_values(context1, context2, meta_file, edge_metrics, settings)
        observed_index = {m: v.index for m, v in observed.items()}
    else:
        observed_index = {m: observed_edges[m].set_index(['label1', 'label2']).index for m in edge_metrics}

    state = dict(pooled=pd.concat([context1, context2], ignore_index=True),
                 labels=np.r_[np.zeros(n1, dtype=int), np.ones(n2, dtype=int)], groups=_groups(strata, n1 + n2),
                 seed=seed, meta_file=meta_file, edge_metrics=edge_metrics, settings=settings,
                 observed_index=observed_index)
    if n_jobs == 1:
        previous = logging.root.manager.disable
        _init_worker(state)
        try:
            rows = [_run_permutation(i) for i in permutations]
        finally:
            logging.disable(previous)
            _WORKER.clear()
    else:
        with multiprocessing.get_context().Pool(n_jobs, initializer=_init_worker, initargs=(state,)) as pool:
            rows = pool.map(_run_permutation, permutations, chunksize=max(1, len(permutations) // (n_jobs * 20)))
    return pd.DataFrame(rows, columns=['permutation'] + edge_metrics).sort_values('permutation', ignore_index=True)


def permutation_pvalues(edges_diff: pd.DataFrame, edge_metric: str, null_max, alpha: float = 0.05) -> pd.DataFrame:
    """
    Single-step maxT p-values of the differential edges: p_perm = (1 + #{null maxima >= edge value}) / (1 + B).

    :param edges_diff: Differential edges with the column edge_metric.
    :param edge_metric: Edge metric the null maxima were recorded for.
    :param null_max: Largest edge value of every permutation (B values).
    :param alpha: Family-wise error rate for the 'significant' column. Defaults to 0.05.
    :return: A copy of edges_diff with the columns 'p_perm' and 'significant' (p_perm < alpha).
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    null_max = np.sort(np.asarray(null_max, dtype=float))
    b = len(null_max)
    if b == 0:
        raise ValueError('null_max is empty.')
    values = edges_diff[edge_metric].to_numpy(dtype=float)
    # Number of permutation maxima >= each observed value, by binary search in the sorted maxima
    p_perm = (1 + b - np.searchsorted(null_max, values, side='left')) / (1 + b)
    out = edges_diff.copy()
    out['p_perm'] = p_perm
    out['significant'] = p_perm < alpha
    return out


def supported_nodes(nodes, edges_diff: Optional[pd.DataFrame] = None, nodes_diff: Optional[pd.DataFrame] = None,
                    alpha: float = 0.05) -> pd.Series:
    """
    Whether each node is supported beyond chance: its own between-context test is significant (adjusted p < alpha,
    'adj-P' of the STC node metrics) or it has at least one edge that is significant in the permutation test
    ('significant' column of the differential edges).

    :param nodes: Nodes to classify.
    :param edges_diff: Differential edges with the 'significant' column (optional).
    :param nodes_diff: STC node metrics with the 'adj-P' column (optional).
    :param alpha: Significance level of the node tests. Defaults to 0.05.
    :return: A boolean Series indexed by node.
    """
    supported = set()
    if edges_diff is not None and 'significant' in edges_diff.columns:
        sig = edges_diff[edges_diff['significant'].astype(bool)]
        supported |= set(sig['label1']) | set(sig['label2'])
    if nodes_diff is not None and 'adj-P' in nodes_diff.columns:
        supported |= set(nodes_diff.index[nodes_diff['adj-P'] < alpha])
    nodes = list(nodes)
    return pd.Series([n in supported for n in nodes], index=nodes, name='supported')


def permutation_test(context1: pd.DataFrame, context2: pd.DataFrame, meta_file: pd.DataFrame,
                     edge_metric: str = 'diff-Z', n_permutations: int = 1000, alpha: float = 0.05,
                     seed: Optional[int] = None, n_jobs: int = 1, strata=None,
                     test_type: str = 'nonparametric', correction: str = 'bh', correction_scope: str = 'global',
                     nan_value: Optional[float] = None, n_min_valid: int = 10, metric_pvalue: str = 'adj-P',
                     observed_edges: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Permutation test of the differential edges with single-step maxT adjustment (family-wise error rate).

    The inference settings (test_type, correction, correction_scope, nan_value, n_min_valid, metric_pvalue) must
    be those of the analysis whose edges are tested, as both context networks are recomputed for every permutation.

    :param context1: Observed data of Context 1 (rows: samples, columns: variables).
    :param context2: Observed data of Context 2, with the same columns.
    :param meta_file: Metadata file containing a 'label' and 'type' column.
    :param edge_metric: Edge metric to test. Defaults to 'diff-Z' (other metrics trigger a warning, see the module
                        docstring).
    :param n_permutations: Number of permutations B. The smallest attainable p-value is 1 / (B + 1). Defaults to 1000.
    :param alpha: Family-wise error rate for the 'significant' column. Defaults to 0.05.
    :param seed: Seed of the permutations. Permutation i uses the generator seeded with (seed, i), so the result
                 does not depend on n_jobs. If None, a random seed is drawn and stored in the result's attrs.
    :param n_jobs: Number of processes. Defaults to 1.
    :param strata: Optional group of every sample (array-like of length len(context1) + len(context2), samples of
                   context1 first). Labels are then permuted only within each group, keeping the context sizes
                   per group, e.g. to respect a confounder. Defaults to None (one group).
    :param test_type: Test type of the context network inference. Defaults to 'nonparametric'.
    :param correction: Multiple-testing correction of the context networks. Defaults to 'bh'.
    :param correction_scope: Scope of that correction ('global' or 'local'). Defaults to 'global'.
    :param nan_value: Missing-value code of the context data. Defaults to None.
    :param n_min_valid: Minimum number of samples per pairwise test. Defaults to 10.
    :param metric_pvalue: P-value the edge metric is computed from ('adj-P' or 'raw-P'). Defaults to 'adj-P'.
    :param observed_edges: Optional differential edges of the observed contexts (as returned by compute_diff_edges
                           with the same settings), to avoid computing them again. Defaults to None.
    :return: A DataFrame with the columns 'label1', 'label2', edge_metric, 'p_perm' and 'significant'
             (p_perm < alpha), one row per observed edge. attrs holds 'null_max' (list of the largest edge value of
             every permutation), 'n_permutations', 'seed' and 'alpha'.
    """
    check_edge_metric(edge_metric)
    check_metric_pvalue(metric_pvalue)
    if not isinstance(n_permutations, (int, np.integer)) or n_permutations < 1:
        raise ValueError(f"n_permutations must be a positive integer, got {n_permutations!r}.")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    if not context1.columns.equals(context2.columns):
        raise ValueError('Context a and b need to have the same structure.')
    if edge_metric not in CALIBRATED_EDGE_METRICS:
        logging.warning(f"The maxT permutation test compares every edge with the largest edge of each permuted "
                        f"network, which assumes edge values on a comparable scale. '{edge_metric}' is not on a "
                        f"comparable scale across test types; consider 'diff-Z'.")
    _groups(strata, len(context1) + len(context2))  # validate before the (expensive) permutations
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2 ** 63))

    settings = dict(test_type=test_type, correction=correction, correction_scope=correction_scope,
                    nan_value=nan_value, n_min_valid=n_min_valid, metric_pvalue=metric_pvalue)
    if observed_edges is None:
        observed_edges = _edge_values(context1, context2, meta_file, [edge_metric],
                                      _settings(**settings))[edge_metric].reset_index()
    observed_edges = observed_edges[['label1', 'label2', edge_metric]].reset_index(drop=True)

    logging.info(f'Permutation test of {len(observed_edges)} edges ({edge_metric}): {n_permutations} permutations, '
                 f'{n_jobs} job(s), seed {seed}.')
    null = permutation_null(context1, context2, meta_file, edge_metrics=[edge_metric], n_permutations=n_permutations,
                            seed=seed, n_jobs=n_jobs, strata=strata, observed_edges={edge_metric: observed_edges},
                            **settings)
    null_max = null[edge_metric].to_numpy()
    result = permutation_pvalues(observed_edges, edge_metric, null_max, alpha=alpha)
    # a list, not an array: pandas compares attrs when combining frames, which fails for arrays
    result.attrs.update(null_max=null_max.tolist(), n_permutations=n_permutations, seed=seed, alpha=alpha)
    logging.info(f'{int(result["significant"].sum())} of {len(result)} edges significant (FWER < {alpha}).')
    return result
