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
"""
import logging
import multiprocessing
from typing import Optional

import numpy as np
import pandas as pd

from modina.context_net_inference import compute_context_scores
from modina.diff_net_construction import compute_diff_edges
from modina.metrics import check_edge_metric, check_metric_pvalue

# Edge metric for which the maxT comparison across edges is meaningful (comparable scale across test types)
CALIBRATED_EDGE_METRICS = frozenset({'diff-Z'})

_WORKER = {}


def _edge_values(context1, context2, meta_file, edge_metric, settings):
    """Edge metric of the differential network of two contexts, indexed by (label1, label2)."""
    s1 = compute_context_scores(context1.reset_index(drop=True), meta_file, num_workers=1, **settings['inference'])
    s2 = compute_context_scores(context2.reset_index(drop=True), meta_file, num_workers=1, **settings['inference'])
    edges = compute_diff_edges(s1, s2, edge_metric, metric_pvalue=settings['metric_pvalue'])[0]
    return edges.set_index(['label1', 'label2'])[edge_metric]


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
    values = _edge_values(pooled[labels == 0], pooled[labels == 1], w['meta_file'], w['edge_metric'], w['settings'])
    # Family = the observed edges; an edge missing in a permuted network (e.g. a chi-squared table violating
    # Cochran's rule, or fewer than n_min_valid samples) carries no difference there
    return float(values.reindex(w['observed_index']).fillna(0.0).max())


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
    n1, n2 = len(context1), len(context2)
    if strata is None:
        groups = np.zeros(n1 + n2, dtype=int)
    else:
        strata = np.asarray(strata)
        if len(strata) != n1 + n2:
            raise ValueError(f'strata must have one entry per sample ({n1 + n2}), got {len(strata)}.')
        groups = pd.factorize(strata)[0]
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2 ** 63))

    settings = {'inference': dict(test_type=test_type, correction=correction, correction_scope=correction_scope,
                                  nan_value=nan_value, n_min_valid=n_min_valid),
                'metric_pvalue': metric_pvalue}
    if observed_edges is None:
        observed = _edge_values(context1, context2, meta_file, edge_metric, settings)
    else:
        observed = observed_edges.set_index(['label1', 'label2'])[edge_metric]

    state = dict(pooled=pd.concat([context1, context2], ignore_index=True),
                 labels=np.r_[np.zeros(n1, dtype=int), np.ones(n2, dtype=int)], groups=groups, seed=seed,
                 meta_file=meta_file, edge_metric=edge_metric, settings=settings, observed_index=observed.index)
    logging.info(f'Permutation test of {len(observed)} edges ({edge_metric}): {n_permutations} permutations, '
                 f'{n_jobs} job(s), seed {seed}.')
    if n_jobs == 1:
        previous = logging.root.manager.disable
        _init_worker(state)
        try:
            null_max = np.array([_run_permutation(i) for i in range(n_permutations)])
        finally:
            logging.disable(previous)
            _WORKER.clear()
    else:
        with multiprocessing.get_context().Pool(n_jobs, initializer=_init_worker, initargs=(state,)) as pool:
            null_max = np.array(pool.map(_run_permutation, range(n_permutations),
                                         chunksize=max(1, n_permutations // (n_jobs * 20))))

    # Number of permutation maxima >= each observed value, by binary search in the sorted maxima
    values = observed.to_numpy(dtype=float)
    n_at_least = n_permutations - np.searchsorted(np.sort(null_max), values, side='left')
    p_perm = (1 + n_at_least) / (1 + n_permutations)
    result = observed.reset_index().assign(p_perm=p_perm, significant=p_perm < alpha)
    # a list, not an array: pandas compares attrs when combining frames, which fails for arrays
    result.attrs.update(null_max=null_max.tolist(), n_permutations=n_permutations, seed=seed, alpha=alpha)
    logging.info(f'{int(result["significant"].sum())} of {len(result)} edges significant (FWER < {alpha}).')
    return result
