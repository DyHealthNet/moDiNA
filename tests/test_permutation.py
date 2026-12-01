"""Context-label permutation test of the differential edges (modina.permutation, single-step maxT)."""

import numpy as np
import pandas as pd
import pytest

import modina
from modina.diff_net_construction import compute_diff_edges
from modina.permutation import _permuted_labels, permutation_null, permutation_pvalues, permutation_test, supported_nodes

NAN = -99.0
SETTINGS = dict(test_type='nonparametric', nan_value=NAN)


def _contexts(n=60, seed=0, planted=True):
    """Two contexts of 5 continuous and 2 binary variables. With planted=True, c0 and c1 are strongly correlated in
    context 2 only, and b0 is shifted; otherwise both contexts come from the same distribution."""
    rng = np.random.default_rng(seed)

    def ctx(change):
        d = {f'c{i}': rng.normal(size=n) for i in range(5)}
        if change:
            d['c1'] = 0.95 * d['c0'] + 0.3 * rng.normal(size=n)
        d['b0'] = (rng.random(n) < (0.8 if change else 0.4)).astype(float)
        d['b1'] = (rng.random(n) < 0.5).astype(float)
        return pd.DataFrame(d)

    c1, c2 = ctx(False), ctx(planted)
    meta = pd.DataFrame({'label': c1.columns, 'type': ['continuous'] * 5 + ['binary'] * 2})
    return c1, c2, meta


@pytest.fixture(scope='module')
def planted():
    c1, c2, meta = _contexts()
    return c1, c2, meta, permutation_test(c1, c2, meta, n_permutations=49, seed=1, **SETTINGS)


def test_observed_values_match_compute_diff_edges(planted):
    c1, c2, meta, result = planted
    s1 = modina.compute_context_scores(c1, meta, **SETTINGS)
    s2 = modina.compute_context_scores(c2, meta, **SETTINGS)
    expected = compute_diff_edges(s1, s2, 'diff-Z')[0]
    assert np.allclose(result['diff-Z'].to_numpy(), expected['diff-Z'].to_numpy())
    assert list(result.columns) == ['label1', 'label2', 'diff-Z', 'p_perm', 'significant']


def test_p_values_are_maxt_adjusted(planted):
    _, _, _, result = planted
    b = result.attrs['n_permutations']
    null_max = np.asarray(result.attrs['null_max'])
    assert len(null_max) == b
    # (1 + number of permutation maxima >= the observed value) / (B + 1)
    expected = [(1 + (null_max >= v).sum()) / (b + 1) for v in result['diff-Z']]
    assert np.allclose(result['p_perm'], expected)
    # larger edge values never get a larger p-value
    ordered = result.sort_values('diff-Z')
    assert (np.diff(ordered['p_perm'].to_numpy()) <= 1e-12).all()
    assert (result['significant'] == (result['p_perm'] < result.attrs['alpha'])).all()


def test_planted_association_change_is_significant(planted):
    _, _, _, result = planted
    top = result.sort_values('diff-Z', ascending=False).iloc[0]
    assert {top['label1'], top['label2']} == {'c0', 'c1'}
    assert top['p_perm'] == pytest.approx(1 / 50)
    assert top['significant']


def test_reproducible_and_independent_of_n_jobs(planted):
    c1, c2, meta, result = planted
    again = permutation_test(c1, c2, meta, n_permutations=49, seed=1, n_jobs=2, **SETTINGS)
    assert np.array_equal(result.attrs['null_max'], again.attrs['null_max'])
    other = permutation_test(c1, c2, meta, n_permutations=49, seed=2, **SETTINGS)
    assert not np.array_equal(result.attrs['null_max'], other.attrs['null_max'])


def test_random_seed_is_recorded():
    c1, c2, meta = _contexts(n=30)
    result = permutation_test(c1, c2, meta, n_permutations=5, **SETTINGS)
    again = permutation_test(c1, c2, meta, n_permutations=5, seed=result.attrs['seed'], **SETTINGS)
    assert np.array_equal(result.attrs['null_max'], again.attrs['null_max'])


def test_permuted_labels_respect_strata():
    labels = np.r_[np.zeros(6, dtype=int), np.ones(4, dtype=int)]
    groups = np.array([0, 0, 0, 0, 1, 1, 0, 1, 1, 1])
    rng = np.random.default_rng(0)
    for _ in range(20):
        out = _permuted_labels(labels, groups, rng)
        for g in (0, 1):
            assert np.bincount(out[groups == g], minlength=2).tolist() == \
                   np.bincount(labels[groups == g], minlength=2).tolist()


def test_invalid_arguments_raise():
    c1, c2, meta = _contexts(n=30)
    with pytest.raises(ValueError, match='n_permutations'):
        permutation_test(c1, c2, meta, n_permutations=0, **SETTINGS)
    with pytest.raises(ValueError, match='alpha'):
        permutation_test(c1, c2, meta, n_permutations=5, alpha=1.5, **SETTINGS)
    with pytest.raises(ValueError, match='strata'):
        permutation_test(c1, c2, meta, n_permutations=5, strata=[0, 1], **SETTINGS)


def test_other_edge_metrics_warn(caplog):
    c1, c2, meta = _contexts(n=30)
    with caplog.at_level('WARNING'):
        permutation_test(c1, c2, meta, edge_metric='diff-LP', n_permutations=3, seed=0, **SETTINGS)
    assert 'comparable scale' in caplog.text


# ---------------------------------------------------------------------------------------- diffnet_analysis

def test_diffnet_analysis_adds_permutation_columns():
    c1, c2, meta = _contexts()
    ranking, edges, nodes, config = modina.diffnet_analysis(
        c1, c2, meta, edge_metric='diff-Z', node_metric='STC-LPxVE', ranking_alg='MaxMinRank', nan_value=NAN,
        n_permutations=39, permutation_seed=3)  # smallest attainable p-value 1/40 < alpha
    assert {'p_perm', 'significant'} <= set(edges.columns)
    assert len(edges.attrs['null_max']) == 39
    assert config['n_permutations'] == 39 and config['permutation_seed'] == 3
    # supported: own node test significant, or an edge significant in the permutation test
    sig_edges = edges[edges['significant']]
    endpoints = set(sig_edges['label1']) | set(sig_edges['label2'])
    expected = ranking['node'].isin(endpoints | set(nodes.index[nodes['adj-P'] < config['alpha']]))
    assert (ranking['supported'] == expected).all()
    assert ranking.set_index('node').loc[['c0', 'c1'], 'supported'].all()


def test_diffnet_analysis_permutation_filter_keeps_significant_edges():
    c1, c2, meta = _contexts()
    _, edges, _, config = modina.diffnet_analysis(
        c1, c2, meta, edge_metric='diff-Z', node_metric='STC-LPxVE', ranking_alg='MaxMinRank', nan_value=NAN,
        n_permutations=39, permutation_seed=3, filter_target='differential', filter_method='permutation')
    assert len(edges) >= 1 and edges['significant'].all()
    assert config['filter_param'] == config['alpha']


def test_diffnet_analysis_without_significant_edges_ranks_by_node_metric():
    # same distribution in both contexts: typically no significant edge; the filtered ranking then equals the
    # ranking by the node metric alone
    c1, c2, meta = _contexts(planted=False, seed=4)
    ranking, edges, nodes, _ = modina.diffnet_analysis(
        c1, c2, meta, edge_metric='diff-Z', node_metric='STC-LPxVE', ranking_alg='MaxMinRank', nan_value=NAN,
        n_permutations=19, permutation_seed=5, filter_target='differential', filter_method='permutation')
    if len(edges) == 0:
        by_node = nodes['STC-LPxVE'].rank(ascending=False, method='min')
        assert (ranking.set_index('node')['rank'] == by_node.reindex(ranking['node']).to_numpy()).all()


def test_diffnet_analysis_rejects_invalid_permutation_settings():
    c1, c2, meta = _contexts(n=30)
    with pytest.raises(ValueError, match='context-specific'):
        modina.diffnet_analysis(c1, c2, meta, edge_metric='diff-Z', node_metric='STC-P', nan_value=NAN,
                                n_permutations=5, filter_target='context-specific', filter_method='density',
                                filter_param=0.5, filter_metric='raw-P', filter_rule='union')
    with pytest.raises(ValueError, match="'permutation' requires"):
        modina.diffnet_analysis(c1, c2, meta, edge_metric='diff-Z', node_metric='STC-P', nan_value=NAN,
                                filter_target='differential', filter_method='permutation')
    with pytest.raises(ValueError, match="'edge_metric'"):
        modina.diffnet_analysis(c1, c2, meta, node_metric='STC-P', ranking_alg='nodeRank', nan_value=NAN,
                                n_permutations=5)


def test_filter_differential_permutation_requires_p_perm():
    edges = pd.DataFrame({'label1': ['a'], 'label2': ['b'], 'test_type': ['pearson'], 'diff-Z': [1.0]})
    with pytest.raises(ValueError, match='p_perm'):
        modina.filter_differential(edges, 'diff-Z', filter_method='permutation', filter_param=0.05)


# ---------------------------------------------------------------------------------------- building blocks

def test_permutation_null_chunks_combine_to_one_run():
    # the pipeline splits the permutations into jobs: chunks of permutation numbers give the same maxima
    c1, c2, meta = _contexts(n=40)
    whole = permutation_null(c1, c2, meta, n_permutations=8, seed=7, **SETTINGS)
    parts = pd.concat([permutation_null(c1, c2, meta, permutations=range(0, 3), seed=7, **SETTINGS),
                       permutation_null(c1, c2, meta, permutations=range(3, 8), seed=7, **SETTINGS)],
                      ignore_index=True)
    pd.testing.assert_frame_equal(whole, parts)


def test_permutation_null_records_every_edge_metric():
    c1, c2, meta = _contexts(n=40)
    both = permutation_null(c1, c2, meta, edge_metrics=['diff-Z', 'diff-LP'], n_permutations=4, seed=7, **SETTINGS)
    single = permutation_null(c1, c2, meta, edge_metrics=['diff-Z'], n_permutations=4, seed=7, **SETTINGS)
    assert list(both.columns) == ['permutation', 'diff-Z', 'diff-LP']
    assert np.allclose(both['diff-Z'], single['diff-Z'])


def test_permutation_pvalues_formula():
    edges = pd.DataFrame({'label1': list('abc'), 'label2': list('bcd'), 'diff-Z': [3.0, 1.0, 0.1]})
    out = permutation_pvalues(edges, 'diff-Z', null_max=[0.5, 1.0, 2.0, 4.0], alpha=0.5)
    # 3.0: one maximum >= -> 2/5; 1.0: three -> 4/5; 0.1: four -> 5/5
    assert np.allclose(out['p_perm'], [2 / 5, 4 / 5, 1.0])
    assert out['significant'].tolist() == [True, False, False]


def test_supported_nodes():
    edges = pd.DataFrame({'label1': ['a', 'b'], 'label2': ['c', 'd'], 'significant': [True, False]})
    nodes = pd.DataFrame({'adj-P': [0.01, 0.5, 0.5, 0.5, 0.2]}, index=list('bacde'))
    s = supported_nodes(list('abcde'), edges_diff=edges, nodes_diff=nodes, alpha=0.05)
    assert s.to_dict() == {'a': True, 'b': True, 'c': True, 'd': False, 'e': False}
