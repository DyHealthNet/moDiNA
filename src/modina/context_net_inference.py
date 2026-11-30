# Adapted from https://github.com/DyHealthNet/DHN-backend.git

from modina.statistics_utils import _df_to_numpy, _separate_types, add_pval_transforms, fdr_correction, check_correction_scope

import os
import numpy as np
import pandas as pd
import napypi as napy
import logging
from typing import Optional, Tuple

# Single effect size kept per statistical test (napypi output key).
# Cohen's d for ttest is later converted to a point-biserial r (see below).
TEST_EFFECT_SIZES = {
    'pearson':  'r',
    'spearman': 'rho',
    'mwu':      'rb',        # rank-biserial correlation
    'ttest':    'cohens_d',  # transformed to r downstream
    'chi2':     'cramers_v',
    'anova':    'np2',
    'kruskal':  'eta2',
}


def calculate_association_scores(ord_data, nom_data, cont_data, bi_data, test_type='nonparametric', num_workers=1, nan_value=-89.0, correction='bh', n_min_valid=10, correction_scope='global') -> pd.DataFrame:
    check_correction_scope(correction_scope)
    cont_data = cont_data.copy()
    if not cont_data.select_dtypes(include=[np.number]).shape[1] == cont_data.shape[1]:
        raise ValueError('Continuous data contains non-numeric columns.')

    # Remap categories to start at 0 and be consecutive integers
    nom_data = _order_categories(nom_data, nan_value=nan_value)
    bi_data = _order_categories(bi_data, nan_value=nan_value)
    ord_data = _order_categories(ord_data, nan_value=nan_value)

    cont_nom_results = napy_nom_cont(cont_data, nom_data, test=test_type, num_workers=num_workers, nan_value=nan_value)
    logging.info("Finished continuous-nominal score calculation.")
    
    cont_ord_results = napy_ord_cont(cont_data, ord_data, num_workers=num_workers, nan_value=nan_value)
    logging.info("Finished continuous-ordinal score calculation.")

    bi_cont_results = napy_bi_cont(cont_data, bi_data, test=test_type, num_workers=num_workers, nan_value=nan_value)
    logging.info("Finished continuous-binary score calculation.")

    bi_nom_results = napy_bi_nom(nom_data, bi_data, num_workers=num_workers, nan_value=nan_value)
    logging.info("Finished binary-nominal score calculation.")

    cont_cont_results = napy_cont_cont(cont_data, test=test_type, num_workers=num_workers, nan_value=nan_value)
    logging.info("Finished continuous-continuous score calculation")

    bi_ord_results = napy_bi_ord(ord_data, bi_data, num_workers=num_workers, nan_value=nan_value)
    logging.info("Finished binary-ordinal score calculation.")

    ord_nom_results = napy_ord_nom(ord_data, nom_data, num_workers=num_workers, nan_value=nan_value)
    logging.info("Finished ordinal-nominal score calculation.")

    scores = _combine_tests(cont_nom_results, cont_ord_results, bi_cont_results, bi_nom_results,
                            cont_cont_results, bi_ord_results, ord_nom_results)
    logging.info("Finished combining scores from different tests.")

    # Take the unadjusted p-value and the corresponding effect size for each association.
    # napy corrects for multiple testing per test-call; instead we select the raw p-value here
    # and apply a single FDR correction across all edges together (see below).
    column_names = scores.iloc[:, 2:].columns

    p_unadj = '_p_unadjusted'
    p_columns = [column for column in column_names if p_unadj in column]
    e_columns = [column for column in column_names if '_e_' in column]
    n_columns = [column for column in column_names if column.endswith('_n')]

    scores_final = scores[['label1', 'label2']].copy()

    # Pre-compute per p-column: test name and the matching e- and n-column
    p_col_to_test = {col: col.split('_')[0] for col in p_columns}
    p_col_to_e    = {col: next(ec for ec in e_columns if col.split('_')[0] in ec)
                     for col in p_columns}
    p_col_to_n    = {col: f"{col.split('_')[0]}_n" for col in p_columns}
    assert all(nc in n_columns for nc in p_col_to_n.values()), "Missing 'n' column for a test."

    # (n_rows × n_p_cols) matrix; argmax along axis-1 gives the first non-NaN index
    p_mat     = scores[p_columns].to_numpy(dtype=float)
    valid     = ~np.isnan(p_mat)
    first_idx = valid.argmax(axis=1)
    has_valid = valid.any(axis=1)

    row_range = np.arange(len(scores))
    raw_p     = np.where(has_valid, p_mat[row_range, first_idx], np.nan)

    p_cols_arr     = np.array(p_columns)
    selected_p_col = p_cols_arr[first_idx]
    test_names     = np.where(has_valid,
                               [p_col_to_test[c] for c in selected_p_col],
                               None)

    # Extract e-values: one pass per unique e-column (typically 2–4 distinct values)
    raw_e          = np.full(len(scores), np.nan)
    selected_e_col = np.array([p_col_to_e[c] for c in selected_p_col])
    for e_col in np.unique(selected_e_col):
        mask = (selected_e_col == e_col) & has_valid
        raw_e[mask] = scores[e_col].to_numpy(dtype=float)[mask]

    # Same for the per-pair sample count after pairwise missing-value removal
    raw_n          = np.full(len(scores), np.nan)
    selected_n_col = np.array([p_col_to_n[c] for c in selected_p_col])
    for n_col in np.unique(selected_n_col):
        mask = (selected_n_col == n_col) & has_valid
        raw_n[mask] = scores[n_col].to_numpy(dtype=float)[mask]

    scores_final['raw-P']     = raw_p
    scores_final['raw-E']     = raw_e
    scores_final['test_type'] = test_names
    scores_final['n']         = raw_n

    scores_final = scores_final.drop_duplicates(subset=['label1', 'label2', 'test_type'], keep='first')
    logging.info("Finished selecting raw p-values and effect sizes for each association.")

    # Pairs tested on fewer than n_min_valid samples are treated as untested: their raw-P is set
    # to NaN *before* the FDR correction so they are not part of the correction family, and
    # compute_context_scores then drops them (reason 'low_n'). The differential step's
    # reconciliation removes them from the other context as well.
    low_n = (scores_final['n'] < n_min_valid).to_numpy() & scores_final['raw-P'].notna().to_numpy()
    scores_final['low_n'] = low_n
    scores_final.loc[low_n, 'raw-P'] = np.nan
    if low_n.any():
        logging.warning(f"{int(low_n.sum())} pair(s) were tested on fewer than n_min_valid={n_min_valid} "
                        f"samples and will be excluded.")

    # Multiple-testing correction, rather than napy's per-test-call correction. Applied on the
    # deduplicated edges so each association is counted exactly once. Untested pairs stay NaN and
    # are excluded; dummy associations (added later with p=1.0) are likewise not part of the family.
    #   'global': all edges (all test types) pooled into one FDR family.
    #   'local':  one FDR family per statistical test type (pearson, spearman, ttest, mwu, chi2,
    #             anova, kruskal), so that e.g. the many Pearson tests between continuous variables
    #             do not dominate the correction of the (far fewer) tests of other types.
    #             Untested pairs (test_type None) have NaN p-values and are excluded anyway.
    # 'raw-P' keeps the unadjusted p-value; the adjusted one is stored next to it as 'adj-P'.
    if correction_scope == 'local':
        test_groups = scores_final['test_type'].fillna('untested').to_numpy()
    else:
        test_groups = None
    adj_p = fdr_correction(scores_final['raw-P'].to_numpy(), method=correction, groups=test_groups)
    scores_final.insert(scores_final.columns.get_loc('raw-P') + 1, 'adj-P', adj_p)
    logging.info(f"Finished multiple-testing correction across edges (scope: {correction_scope}).")

    return scores_final


def compute_context_scores(context_data: pd.DataFrame, meta_file: pd.DataFrame,
                           test_type: str = 'nonparametric',
                           correction: str = 'bh', num_workers: int = 1,
                           path: Optional[str] = None, nan_value: Optional[float] = None,
                           name: str = 'context1', n_min_valid: int = 10,
                           correction_scope: str = 'global') -> pd.DataFrame:
    """
    Compute association scores for a given context.

    :param context_data: Raw context data (rows: samples, columns: variables).
    :param meta_file: Metadata file containing a 'label' and 'type' column to specify the data type of each variable.
    :param test_type: Type of tests to use for network inference. Defaults to 'nonparametric'.
    :param correction: Correction method for multiple testing. Defaults to 'bh'.
    :param num_workers: Number of workers for parallel processing. Defaults to 1.
    :param path: Optional path to save the computed scores as a CSV file. Defaults to None.
    :param nan_value: Numerical value used for NaN values in the context data. If None, an error will be raised if such values are present. Defaults to None.
    :param name: Name of the context. Used for saving files. Defaults to 'context'.
    :param n_min_valid: Minimum number of samples (after pairwise removal of missing values) a pairwise test must be based on. Pairs below this are excluded from this context's network (and, during differential analysis, from the other context's as well). Defaults to 10.
    :param correction_scope: Scope of the multiple-testing correction. 'global' pools all edges into one correction family; 'local' corrects separately within each statistical test type (e.g. Pearson, Spearman, t-test, Mann-Whitney U, chi-squared, Kruskal-Wallis). Defaults to 'global'.
    :return: A pd.DataFrame containing the computed association scores, with the unadjusted p-value ('raw-P'), the multiple-testing adjusted p-value ('adj-P'), the effect size ('raw-E'), the test used ('test_type') and the number of samples tested ('n') per edge.
    """
    check_correction_scope(correction_scope)
    # Check nan values and input format
    context, nan_value = _check_input_data(context=context_data, meta_file=meta_file, nan_value=nan_value)

    # Separate the data into categorical and continuous data
    ord, nom, cont, bi = _separate_types(context, meta_file)

    # Flag and drop categorical (or continuous) variables that have only one observed category
    # in this context; they carry no real signal and would otherwise force every downstream
    # association to be reported as a spurious "perfect non-association" (p=1.0, e=0.0).
    ord, nom, bi, cont, flagged_vars = _drop_single_category_variables(ord=ord, nom=nom, bi=bi, cont=cont, nan_value=nan_value)

    # Calculate scores
    scores = calculate_association_scores(ord_data=ord, nom_data=nom, cont_data=cont, bi_data=bi,
                                          test_type=test_type, num_workers=num_workers, nan_value=nan_value,
                                          correction=correction, n_min_valid=n_min_valid,
                                          correction_scope=correction_scope)

    # Convert Cohen's d -> point-biserial r for ttest edges, using the binary group sizes of each
    # specific pair after pairwise removal of missing values (the samples the t-test actually
    # used). Counting groups over the whole binary column instead would bias r whenever the
    # continuous partner's missingness differs between the two groups.
    # label1 is the binary variable at this point (before the min/max label sort below).
    ttest_mask = (scores['test_type'] == 'ttest').to_numpy()
    if test_type == 'parametric' and ttest_mask.any():
        n_g1, n_g2 = _pairwise_group_sizes(bi, cont, nan_value)
        bi_idx = pd.Index(bi.columns).get_indexer(scores.loc[ttest_mask, 'label1'])
        cont_idx = pd.Index(cont.columns).get_indexer(scores.loc[ttest_mask, 'label2'])
        assert (bi_idx >= 0).all() and (cont_idx >= 0).all(), "ttest rows must be (binary, continuous) pairs."
        n1 = n_g1[bi_idx, cont_idx]
        n2 = n_g2[bi_idx, cont_idx]
        d = scores.loc[ttest_mask, 'raw-E'].to_numpy(dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            correction_factor = (n1 + n2) ** 2 / (n1 * n2)
            r = d / np.sqrt(d ** 2 + correction_factor)
        # An empty group leaves r undefined -> NaN, so the pair is dropped below
        scores.loc[ttest_mask, 'raw-E'] = np.where((n1 > 0) & (n2 > 0), r, np.nan)

    # Sort
    l1 = scores[['label1', 'label2']].min(axis=1)
    l2 = scores[['label1', 'label2']].max(axis=1)
    scores['label1'] = l1
    scores['label2'] = l2
    
    scores = scores.sort_values(by=['label1', 'label2', 'test_type']).reset_index(drop=True)
    
    logging.info("Finished calculating association scores and sorting.")

    # Drop rows where NApy could not compute the test at all (raw-P NaN) or returned a NaN
    # effect size for it (raw-E NaN) -- e.g. insufficient non-missing overlap for that specific
    # pair, or a degenerate group split (near-empty category) that blows up the effect-size
    # formula even though a (meaningless) p-value still came out. These are NOT genuinely tested
    # "no association" results, so they are dropped from this context's network entirely rather
    # than filled with sentinel p=1.0/e=0.0 -- which would make them indistinguishable from a
    # real weak/null association downstream. 'test_type' is only ever missing when raw-P is NaN
    # (both driven by the same has_valid check in calculate_association_scores), so any row that
    # survives this drop already has a real, non-null test_type -- no fallback assignment needed.
    # Pairs tested on fewer than n_min_valid samples (raw-P already set to NaN in
    # calculate_association_scores) are dropped the same way, with reason 'low_n'.
    scores_na_mask = scores['raw-P'].isna() | scores['raw-E'].isna()
    scores_na = scores.loc[scores_na_mask, ['label1', 'label2', 'test_type', 'n']].copy()
    scores_na['reason'] = np.where(scores.loc[scores_na_mask, 'low_n'], 'low_n', 'napy_nan')
    scores = scores.loc[~scores_na_mask].drop(columns='low_n').reset_index(drop=True)

    n_low = int((scores_na['reason'] == 'low_n').sum())
    logging.info(f"Dropped {len(scores_na) - n_low} pair(s) where NApy could not compute a valid test result "
                 f"and {n_low} pair(s) tested on fewer than n_min_valid={n_min_valid} samples.")

    # Precompute p-value transforms of the adjusted p-value (log-P = -log10(adj-P), inv-P = 1 - adj-P)
    # for inspection. Safe now that every remaining row has a real 'raw-P' (and thus 'adj-P').
    scores = add_pval_transforms(scores)

    # Attach both diagnostics to the returned DataFrame so same-process callers (e.g. the
    # Nextflow pipeline's context_network_inference.py, which writes its own output files under
    # --output_prefix rather than using the 'path' argument below) can access them without
    # needing a second, separate computation. scores_na is stored as plain records (not a
    # DataFrame) -- pandas compares '.attrs' dicts for equality in some internal operations
    # (e.g. concat/merge via __finalize__), and a DataFrame value there raises "truth value of a
    # DataFrame is ambiguous" the moment two such attrs dicts are compared.
    scores.attrs['flagged_variables'] = flagged_vars
    scores.attrs['scores_na'] = scores_na.to_dict('records')

    # Save scores
    if path is not None:
        file = os.path.join(path, f"{name}_scores.csv")
        scores.to_csv(file, index=False)

        # Save the variables flagged (and excluded) in this context, and the specific pairs
        # dropped because NApy returned a NaN raw-P/raw-E for them (see above) -- both already
        # excluded from 'scores' entirely, not filled with sentinel values. Always written (even
        # if empty), so consumers don't need to special-case a missing file. The
        # differential-network step reconciles both kinds of gaps against the other context (see
        # statistics_utils.reconcile_flagged_variables).
        flagged_file = os.path.join(path, f"{name}_flagged_variables.csv")
        pd.DataFrame({'label': flagged_vars}).to_csv(flagged_file, index=False)

        scores_na_file = os.path.join(path, f"{name}_scores_na.csv")
        scores_na.to_csv(scores_na_file, index=False)

    return scores


def napy_bi_nom(nom_phenotypes: pd.DataFrame, bi_phenotypes: pd.DataFrame, num_workers=8, nan_value=-89.0):
    # Combine nominal and binary phenotypes for chi-squared test
    discrete_phenotypes = pd.concat([nom_phenotypes, bi_phenotypes], axis=1)
    discrete_phenotypes, cols = _df_to_numpy(discrete_phenotypes)
    if discrete_phenotypes.shape[1] < 2:
        return [None]

    output = napy.chi_squared(discrete_phenotypes, axis=1, threads=num_workers, nan_value=nan_value, use_numba=False,
                              return_types=['p_unadjusted', TEST_EFFECT_SIZES['chi2'], 'n'], cochran_filter=True)
    results = _napy_formatting(output, [cols], 'chi2')
    assert results is not None, "Results should not be None here."

    return [results]


def napy_nom_cont(cont_phenotypes: pd.DataFrame, nom_phenotypes: pd.DataFrame, test: str='nonparametric', num_workers=8, nan_value=-89.0):
    if nom_phenotypes.shape[1] < 1 or cont_phenotypes.shape[1] < 1:
        return [None]

    cont_phenotypes, cont_cols = _df_to_numpy(cont_phenotypes)
    nom_phenotypes, nom_cols = _df_to_numpy(nom_phenotypes)

    result = None
    done_test = None

    if test == 'parametric':
        result = napy.anova(cat_data=nom_phenotypes, cont_data=cont_phenotypes, axis=1,
                                      threads=num_workers, nan_value=nan_value,
                                      return_types=['p_unadjusted', TEST_EFFECT_SIZES['anova'], 'n'])
        done_test = "anova"

    elif test == 'nonparametric':
        result = napy.kruskal_wallis(cat_data=nom_phenotypes, cont_data=cont_phenotypes, axis=1,
                                               threads=num_workers, nan_value=nan_value,
                                               return_types=['p_unadjusted', TEST_EFFECT_SIZES['kruskal'], 'n'])
        done_test = "kruskal"

    else:
        raise ValueError(f"Invalid test type '{test}'. Specify 'parametric' or 'nonparametric' for nominal-continuous association testing.")

    return [_napy_formatting(result, [nom_cols, cont_cols], done_test)]


def napy_ord_nom(ord_phenotypes: pd.DataFrame, nom_phenotypes: pd.DataFrame, num_workers=8, nan_value=-89.0):
    if nom_phenotypes.shape[1] < 1 or ord_phenotypes.shape[1] < 1:
        return [None]

    ord_phenotypes, ord_cols = _df_to_numpy(ord_phenotypes)
    nom_phenotypes, nom_cols = _df_to_numpy(nom_phenotypes)

    result = napy.kruskal_wallis(cat_data=nom_phenotypes, cont_data=ord_phenotypes, axis=1,
                                            threads=num_workers, nan_value=nan_value,
                                            return_types=['p_unadjusted', TEST_EFFECT_SIZES['kruskal'], 'n'])
    done_test = "kruskal"

    return [_napy_formatting(result, [nom_cols, ord_cols], done_test)]


def napy_bi_cont(cont_phenotypes: pd.DataFrame, bi_phenotypes: pd.DataFrame, test: str='nonparametric', num_workers=8, nan_value=-89.0):
    if bi_phenotypes.shape[1] < 1 or cont_phenotypes.shape[1] < 1:
        return [None]

    cont_phenotypes, cont_cols = _df_to_numpy(cont_phenotypes)
    bi_phenotypes_two, bi_cols = _df_to_numpy(bi_phenotypes)

    result = None
    done_test = None

    if test == 'parametric':
        result = napy.ttest(bin_data=bi_phenotypes_two, cont_data=cont_phenotypes, axis=1,
                                     threads=num_workers, nan_value=nan_value,
                                     return_types=['p_unadjusted', TEST_EFFECT_SIZES['ttest'], 'n'])
        # NApy (napypi 1.1.9) computes the t-test as group0 - group1, the opposite of the usual
        # group1 - group0 convention: both its 't' and its 'cohens_d' come back negated (verified
        # against scipy/manual -- magnitudes agree to 4+ decimals, sign is exactly -1x, and the
        # docstring does not mention a group order). Uncorrected, every SIGNED binary-continuous
        # result is backwards relative to pearson 'r' / spearman 'rho' / mwu 'rb', which are all
        # conventional; a consistent flip does not cancel in a between-context difference, so it
        # reverses the direction of signed effect sizes (rescaled-E and the RE / VE scores) for these
        # pairs. Magnitudes, two-sided p-values and AUCs are unaffected, which is why it went
        # unnoticed. Normalised here, at the boundary, so raw-E is conventionally signed for every
        # consumer downstream (including statistics_utils.cohens_d_to_r).
        # Guarded by tests/test_ttest_sign.py, which fails if napy's convention ever changes --
        # do not drop this negation without re-running it.
        effect_key = TEST_EFFECT_SIZES['ttest']
        result[effect_key] = -result[effect_key]
        done_test = "ttest"

    elif test == 'nonparametric':
        result = napy.mwu(bin_data=bi_phenotypes_two, cont_data=cont_phenotypes, axis=1, threads=num_workers,
                                   nan_value=nan_value, return_types=['p_unadjusted', TEST_EFFECT_SIZES['mwu'], 'n'])
        done_test = "mwu"

    else:
        raise ValueError(f"Invalid test type '{test}'. Specify 'parametric' or 'nonparametric' for binary-continuous association testing.")

    results = [_napy_formatting(result, [bi_cols, cont_cols], done_test)]

    return results


def napy_bi_ord(ord_phenotypes: pd.DataFrame, bi_phenotypes: pd.DataFrame, num_workers=8, nan_value=-89.0):
    if bi_phenotypes.shape[1] < 1 or ord_phenotypes.shape[1] < 1:
        return [None]

    ord_phenotypes, ord_cols = _df_to_numpy(ord_phenotypes)
    bi_phenotypes_two, bi_cols = _df_to_numpy(bi_phenotypes)

    result = napy.mwu(bin_data=bi_phenotypes_two, cont_data=ord_phenotypes, axis=1, threads=num_workers,
                                nan_value=nan_value, return_types=['p_unadjusted', TEST_EFFECT_SIZES['mwu'], 'n'])
    done_test = "mwu"

    results = [_napy_formatting(result, [bi_cols, ord_cols], done_test)]

    return results


def napy_cont_cont(cont_phenotypes: pd.DataFrame, test: str='nonparametric', num_workers=8, nan_value=-89.0):
    if cont_phenotypes.shape[1] < 2:
        return [None]
    
    cont_phenotypes, cont_cols = _df_to_numpy(cont_phenotypes)
    result = None
    done_test = None

    if test == 'parametric':
        result = napy.pearsonr(cont_phenotypes, nan_value=nan_value, threads=num_workers,
                                    axis=1, return_types=['p_unadjusted', TEST_EFFECT_SIZES['pearson'], 'n'])
        done_test = "pearson"

    elif test == 'nonparametric':
        result = napy.spearmanr(cont_phenotypes, threads=num_workers, nan_value=nan_value,
                                     axis=1, return_types=['p_unadjusted', TEST_EFFECT_SIZES['spearman'], 'n'])
        done_test = "spearman"

    else:
        raise ValueError(f"Invalid test type '{test}'. Specify 'parametric' or 'nonparametric' for continuous-continuous association testing.")

    return [_napy_formatting(result, [cont_cols], done_test)]


def napy_ord_cont(cont_phenotypes: pd.DataFrame, ord_phenotypes: pd.DataFrame, num_workers=8, nan_value=-89.0):
    if cont_phenotypes.shape[1] < 1 or ord_phenotypes.shape[1] < 1:
        return [None]
    
    combined_phenotypes = pd.concat([cont_phenotypes, ord_phenotypes], axis=1)

    combined_phenotypes, combined_cols = _df_to_numpy(combined_phenotypes)
    cont_phenotypes, cont_cols = _df_to_numpy(cont_phenotypes)
    ord_phenotypes, ord_cols = _df_to_numpy(ord_phenotypes)

    result = napy.spearmanr(combined_phenotypes, threads=num_workers, nan_value=nan_value, axis=1,
                            return_types=['p_unadjusted', TEST_EFFECT_SIZES['spearman'], 'n'])
    done_test = "spearman"

    return [_napy_formatting(result, [combined_cols], done_test, ord_cols=ord_cols.tolist(), cont_cols=cont_cols.tolist())]


# Check input format of context data
def _check_input_data(context: pd.DataFrame, meta_file: pd.DataFrame, nan_value: Optional[float] = None) -> Tuple[pd.DataFrame, float]:
    """
    Check if the input data is in the expected format. Check for missing values and categorical variables that only have one category.

    :param context: Context data.
    :param meta_file: Metadata file containing one row per variable in the context data.
    :param nan_value: Numerical value used for NaN values in the context data. If None, an error will be raised if such values are present.
    :return: The checked context data.
    """
    # Check if context is a DataFrame
    if not isinstance(context, pd.DataFrame):
        raise ValueError('The context data should be provided as a pandas DataFrame.')

    # Check if meta_file is a DataFrame
    if not isinstance(meta_file, pd.DataFrame):
        raise ValueError('The meta_file should be provided as a pandas DataFrame.')

    # Check if meta_file contains required columns
    required_columns = {'label', 'type'}
    if not required_columns.issubset(set(meta_file.columns)):
        raise ValueError(f'The meta_file should contain the following columns: {required_columns}.')

    # Check if all variables in context are present in meta_file
    context_vars = set(context.columns)
    meta_vars = set(meta_file['label'].values)
    if not context_vars.issubset(meta_vars):
        missing_vars = context_vars - meta_vars
        raise ValueError(f'The following variables are missing in the meta_file: {missing_vars}.')

    # Search for non-numeric and NaN values
    if context.apply(lambda col: pd.to_numeric(col, errors="coerce").isna()).values.any() > 0:
        if nan_value is not None:
            logging.warning(f'The context data still contains non-numeric or NaN values. These will be replaced by the specified nan_value {nan_value}.')

            context = context.apply(pd.to_numeric, errors="coerce")
            context = context.fillna(nan_value)
        
        else:
            raise ValueError('The context data contains non-numeric or NaN values. Please clean the data and/or specify a nan_value to replace these values.')
    
    else:
        if nan_value is None:
            # Find a value that does not exist in the data to use as nan_value for napy
            existing = set(context.stack().values)
            nan_value = -999.0
            while True:
                if nan_value not in existing:
                    break
                else:
                    nan_value -= 1.0
        
            logging.info(f'The context data does not contain any missing values. '
                         f'For statistical tests, {nan_value} will be used as '
                         f'the NaN replacement, as this value does not occur in the data. '
                         f'If you want to specify a different value, please provide it via the \'nan_value\' argument.') 
    
    # Check if binary varialbes only have two unique values (excluding NaN)
    bi_phenotypes = context[meta_file[meta_file['type'] == 'binary']['label']]
    invalid_cols = [col for col in bi_phenotypes.columns if bi_phenotypes[col][bi_phenotypes[col] != nan_value].nunique() > 2]
    if invalid_cols:
        raise ValueError(f"These variables are not binary, but were specified as such: {invalid_cols}")  

    return context, nan_value


def _combine_tests(*result_groups) -> pd.DataFrame:
    all_results = []

    for results in result_groups:
        merged = None
        for test in results:
            if test is None:
                continue
            if merged is None:
                merged = test
                continue
            merged = pd.merge(merged, test, on=['label1', 'label2'], how='outer')
        all_results.append(merged)

    out = pd.concat(all_results, ignore_index=True)
    out = out.sort_values(by=['label1', 'label2'], kind='mergesort').reset_index(drop=True)

    return out


def _drop_single_category_variables(ord, nom, bi, cont, nan_value):
    """
    Find and drop variables that have only one observed category/value (excluding NaN) in
    this context. Such variables carry no real signal for association testing, so they are
    excluded from this context's network entirely (no edges are computed for them) rather
    than being given fabricated "no association" scores.

    Note: a variable dropped here may still be a perfectly valid variable in the *other*
    context. It is the differential-network step's responsibility to also remove it from
    that other context, so both contexts' networks stay aligned on the same node set
    (see statistics_utils.reconcile_flagged_variables).

    :return: The (possibly reduced) ord, nom, bi, cont DataFrames, plus the list of dropped variables.
    """
    const_vars = []

    # Find all variables that have only one observed category/value (excluding NaN)
    for df in [ord, nom, bi, cont]:
        for col in df.columns:
            if df[col][df[col] != nan_value].nunique() <= 1:
                const_vars.append(col)

    if const_vars:
        logging.warning(f'The following variables have only one observed value/category or entirely missing values '
                        f'in this context: {const_vars}. They will be excluded from this context\'s network '
                        f'(no association scores are computed for them). They must also be excluded from the '
                        f'other context\'s network before differential analysis.')

        ord = ord.drop(columns=const_vars, errors='ignore')
        nom = nom.drop(columns=const_vars, errors='ignore')
        bi = bi.drop(columns=const_vars, errors='ignore')
        cont = cont.drop(columns=const_vars, errors='ignore')

    return ord, nom, bi, cont, const_vars


def _pairwise_group_sizes(bi: pd.DataFrame, cont: pd.DataFrame, nan_value) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per (binary, continuous) pair, count the samples in each of the two binary groups for which
    both variables are observed, i.e. the group sizes left after pairwise removal of missing values.

    :return: Two (n_binary x n_continuous) arrays with the sizes of the lower- and higher-coded group.
    """
    bi_vals = bi.to_numpy(dtype=float)
    observed_cont = (cont.to_numpy(dtype=float) != nan_value).astype(float)

    group1 = np.zeros_like(bi_vals)
    group2 = np.zeros_like(bi_vals)
    for j in range(bi_vals.shape[1]):
        col = bi_vals[:, j]
        levels = np.unique(col[col != nan_value])
        if len(levels) != 2:
            continue  # leaves both groups empty -> r is set to NaN by the caller
        group1[:, j] = col == levels[0]
        group2[:, j] = col == levels[1]

    return group1.T @ observed_cont, group2.T @ observed_cont


def _napy_formatting(assoc_out: dict[np.array], labels: list, test: str, 
                     ord_cols: Optional[list] = None, cont_cols: Optional[list] = None, 
                     file_name: Optional[str] = None) -> Optional[pd.DataFrame]:
    if not assoc_out:
        return None

    if len(labels) == 1:
        rows_idx, cols_idx = np.tril_indices(assoc_out['p_unadjusted'].shape[0], k=-1)
        # Pre-format labels and values
        label1 = np.array(labels[0])[rows_idx]
        label2 = np.array(labels[0])[cols_idx]
    else:
        rows_idx, cols_idx = np.indices(assoc_out['p_unadjusted'].shape)
        label1 = np.array(labels[0])[rows_idx.ravel()]
        label2 = np.array(labels[1])[cols_idx.ravel()]

    p_values_raw = {key: assoc_out[key][rows_idx, cols_idx].ravel() for key in assoc_out if key.startswith('p_')}
    effect_key = TEST_EFFECT_SIZES[test]
    effects_raw = {effect_key: assoc_out[effect_key][rows_idx, cols_idx].ravel()}

    p_columns = [f"{test}_{key}" for key in p_values_raw.keys()]
    e_columns = [f"{test}_e_{key}" for key in effects_raw.keys()]

    df = pd.DataFrame({
        'label1': label1,
        'label2': label2,
        **{p_columns[i]: p_values_raw[key] for i, key in enumerate(p_values_raw)},
        **{e_columns[i]: effects_raw[key] for i, key in enumerate(effects_raw)},
        # Number of samples left for this pair after NApy's pairwise removal of missing values.
        f"{test}_n": assoc_out['n'][rows_idx, cols_idx].ravel(),
    })

    if ord_cols is not None and cont_cols is not None:
        mask = (
            (df["label1"].isin(ord_cols) & df["label2"].isin(cont_cols)) |
            (df["label1"].isin(cont_cols) & df["label2"].isin(ord_cols)) |
            (df["label1"].isin(ord_cols) & df["label2"].isin(ord_cols))
        )
        
        df = df[mask]

    if file_name:
        df.to_csv(file_name, sep=',', index=True, header=False, lineterminator='\n')

    return df


def _order_categories(data: pd.DataFrame, nan_value: Optional[float] = None):
    """
    Order categories in a dataframe such that they start at 0 and are consecutive integers.
    The nan_value sentinel (if present) is excluded from the mapping and preserved as-is, so
    that downstream tests still treat it as missing instead of folding it into a real category.
    :param data: the dataframe to order
    :param nan_value: the sentinel value used for missing entries, which must not be remapped
    :return: the ordered dataframe
    """
    data = data.copy()
    for col in data.columns:
        uniques = data[col].dropna().unique()
        if nan_value is not None:
            uniques = [u for u in uniques if u != nan_value]
        mapping = {o: n for n, o in enumerate(sorted(uniques))}
        if nan_value is not None:
            mapping[nan_value] = nan_value  # keep sentinel intact -> still 'missing' to napy
        data[col] = data[col].map(mapping).astype(pd.Int64Dtype())
    return data
