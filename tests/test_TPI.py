"""
This module contains tests of the TPI.py module of the OG-Core model. This
module contains the following tests:
    - test_get_initial_SS_values(), 3 parameterizations
    - test_firstdoughnutring(), 1 parameterization
    - test_twist_doughnut(), 2 parameterizations
    - test_params_to_array(), 7 parameterizations
    - test_inner_loop(), 1 parameterization
    - test_run_TPI_full_run(), 11 parameterizations, local only
    - test_run_TPI(), 2 parameterizations, local only
    - test_run_TPI_extra(), 9 parameterizations, local only
    - test_run_TPI_serial_no_client(), 1 parameterization
"""

import copy
import multiprocessing
from distributed import Client, LocalCluster
import pytest
import pickle
import numpy as np
import os
import sys
import json
from types import SimpleNamespace
from ogcore import SS, TPI, utils, solvers
from ogcore import aggregates as aggr
from ogcore.parameters import Specifications

NUM_WORKERS = min(multiprocessing.cpu_count(), 4)
CUR_PATH = os.path.abspath(os.path.dirname(__file__))

SS_VAR_NAME_MAPPING = {
    "Yss": "Y",
    "Bss": "B",
    "Kss": "K",
    "K_f_ss": "K_f",
    "K_d_ss": "K_d",
    "Lss": "L",
    "Css": "C",
    "Iss": "I",
    "Iss_total": "I_total",
    "I_d_ss": "I_d",
    "K_g_ss": "K_g",
    "I_g_ss": "I_g",
    "BQss": "BQ",
    "RMss": "RM",
    "Y_vec_ss": "Y_m",
    "K_vec_ss": "K_m",
    "L_vec_ss": "L_m",
    "C_vec_ss": "C_i",
    "TR_ss": "TR",
    "agg_pension_outlays": "agg_pension_outlays",
    "Gss": "G",
    "UBI_outlays_SS": "UBI",
    "total_tax_revenue": "total_tax_revenue",
    "business_tax_revenue": "business_tax_revenue",
    "iit_payroll_tax_revenue": "iit_payroll_tax_revenue",
    "iit_revenue": "iit_revenue",
    "payroll_tax_revenue": "payroll_tax_revenue",
    "bequest_tax_revenue": "bequest_tax_revenue",
    "wealth_tax_revenue": "wealth_tax_revenue",
    "cons_tax_revenue": "cons_tax_revenue",
    "Dss": "D",
    "D_f_ss": "D_f",
    "D_d_ss": "D_d",
    "new_borrowing": "new_borrowing",
    "debt_service": "debt_service",
    "new_borrowing_f": "new_borrowing_f",
    "debt_service_f": "debt_service_f",
    "rss": "r",
    "r_gov_ss": "r_gov",
    "r_p_ss": "r_p",
    "wss": "w",
    "p_m_ss": "p_m",
    "p_i_ss": "p_i",
    "p_tilde_ss": "p_tilde",
    "bssmat_splus1": "b_sp1",
    "bssmat_s": "b_s",
    "nssmat": "n",
    "cssmat": "c",
    "c_i_ss_mat": "c_i",
    "bqssmat": "bq",
    "rmssmat": "rm",
    "trssmat": "tr",
    "ubissmat": "ubi",
    "yss_before_tax_mat": "before_tax_income",
    "total_taxes_ss": "hh_net_taxes",
    "etr_ss": "etr",
    "mtrx_ss": "mtrx",
    "mtry_ss": "mtry",
    "theta": "theta",
    "factor_ss": "factor",
    "euler_savings": "euler_savings",
    "euler_labor_leisure": "euler_labor_leisure",
    "resource_constraint_error": "resource_constraint_error",
}

VAR_NAME_MAPPING = {
    "Y": "Y",
    "B": "B",
    "K": "K",
    "K_f": "K_f",
    "K_d": "K_d",
    "L": "L",
    "C": "C",
    "I": "I",
    "I_total": "I_total",
    "I_d": "I_d",
    "K_g": "K_g",
    "I_g": "I_g",
    "BQ": "BQ",
    "RM": "RM",
    "Y_vec": "Y_m",
    "K_vec": "K_m",
    "L_vec": "L_m",
    "C_vec": "C_i",
    "TR": "TR",
    "agg_pension_outlays": "agg_pension_outlays",
    "G": "G",
    "UBI_path": "UBI",
    "total_tax_revenue": "total_tax_revenue",
    "business_tax_revenue": "business_tax_revenue",
    "iit_payroll_tax_revenue": "iit_payroll_tax_revenue",
    "iit_revenue": "iit_revenue",
    "payroll_tax_revenue": "payroll_tax_revenue",
    "bequest_tax_revenue": "bequest_tax_revenue",
    "wealth_tax_revenue": "wealth_tax_revenue",
    "cons_tax_revenue": "cons_tax_revenue",
    "D": "D",
    "D_f": "D_f",
    "D_d": "D_d",
    "new_borrowing": "new_borrowing",
    "debt_service": "debt_service",
    "new_borrowing_f": "new_borrowing_f",
    "debt_service_f": "debt_service_f",
    "r": "r",
    "r_gov": "r_gov",
    "r_p": "r_p",
    "w": "w",
    "p_m": "p_m",
    "p_i": "p_i",
    "p_tilde": "p_tilde",
    "bmat_splus1": "b_sp1",
    "bmat_s": "b_s",
    "n_mat": "n",
    "c_path": "c",
    "c_i_path": "c_i",
    "bq_path": "bq",
    "rm_path": "rm",
    "tr_path": "tr",
    "ubi_path": "ubi",
    "y_before_tax_mat": "before_tax_income",
    "tax_path": "hh_net_taxes",
    "etr_path": "etr",
    "mtrx_path": "mtrx",
    "mtry_path": "mtry",
    "theta": "theta",
    "factor": "factor",
    "euler_savings": "euler_savings",
    "euler_laborleisure": "euler_labor_leisure",
    "eul_savings": "euler_savings",
    "eul_laborleisure": "euler_labor_leisure",
    "resource_constraint_error": "resource_constraint_error",
}

TEST_PARAM_DICT = json.load(
    open(os.path.join(CUR_PATH, "testing_params.json"))
)


@pytest.fixture(scope="module")
def dask_client():
    cluster = LocalCluster(
        n_workers=NUM_WORKERS,
        threads_per_worker=2,
        memory_limit="3GB",
        timeout="900s",
        heartbeat_interval="30s",
        death_timeout="120s",
    )
    client = Client(cluster)
    yield client
    # teardown
    # client.close()
    # cluster.close()


filename1 = "intial_SS_values_baseline.pkl"
filename2 = "intial_SS_values_reform.pkl"
filename3 = "intial_SS_values_reform_base_spend.pkl"


@pytest.mark.parametrize(
    "baseline,param_updates,filename",
    [
        (True, {}, filename1),
        (False, {}, filename2),
        (False, {"baseline_spending": True}, filename3),
    ],
    ids=["Baseline", "Reform", "Reform, baseline_spending"],
)
def test_get_initial_SS_values(baseline, param_updates, filename, tmpdir):
    p = Specifications(baseline=baseline, num_workers=NUM_WORKERS)
    p.update_specifications(param_updates)

    old_baseline_dir = os.path.join(CUR_PATH, "test_io_data", "OUTPUT")
    ss_vars = utils.safe_read_pickle(
        os.path.join(old_baseline_dir, "SS", "SS_vars.pkl")
    )
    ss_vars_new = {}
    for k, v in ss_vars.items():
        ss_vars_new[SS_VAR_NAME_MAPPING.get(k, k)] = v
    tpi_vars = utils.safe_read_pickle(
        os.path.join(old_baseline_dir, "TPI", "TPI_vars.pkl")
    )
    tpi_vars_new = {}
    for k, v in tpi_vars.items():
        tpi_vars_new[VAR_NAME_MAPPING.get(k, k)] = v
    baseline_dir = os.path.join(tmpdir, "baseline")
    ss_dir = os.path.join(baseline_dir, "SS")
    utils.mkdirs(ss_dir)
    tpi_dir = os.path.join(baseline_dir, "TPI")
    utils.mkdirs(tpi_dir)
    ss_path = os.path.join(baseline_dir, "SS", "SS_vars.pkl")
    with open(ss_path, "wb") as f:
        pickle.dump(ss_vars_new, f)
    tpi_path = os.path.join(baseline_dir, "TPI", "TPI_vars.pkl")
    with open(tpi_path, "wb") as f:
        pickle.dump(tpi_vars_new, f)

    p.baseline_dir = baseline_dir
    p.output_base = baseline_dir
    test_tuple = TPI.get_initial_SS_values(p)
    (
        test_initial_values,
        test_ss_vars,
        test_theta,
        test_baseline_values,
    ) = test_tuple
    expected_tuple = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", filename)
    )
    (
        exp_initial_values,
        exp_ss_vars,
        exp_theta,
        exp_baseline_values,
    ) = expected_tuple

    assert len(test_initial_values) == len(exp_initial_values)
    for k, v in enumerate(exp_initial_values):
        assert np.allclose(test_initial_values[k], v, equal_nan=True)

    if p.baseline_spending:
        # The expected values were saved before foreign aid was added to
        # baseline_values (after Ig_baseline). The saved baseline output
        # has no foreign aid, so it is reconstructed as alpha_FA * Y.
        exp_baseline_values = list(exp_baseline_values)
        exp_baseline_values.insert(
            4, p.alpha_FA[: p.T] * tpi_vars_new["Y"][: p.T]
        )
        assert len(test_baseline_values) == len(exp_baseline_values)
        for k, v in enumerate(exp_baseline_values):
            assert np.allclose(test_baseline_values[k], v, equal_nan=True)

    assert np.allclose(test_theta, exp_theta)

    for k, v in exp_ss_vars.items():
        assert np.allclose(
            test_ss_vars[SS_VAR_NAME_MAPPING.get(k, k)], v, equal_nan=True
        )


def test_rc_error_message():
    """The resource-constraint failure message names the largest violation,
    the period it occurs in, and the tolerance."""
    T, M = 320, 2
    RC_error = np.full((T, M), 1e-8)
    RC_error[T - 1, 1] = -0.05  # a terminal-boundary spike (signed)
    msg = TPI._rc_error_message(RC_error, 1e-4)
    assert "5.00e-02" in msg  # the max absolute error, reported
    assert f"period {T - 1}" in msg  # the period it occurs in
    assert "1e-04" in msg or "0.0001" in msg  # the tolerance


def test_firstdoughnutring():
    # Test TPI.firstdoughnutring function.  Provide inputs to function and
    # ensure that output returned matches what it has been before.
    input_tuple = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", "firstdoughnutring_inputs.pkl")
    )
    guesses, r, w, bq, rm, tr, theta, factor, ubi, j, initial_b = input_tuple
    p_tilde = 1.0  # needed for multi-industry version
    p_i = 1.0  # needed for multi-industry version
    p = Specifications()
    test_list = TPI.firstdoughnutring(
        guesses,
        r,
        w,
        p_tilde,
        p_i,
        bq,
        rm,
        tr,
        theta,
        factor,
        ubi,
        j,
        initial_b,
        p,
    )

    expected_list = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", "firstdoughnutring_outputs.pkl")
    )

    assert np.allclose(np.array(test_list), np.array(expected_list))


def test_tpi_outer_method_default_is_picard():
    # The pluggable outer method defaults to picard -> no accelerator, so the
    # solve path (and golden outputs) is unchanged.
    p = Specifications()
    assert p.TPI_outer_method == "picard"
    assert solvers.make_outer_updater(p.TPI_outer_method, p) is None


def test_make_outer_updater():
    # picard -> None (native damped path); anderson -> an AndersonAccelerator
    # configured from the p.TPI_anderson_* params; unknown -> ValueError.
    p = Specifications()
    assert solvers.make_outer_updater("picard", p) is None
    u = solvers.make_outer_updater("anderson", p)
    assert isinstance(u, solvers.AndersonAccelerator)
    assert u.m == p.TPI_anderson_m
    assert u.beta == p.TPI_anderson_beta
    with pytest.raises(ValueError):
        solvers.make_outer_updater("not-a-method", p)


def test_anderson_accelerator_beats_picard():
    # On a linear contraction fixed point, Anderson must converge and in far
    # fewer iterations than plain damped Picard (guards the accelerator math).
    out = solvers._selftest()
    assert out["anderson_iters"] < out["picard_iters"]
    assert out["anderson_iters"] < 20


def test_anderson_scaling_and_reset():
    # The per-element scale makes the first step a damped-Picard step, and
    # reset() clears the residual history.
    u = solvers.AndersonAccelerator(m=3, beta=1.0)
    x = np.array([0.05, 1000.0, -2.0])
    gx = np.array([0.06, 1010.0, -1.5])
    x1 = u.update(x, gx)
    # beta=1 first step returns gx exactly (x + 1*(gx - x)).
    assert np.allclose(x1, gx)
    assert len(u._F) == 1
    u.reset()
    assert u._F == [] and u._X == []


def test_stall_defaults_are_warn_only():
    # Stall detection defaults: a 50-iteration window and warn-only
    # action, so model solutions are unchanged.
    p = Specifications()
    assert p.TPI_stall_window == 50
    assert p.TPI_stall_action == "warn"


def test_diagnose_stall_progressing_and_disabled():
    # A steadily improving distance history is never a stall, and a
    # non-positive window (or too-short history) disables the check.
    improving = 10.0 * 0.9 ** np.arange(100)
    assert solvers.diagnose_stall(improving, 100, 20, 0.05) is None
    stuck = np.full(100, 5.0)
    assert solvers.diagnose_stall(stuck, 100, 0, 0.05) is None
    assert solvers.diagnose_stall(stuck, 30, 20, 0.05) is None


def test_diagnose_stall_oscillating():
    # A distance that bounces in a band without improving on the earlier
    # best is diagnosed as the outer loop cycling.
    rng = np.arange(100)
    bouncing = 0.3 + 0.25 * (-1.0) ** rng
    assert solvers.diagnose_stall(bouncing, 100, 20, 0.05) == "oscillating"


def test_diagnose_stall_diverging():
    # A recent best far above the earlier best is diagnosed as a
    # diverging economy rather than a cycling solver -- whether the
    # growth is smooth or a widening bounce.
    growing = 0.1 * 1.05 ** np.arange(100)
    assert solvers.diagnose_stall(growing, 100, 20, 0.05) == "diverging"
    rng = np.arange(100)
    growing_bounce = 0.05 * 1.1**rng * (1.0 + 0.3 * (-1.0) ** rng)
    assert solvers.diagnose_stall(growing_bounce, 100, 20, 0.05) == "diverging"


file_in1 = os.path.join(
    CUR_PATH, "test_io_data", "twist_doughnut_inputs_2.pkl"
)
file_in2 = os.path.join(
    CUR_PATH, "test_io_data", "twist_doughnut_inputs_S.pkl"
)
file_out1 = os.path.join(
    CUR_PATH, "test_io_data", "twist_doughnut_outputs_2.pkl"
)
file_out2 = os.path.join(
    CUR_PATH, "test_io_data", "twist_doughnut_outputs_S.pkl"
)


def _twist_doughnut_args(file_inputs):
    # Arguments of TPI.twist_doughnut from the pickled test inputs
    input_tuple = utils.safe_read_pickle(file_inputs)
    (
        guesses,
        r,
        w,
        bq,
        rm,
        tr,
        theta,
        factor,
        ubi,
        j,
        s,
        t,
        tau_c,
        etr_params,
        mtrx_params,
        mtry_params,
        initial_b,
    ) = input_tuple
    p_tilde = np.ones_like(r)  # needed for multi-industry version
    p_i = np.ones((r.shape[0], 1))  # needed for multi-industry version
    # The pickled inputs predate the change to passing the unadjusted
    # scalar replacement rate; they hold a constant vector over the
    # cohort's lifetime, so take its single value.
    assert np.unique(theta).size == 1
    theta = float(np.unique(theta)[0])
    p = Specifications()
    input_tuple2 = (
        guesses,
        r,
        w,
        p_tilde,
        p_i,
        bq,
        rm,
        tr,
        theta,
        factor,
        ubi,
        j,
        s,
        t,
        etr_params,
        mtrx_params,
        mtry_params,
        initial_b,
        p,
    )
    return input_tuple2


@pytest.mark.parametrize(
    "file_inputs,file_outputs",
    [(file_in1, file_out1), (file_in2, file_out2)],
    ids=["s<S", "s==S"],
)
def test_twist_doughnut(file_inputs, file_outputs):
    """
    Test TPI.twist_doughnut function.  Provide inputs to function and
    ensure that output returned matches what it has been before.
    """
    input_tuple2 = _twist_doughnut_args(file_inputs)
    test_list = TPI.twist_doughnut(*input_tuple2)
    expected_list = utils.safe_read_pickle(file_outputs)
    assert np.allclose(np.array(test_list), np.array(expected_list), atol=1e-5)


@pytest.mark.parametrize(
    "file_inputs",
    [file_in1, file_in2],
    ids=["s<S", "s==S"],
)
def test_twist_doughnut_net_taxes_once(file_inputs, monkeypatch):
    # Both first order conditions use the household's net taxes, which
    # include the pension. twist_doughnut computes them once per
    # evaluation and passes them to both conditions.
    calls = []
    net_taxes = TPI.tax.net_taxes

    def counted(*args, **kwargs):
        calls.append(1)
        return net_taxes(*args, **kwargs)

    monkeypatch.setattr(TPI.tax, "net_taxes", counted)
    TPI.twist_doughnut(*_twist_doughnut_args(file_inputs))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "tax_func_type",
    ["DEP", "DEP_totalinc", "GS", "HSV", "linear", "mono", "mono2D"],
    ids=["DEP", "DEP_totalinc", "GS", "HSV", "linear", "mono", "mono2D"],
)
def test_params_to_array(tax_func_type):
    # Test TPI._params_to_array helper.  For numeric tax functions the
    # nested list is converted to a numpy array; for mono/mono2D (which
    # store callables, not numbers) the nested list is returned unchanged.
    nested = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    result = TPI._params_to_array(nested, tax_func_type)
    if tax_func_type in ("mono", "mono2D"):
        assert result is nested
    else:
        expected = np.array(nested)
        assert isinstance(result, np.ndarray)
        assert np.array_equal(result, expected)
        assert result.dtype == expected.dtype


def test_inner_loop():
    # Test TPI.inner_loop function.  Provide inputs to function and
    # ensure that output returned matches what it has been before.
    # Explicitly disable use_sparse_FOC_jac so this regression test
    # continues to exercise the legacy dense-finite-difference path
    # (the sparse path is covered by test_inner_loop_sparse_FOC_jac).
    input_tuple = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", "tpi_inner_loop_inputs.pkl")
    )
    guesses, outer_loop_vars_old, initial_values, ubi, j, ind = input_tuple
    # The pickled initial_values predates the removal of the redundant
    # initial_b element (identical to b_splus1init) from the tuple
    initial_values = initial_values[:4] + initial_values[5:]
    p = Specifications()
    p.update_specifications({"use_sparse_FOC_jac": False})
    r = outer_loop_vars_old[0]
    r_p = outer_loop_vars_old[2]
    w = outer_loop_vars_old[1]
    BQ = outer_loop_vars_old[3]
    RM = outer_loop_vars_old[4]
    TR = outer_loop_vars_old[5]
    theta = outer_loop_vars_old[6]
    p_m = np.ones((p.T + p.S, p.M))
    outer_loop_vars = (r_p, r, w, p_m, BQ, RM, TR, theta)
    test_tuple = TPI.inner_loop(
        guesses, outer_loop_vars, initial_values, ubi, j, ind, p
    )
    expected_tuple = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", "tpi_inner_loop_outputs.pkl")
    )

    for i, v in enumerate(expected_tuple):
        assert np.allclose(test_tuple[i], v)


def _banded_residuals(x, row_scale, coupling, p=None):
    # Each condition depends on its own choice and the next one, as the
    # household conditions do on neighboring ages. ``row_scale`` sets the
    # size of each condition and ``coupling`` adds a link from the first
    # choice to the last condition, standing in for a pension that ties
    # retirement-age conditions to earlier labor.
    x = np.asarray(x, dtype=float)
    f = x.copy()
    f[:-1] += 0.5 * x[1:]
    f[-1] += coupling * x[0]
    return row_scale * f


def test_detect_jac_sparsity_keeps_small_scale_rows():
    # The conditions of one household differ in size by orders of
    # magnitude. The pattern must keep every coupling of a small-scale
    # condition, not only those within a threshold of the largest entry
    # of the whole Jacobian.
    n = 20
    row_scale = np.ones(n)
    row_scale[0] = 1e12
    x0 = np.linspace(0.1, 0.5, n)
    result = TPI._detect_jac_sparsity(
        _banded_residuals,
        x0,
        (row_scale, 0.0),
        scope="test_small_scale_rows",
    )
    assert result is not None
    pattern = result[0].toarray().astype(bool)
    expected = np.eye(n, dtype=bool) | np.eye(n, k=1, dtype=bool)
    assert np.array_equal(pattern, expected)


def test_detect_jac_sparsity_by_group():
    # Patterns are cached for the life of a run. Two lifetime income groups
    # whose conditions are coupled differently (for example, one with a
    # zero pension replacement rate and one without) must each get their
    # own pattern rather than the one detected first.
    n = 20
    row_scale = np.ones(n)
    x0 = np.linspace(0.1, 0.5, n)
    scope = "test_by_group"
    without = TPI._detect_jac_sparsity(
        _banded_residuals, x0, (row_scale, 0.0), scope=scope, group=0
    )
    with_coupling = TPI._detect_jac_sparsity(
        _banded_residuals, x0, (row_scale, 1.0), scope=scope, group=1
    )
    assert not without[0].toarray()[n - 1, 0]
    assert with_coupling[0].toarray()[n - 1, 0]


def test_refresh_jac_sparsity_adds_missing_links():
    # A pattern detected at one household's problem can miss links that
    # another household of the same size and group has (for example a
    # cohort with different pension rules). When a solve with the cached
    # pattern fails, the pattern is checked again at that problem and the
    # missing links are added to the cache.
    n = 20
    row_scale = np.ones(n)
    x0 = np.linspace(0.1, 0.5, n)
    p = SimpleNamespace(_jac_cache_scope="test_refresh")
    TPI._detect_jac_sparsity(
        _banded_residuals, x0, (row_scale, 0.0), scope="test_refresh", group=0
    )
    changed, jac = TPI._refresh_jac_sparsity(
        _banded_residuals, x0, (row_scale, 1.0), p, group=0
    )
    assert changed
    key = ("_banded_residuals", n, 0)
    assert TPI._BANDED_JAC_CACHE[key][0].toarray()[n - 1, 0]
    J = jac(x0, row_scale, 1.0)
    assert np.isclose(J[n - 1, 0], 1.0)
    # nothing new to add the second time
    changed, _ = TPI._refresh_jac_sparsity(
        _banded_residuals, x0, (row_scale, 1.0), p, group=0
    )
    assert not changed


def test_banded_jac_for_uses_run_scope():
    # The pattern cache is scoped to the run through the parameters
    # object, which is not the last of the household problem's arguments
    # (ndc_rates follows it), so it is passed explicitly.
    p = Specifications()
    p._jac_cache_scope = "test_run_scope"
    n = 20
    x0 = np.linspace(0.1, 0.5, n)
    args = (np.ones(n), 0.0, p)
    jac = TPI._banded_jac_for(_banded_residuals, x0, args, p, group=0)
    assert jac is not None
    assert TPI._BANDED_JAC_SCOPE == "test_run_scope"


def test_inner_loop_sparse_FOC_jac():
    # The optional banded (sparse finite-difference) Jacobian, enabled via
    # use_sparse_FOC_jac, must reproduce the default dense-finite-difference
    # household solution from test_inner_loop.
    input_tuple = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", "tpi_inner_loop_inputs.pkl")
    )
    guesses, outer_loop_vars_old, initial_values, ubi, j, ind = input_tuple
    # The pickled initial_values predates the removal of the redundant
    # initial_b element (identical to b_splus1init) from the tuple
    initial_values = initial_values[:4] + initial_values[5:]
    p = Specifications()
    p.update_specifications({"use_sparse_FOC_jac": True})
    r = outer_loop_vars_old[0]
    r_p = outer_loop_vars_old[2]
    w = outer_loop_vars_old[1]
    BQ = outer_loop_vars_old[3]
    RM = outer_loop_vars_old[4]
    TR = outer_loop_vars_old[5]
    theta = outer_loop_vars_old[6]
    p_m = np.ones((p.T + p.S, p.M))
    outer_loop_vars = (r_p, r, w, p_m, BQ, RM, TR, theta)
    test_tuple = TPI.inner_loop(
        guesses, outer_loop_vars, initial_values, ubi, j, ind, p
    )
    expected_tuple = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", "tpi_inner_loop_outputs.pkl")
    )

    for i, v in enumerate(expected_tuple):
        assert np.allclose(test_tuple[i], v)


filename1 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline.pkl"
)
param_updates2 = {"budget_balance": True, "alpha_G": [0.0], "zeta_D": [0.0]}
filename2 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_balanced_budget.pkl"
)
filename3 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_reform.pkl"
)
param_updates4 = {"baseline_spending": True}
filename4 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_reform_baseline_spend.pkl"
)
param_updates5 = {"zeta_K": [1.0], "initial_guess_r_SS": 0.04}
filename5 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_small_open.pkl"
)
param_updates6 = {
    "zeta_K": [0.2, 0.2, 0.2, 1.0, 1.0, 1.0, 0.2],
    "initial_guess_r_SS": 0.10,
}
filename6 = os.path.join(
    CUR_PATH,
    "test_io_data",
    "run_TPI_outputs_baseline_small_open_some_periods.pkl",
)
param_updates7 = {
    "delta_tau_annual": [[0.0]],
    "zeta_K": [0.0],
    "zeta_D": [0.0],
    "initial_guess_r_SS": 0.015,
}
filename7 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_delta_tau0.pkl"
)
param_updates8 = {
    "delta_g_annual": 0.02,
    "alpha_I": [0.01],
    "gamma_g": [0.07],
    "initial_Kg_ratio": 0.15,
    "initial_guess_r_SS": 0.06,
    "initial_guess_TR_SS": 0.03,
}
filename8 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_Kg_nonzero.pkl"
)
param_updates9 = {
    "frisch": 0.41,
    "cit_rate": [[0.21, 0.25, 0.35]],
    "M": 3,
    "I": 3,
    "io_matrix": np.eye(3),
    "epsilon": [1.0, 1.0, 1.0],
    "gamma": [0.3, 0.35, 0.4],
    "gamma_g": [0.1, 0.05, 0.15],
    "alpha_c": [0.2, 0.4, 0.4],
    "c_min": [0.0, 0.0, 0.0],
    "initial_guess_r_SS": 0.11,
    "initial_guess_TR_SS": 0.07,
    "alpha_I": [0.01],
    "initial_Kg_ratio": 0.01,
    "debt_ratio_ss": 1.5,
}
filename9 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_baseline_M3_Kg_nonzero.pkl"
)
alpha_T = np.zeros(50)  # Adjusting the path of transfer spending
alpha_T[0:2] = 0.09
alpha_T[2:10] = 0.09 + 0.01
alpha_T[10:40] = 0.09 - 0.01
alpha_T[40:] = 0.09
alpha_G = np.zeros(7)  # Adjusting the path of non-transfer spending
alpha_G[0:3] = 0.05 - 0.01
alpha_G[3:6] = 0.05 - 0.005
alpha_G[6:] = 0.05
param_updates10 = {
    "start_year": 2023,
    "budget_balance": True,
    "frisch": 0.41,
    "cit_rate": [[0.21, 0.25, 0.35]],
    "M": 3,
    "I": 3,
    "io_matrix": np.eye(3),
    "epsilon": [1.0, 1.0, 1.0],
    "gamma": [0.3, 0.35, 0.4],
    "gamma_g": [0.0, 0.0, 0.0],
    "alpha_c": [0.2, 0.4, 0.4],
    "c_min": [0.0, 0.0, 0.0],
    "initial_guess_r_SS": 0.11,
    "initial_guess_TR_SS": 0.07,
    "debt_ratio_ss": 1.5,
    "alpha_T": alpha_T.tolist(),
    "alpha_G": alpha_G.tolist(),
}
filename10 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_baseline_M3_Kg_zero.pkl"
)
param_updates11 = {
    "start_year": 2023,
    "budget_balance": True,
    "frisch": 0.41,
    "cit_rate": [[0.21, 0.25, 0.35]],
    "M": 3,
    "I": 4,
    "io_matrix": np.array(
        [
            [0.3, 0.3, 0.4],
            [0.6, 0.1, 0.3],
            [0.25, 0.5, 0.25],
            [0.0, 1.0, 0.0],
        ]
    ),
    "epsilon": [1.0, 1.0, 1.0],
    "gamma": [0.3, 0.35, 0.4],
    "gamma_g": [0.0, 0.0, 0.0],
    "alpha_c": [0.2, 0.4, 0.3, 0.1],
    "c_min": [0.0, 0.0, 0.0, 0.0],
    "initial_guess_r_SS": 0.11,
    "initial_guess_TR_SS": 0.07,
    "debt_ratio_ss": 1.5,
    "alpha_T": alpha_T.tolist(),
    "alpha_G": alpha_G.tolist(),
}
filename11 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_baseline_MneI.pkl"
)
param_updates12 = {
    "start_year": 2023,
    "budget_balance": True,
    "frisch": 0.41,
    "cit_rate": [[0.21, 0.25, 0.35]],
    "M": 3,
    "I": 4,
    "io_matrix": np.array(
        [
            [0.3, 0.3, 0.4],
            [0.6, 0.1, 0.3],
            [0.25, 0.5, 0.25],
            [0.0, 1.0, 0.0],
        ]
    ),
    "epsilon": [1.0, 1.0, 1.0],
    "gamma": [0.3, 0.35, 0.4],
    "gamma_g": [0.0, 0.0, 0.0],
    "alpha_c": [0.2, 0.4, 0.3, 0.1],
    "c_min": [0.001, 0.0002, 0.0, 0.0003],
    "initial_guess_r_SS": 0.11,
    "initial_guess_TR_SS": 0.07,
    "debt_ratio_ss": 1.5,
    "alpha_T": alpha_T.tolist(),
    "alpha_G": alpha_G.tolist(),
}
filename12 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_baseline_MneI_cmin.pkl"
)


@pytest.mark.local
@pytest.mark.parametrize(
    "baseline,param_updates,filename",
    [
        (True, param_updates2, filename2),
        (True, {"initial_guess_r_SS": 0.035}, filename1),
        (False, {}, filename3),
        (False, param_updates4, filename4),
        (True, param_updates5, filename5),
        (True, param_updates6, filename6),
        (True, param_updates7, filename7),
        (True, param_updates8, filename8),
        (True, param_updates9, filename9),
        (True, param_updates10, filename10),
        (True, param_updates11, filename11),
        (True, param_updates12, filename12),
    ],
    ids=[
        "Baseline, balanced budget",
        "Baseline",
        "Reform",
        "Reform, baseline spending",
        "Baseline, small open",
        "Baseline, small open some periods",
        "Baseline, delta_tau = 0",
        "Baseline, Kg > 0",
        "Baseline, M=3 non-zero Kg",
        "Baseline, M=3 zero Kg",
        "Baseline, M!=I",
        "Baseline, M!=I, cmin>0",
    ],
)
def test_run_TPI_full_run(
    baseline, param_updates, filename, tmpdir, dask_client
):
    """
    Test TPI.run_TPI function.  Provide inputs to function and
    ensure that output returned matches what it has been before.
    """
    if baseline:
        baseline_dir = os.path.join(tmpdir, "baseline")
        output_base = baseline_dir
    else:
        old_baseline_dir = os.path.join(CUR_PATH, "test_io_data", "OUTPUT")
        ss_vars = utils.safe_read_pickle(
            os.path.join(old_baseline_dir, "SS", "SS_vars.pkl")
        )
        ss_vars_new = {}
        for k, v in ss_vars.items():
            ss_vars_new[SS_VAR_NAME_MAPPING.get(k, k)] = v
        tpi_vars = utils.safe_read_pickle(
            os.path.join(old_baseline_dir, "TPI", "TPI_vars.pkl")
        )
        tpi_vars_new = {}
        for k, v in tpi_vars.items():
            tpi_vars_new[VAR_NAME_MAPPING.get(k, k)] = v
        baseline_dir = os.path.join(tmpdir, "baseline")
        ss_dir = os.path.join(baseline_dir, "SS")
        utils.mkdirs(ss_dir)
        tpi_dir = os.path.join(baseline_dir, "TPI")
        utils.mkdirs(tpi_dir)
        ss_path = os.path.join(baseline_dir, "SS", "SS_vars.pkl")
        with open(ss_path, "wb") as f:
            pickle.dump(ss_vars_new, f)
        tpi_path = os.path.join(baseline_dir, "TPI", "TPI_vars.pkl")
        with open(tpi_path, "wb") as f:
            pickle.dump(tpi_vars_new, f)
        output_base = os.path.join(tmpdir, "reform")

    p = Specifications(
        baseline=baseline,
        baseline_dir=baseline_dir,
        output_base=output_base,
        num_workers=NUM_WORKERS,
    )
    p.update_specifications(param_updates)

    # Need to run SS first to get results
    SS.ENFORCE_SOLUTION_CHECKS = True
    ss_outputs = SS.run_SS(p, client=dask_client)
    # ss_outputs = SS.run_SS(p, client=None)

    if p.baseline:
        utils.mkdirs(os.path.join(p.baseline_dir, "SS"))
        ss_dir = os.path.join(p.baseline_dir, "SS", "SS_vars.pkl")
        with open(ss_dir, "wb") as f:
            pickle.dump(ss_outputs, f)
    else:
        utils.mkdirs(os.path.join(p.output_base, "SS"))
        ss_dir = os.path.join(p.output_base, "SS", "SS_vars.pkl")
        with open(ss_dir, "wb") as f:
            pickle.dump(ss_outputs, f)

    test_dict = TPI.run_TPI(p, client=dask_client)
    expected_dict = utils.safe_read_pickle(filename)
    try:
        expected_dict["r_p"] = expected_dict.pop("r_hh")
        test_dict["euler_savings"] = (
            test_dict["euler_savings"][:, :, :].max(1).max(1)
        )
        test_dict["euler_labor_leisure"] = (
            test_dict["euler_labor_leisure"][:, :, :].max(1).max(1)
        )
    except KeyError:
        pass

    # if old variable names, update keys with VAR_NAME_MAPPING
    if "Y_vec" in expected_dict.keys():
        expected_dict_updated = {}
        for k, v in expected_dict.items():
            expected_dict_updated[VAR_NAME_MAPPING.get(k, k)] = v
        expected_dict = expected_dict_updated

    for k, v in expected_dict.items():
        print("Testing, ", k)
        if np.ndim(v) == 0:  # scalar outputs such as factor
            print("Diff = ", np.abs(test_dict[k] - v))
            continue
        try:
            print(
                "Diff = ",
                np.abs(test_dict[k][: p.T] - v[: p.T]).max(),
            )
        except ValueError:
            print(
                "Diff = ",
                np.abs(test_dict[k][: p.T, :, :] - v[: p.T, :, :]).max(),
            )

    for k, v in expected_dict.items():
        print("Testing, ", k)
        if np.ndim(v) == 0:  # scalar outputs such as factor
            assert np.allclose(test_dict[k], v, rtol=1e-04, atol=1e-04)
            continue
        try:
            print(
                "Diff = ",
                np.abs(test_dict[k][: p.T] - v[: p.T]).max(),
            )
            if np.abs(test_dict[k][: p.T] - v[: p.T]).max() > 1e-5:
                # print the indices where the difference is large
                indices = np.where(
                    np.abs(test_dict[k][: p.T] - v[: p.T]) > 1e-5
                )
                print("Indices with large difference:", indices)
            assert np.allclose(
                test_dict[k][: p.T],
                v[: p.T],
                rtol=1e-04,
                atol=1e-04,
            )
        except ValueError:
            print(
                "Diff = ",
                np.abs(test_dict[k][: p.T, :, :] - v[: p.T, :, :]).max(),
            )
            if np.abs(test_dict[k][: p.T, :, :] - v[: p.T, :, :]).max() > 1e-5:
                # print the indices where the difference is large
                indices = np.where(
                    np.abs(test_dict[k][: p.T, :, :] - v[: p.T, :, :]) > 1e-5
                )
                print("Indices with large difference:", indices)
            assert np.allclose(
                test_dict[k][: p.T, :, :],
                v[: p.T, :, :],
                rtol=1e-04,
                atol=1e-04,
            )


filename1 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_2.pkl"
)
param_updates2 = {"budget_balance": True, "alpha_G": [0.0], "zeta_D": [0.0]}
filename2 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_balanced_budget_2.pkl"
)
filename3 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_reform_2.pkl"
)
param_updates4 = {"baseline_spending": True}
filename4 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_reform_baseline_spend_2.pkl"
)


def _initial_hhwealth_dist():
    """
    An S x J initial distribution of wealth for tests of the initial
    wealth parameters: each cell's share of aggregate wealth, built from
    the steady-state savings of the tests' baseline fixture tilted
    toward older ages, weighted by the period-0 population, and
    normalized to sum to one. Weighting by population makes these shares
    of aggregate wealth (what initial_hhwealth_dist means), so per-capita
    wealth stays close to the steady state and the household problems of
    the cohorts alive at t=0 stay well posed.
    """
    ss_vars = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", "OUTPUT2", "SS", "SS_vars.pkl")
    )
    b_sp1 = np.asarray(ss_vars[SS_VAR_NAME_MAPPING.get("b_sp1", "b_sp1")])
    p = Specifications()
    p.update_specifications(TEST_PARAM_DICT)
    S = b_sp1.shape[0]
    tilt = 1.0 + 0.3 * (np.arange(S) / (S - 1) - 0.5)
    dist = b_sp1 * tilt.reshape(S, 1) * p.omega[0, :, :]
    return (dist / dist.sum()).tolist()


param_updates_iw = {
    "initial_wealth_ratio": 3.0,
    "initial_hhwealth_dist": _initial_hhwealth_dist(),
}
filename_iw = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_initial_wealth.pkl"
)


@pytest.mark.parametrize(
    "baseline,param_updates,filename",
    [
        (True, {}, filename1),
        (False, {}, filename3),
        (True, param_updates_iw, filename_iw),
    ],
    ids=["Baseline", "Reform", "Baseline, initial wealth parameters"],
)
def test_run_TPI(baseline, param_updates, filename, tmpdir, dask_client):
    """
    Test TPI.run_TPI function.  Provide inputs to function and
    ensure that output returned matches what it has been before.
    """
    if baseline:
        baseline_dir = os.path.join(tmpdir, "baseline")
        output_base = baseline_dir
    else:
        # If running reform, used cached baseline results
        old_baseline_dir = os.path.join(CUR_PATH, "test_io_data", "OUTPUT2")
        # map new var names and save to tmpdir
        ss_vars = utils.safe_read_pickle(
            os.path.join(old_baseline_dir, "SS", "SS_vars.pkl")
        )
        ss_vars_new = {}
        for k, v in ss_vars.items():
            ss_vars_new[SS_VAR_NAME_MAPPING.get(k, k)] = v
        tpi_vars = utils.safe_read_pickle(
            os.path.join(old_baseline_dir, "TPI", "TPI_vars.pkl")
        )
        tpi_vars_new = {}
        for k, v in tpi_vars.items():
            tpi_vars_new[VAR_NAME_MAPPING.get(k, k)] = v
        baseline_dir = os.path.join(tmpdir, "baseline")
        ss_dir = os.path.join(baseline_dir, "SS")
        utils.mkdirs(ss_dir)
        tpi_dir = os.path.join(baseline_dir, "TPI")
        utils.mkdirs(tpi_dir)
        ss_path = os.path.join(baseline_dir, "SS", "SS_vars.pkl")
        with open(ss_path, "wb") as f:
            pickle.dump(ss_vars_new, f)
        tpi_path = os.path.join(baseline_dir, "TPI", "TPI_vars.pkl")
        with open(tpi_path, "wb") as f:
            pickle.dump(tpi_vars_new, f)
        output_base = os.path.join(tmpdir, "reform")
    p = Specifications(
        baseline=baseline,
        baseline_dir=baseline_dir,
        output_base=output_base,
        num_workers=NUM_WORKERS,
    )
    test_params = TEST_PARAM_DICT.copy()
    test_params.update(param_updates)
    p.update_specifications(test_params)
    p.maxiter = 2  # this test runs through just two iterations

    # Need to run SS first to get results
    SS.ENFORCE_SOLUTION_CHECKS = False
    # ss_outputs = SS.run_SS(p, client=dask_client)
    ss_outputs = SS.run_SS(p, client=None)

    if p.baseline:
        utils.mkdirs(os.path.join(p.baseline_dir, "SS"))
        ss_dir = os.path.join(p.baseline_dir, "SS", "SS_vars.pkl")
        with open(ss_dir, "wb") as f:
            pickle.dump(ss_outputs, f)
    else:
        utils.mkdirs(os.path.join(p.output_base, "SS"))
        ss_dir = os.path.join(p.output_base, "SS", "SS_vars.pkl")
        with open(ss_dir, "wb") as f:
            pickle.dump(ss_outputs, f)

    TPI.ENFORCE_SOLUTION_CHECKS = False
    test_dict = TPI.run_TPI(p, client=dask_client)
    expected_dict = utils.safe_read_pickle(filename)

    for k, v in expected_dict.items():
        print("Max diff in ", k, " = ")
        if np.ndim(v) == 0:  # scalar outputs such as factor
            print(np.absolute(test_dict[VAR_NAME_MAPPING.get(k, k)] - v))
            continue
        try:
            print(
                np.absolute(
                    test_dict[VAR_NAME_MAPPING.get(k, k)][: p.T] - v[: p.T]
                ).max()
            )
        except ValueError:
            print(
                np.absolute(
                    test_dict[VAR_NAME_MAPPING.get(k, k)][: p.T, :, :]
                    - v[: p.T, :, :]
                ).max()
            )

    for k, v in expected_dict.items():
        if np.ndim(v) == 0:  # scalar outputs such as factor
            assert np.allclose(
                test_dict[VAR_NAME_MAPPING.get(k, k)],
                v,
                rtol=1e-04,
                atol=1e-04,
            )
            continue
        try:
            assert np.allclose(
                test_dict[VAR_NAME_MAPPING.get(k, k)][: p.T],
                v[: p.T],
                rtol=1e-04,
                atol=1e-04,
            )
        except ValueError:
            assert np.allclose(
                test_dict[VAR_NAME_MAPPING.get(k, k)][: p.T, :, :],
                v[: p.T, :, :],
                rtol=1e-04,
                atol=1e-04,
            )


param_updates5 = {"zeta_K": [1.0]}
filename5 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_small_open_2.pkl"
)
param_updates6 = {
    "zeta_K": [0.2, 0.2, 0.2, 1.0, 1.0, 1.0, 0.2],
    "initial_guess_r_SS": 0.10,
}
filename6 = filename = os.path.join(
    CUR_PATH,
    "test_io_data",
    "run_TPI_outputs_baseline_small_open_some_periods_2.pkl",
)
param_updates7 = {
    "delta_tau_annual": [[0.0]],
    "zeta_K": [0.0],
    "zeta_D": [0.0],
    "initial_guess_r_SS": 0.01,
}
filename7 = filename = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_delta_tau0_2.pkl"
)
param_updates8 = {
    "delta_g_annual": 0.02,
    "alpha_I": [0.01],
    "gamma_g": [0.07],
    "initial_Kg_ratio": 0.15,
    "initial_guess_r_SS": 0.06,
    "initial_guess_TR_SS": 0.03,
}
filename8 = os.path.join(
    CUR_PATH, "test_io_data", "run_TPI_outputs_baseline_Kg_nonzero_2.pkl"
)
param_updates10 = {
    "J": 1,
    "lambdas": np.array([1.0]),
    "e": np.ones((40, 1)),
    "beta_annual": [0.96],
    "chi_b": [80],
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1]],
    "wealth_tax_filer": [[1]],
    "eta": np.ones((40, 1)) * (1 / 40),
    "eta_RM": np.ones((40, 1)) * (1 / 40),
    "replacement_rate_adjust": [[1.0]],
    # Collapse J dimension from TEST_PARAM_DICT (J=2) to J=1
    # omega arrays: sum over J (joint distribution marginal)
    "omega": np.array(TEST_PARAM_DICT["omega"]).sum(-1, keepdims=True),
    "omega_SS": np.array(TEST_PARAM_DICT["omega_SS"]).sum(-1, keepdims=True),
    "omega_S_preTP": np.array(TEST_PARAM_DICT["omega_S_preTP"]).sum(
        -1, keepdims=True
    ),
    # rho/imm_rates: same across J, so just take first slice
    "rho": np.array(TEST_PARAM_DICT["rho"])[:, :, 0:1],
    "rho_preTP": np.array(TEST_PARAM_DICT["rho_preTP"])[:, 0:1],
    "imm_rates": np.array(TEST_PARAM_DICT["imm_rates"])[:, :, 0:1],
    "imm_rates_preTP": np.array(TEST_PARAM_DICT["imm_rates_preTP"])[:, 0:1],
}
filename10 = os.path.join(CUR_PATH, "test_io_data", "run_TPI_outputs_J1.pkl")
# Defined Benefits pension system: the first doughnut ring passes t=None
# with method 'TPI_scalar' into pensions.DB_amount, which must treat it
# as period 0; the full time path exercises the 1-, 2-, and 3-dim loops
param_updates11 = {
    "pension_system": "Defined Benefits",
    "alpha_db": [[0.02]],
    "yr_contrib": 35,
    "avg_earn_num_years": 40,
}
filename11 = os.path.join(CUR_PATH, "test_io_data", "run_TPI_outputs_DB.pkl")
# read in mono tax funcs (not age specific)
if sys.version_info[1] < 11:
    dict_params = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", "TxFuncEst_mono_nonage.pkl")
    )
    p = Specifications()
    etr_params = [[None] * p.S] * p.T
    mtrx_params = [[None] * p.S] * p.T
    mtry_params = [[None] * p.S] * p.T
    for s in range(p.S):
        for t in range(p.T):
            if t < p.BW:
                etr_params[t][s] = dict_params["tfunc_etr_params_S"][t][s]
                mtrx_params[t][s] = dict_params["tfunc_mtrx_params_S"][t][s]
                mtry_params[t][s] = dict_params["tfunc_mtry_params_S"][t][s]
            else:
                etr_params[t][s] = dict_params["tfunc_etr_params_S"][-1][s]
                mtrx_params[t][s] = dict_params["tfunc_mtrx_params_S"][-1][s]
                mtry_params[t][s] = dict_params["tfunc_mtry_params_S"][-1][s]
    param_updates9 = {
        "tax_func_type": "mono",
        "etr_params": etr_params,
        "mtrx_params": mtrx_params,
        "mtry_params": mtry_params,
    }
    filename9 = os.path.join(
        CUR_PATH, "test_io_data", "run_TPI_outputs_mono_2.pkl"
    )


if sys.version_info[1] < 11:
    test_list = [
        (True, param_updates2, filename2),
        (True, param_updates5, filename5),
        (True, param_updates6, filename6),
        (True, param_updates7, filename7),
        (True, {}, filename1),
        (False, param_updates4, filename4),
        (True, param_updates8, filename8),
        (True, param_updates9, filename9),
        (True, param_updates11, filename11),
    ]
    id_list = [
        "Baseline, balanced budget",
        "Baseline, small open",
        "Baseline, small open for some periods",
        "Baseline, delta_tau = 0",
        "Baseline",
        "Reform, baseline spending",
        "Baseline, Kg>0",
        "mono tax functions",
        "Baseline, Defined Benefits pension",
    ]
else:
    test_list = [
        (True, param_updates2, filename2),
        (True, param_updates5, filename5),
        (True, param_updates6, filename6),
        (True, param_updates7, filename7),
        (True, {}, filename1),
        (False, param_updates4, filename4),
        (True, param_updates8, filename8),
        (True, param_updates10, filename10),
        (True, param_updates11, filename11),
    ]
    id_list = [
        "Baseline, balanced budget",
        "Baseline, small open",
        "Baseline, small open for some periods",
        "Baseline, delta_tau = 0",
        "Baseline",
        "Reform, baseline spending",
        "Baseline, Kg>0",
        "J=1",
        "Baseline, Defined Benefits pension",
    ]


@pytest.mark.local
@pytest.mark.parametrize(
    "baseline,param_updates,filename",
    test_list,
    ids=id_list,
)
def test_run_TPI_extra(baseline, param_updates, filename, tmpdir, dask_client):
    """
    Test TPI.run_TPI function.  Provide inputs to function and
    ensure that output returned matches what it has been before.
    """
    if baseline:
        baseline_dir = os.path.join(tmpdir, "baseline")
        output_base = baseline_dir
    else:
        old_baseline_dir = os.path.join(CUR_PATH, "test_io_data", "OUTPUT2")
        ss_vars = utils.safe_read_pickle(
            os.path.join(old_baseline_dir, "SS", "SS_vars.pkl")
        )
        ss_vars_new = {}
        for k, v in ss_vars.items():
            ss_vars_new[SS_VAR_NAME_MAPPING.get(k, k)] = v
        tpi_vars = utils.safe_read_pickle(
            os.path.join(old_baseline_dir, "TPI", "TPI_vars.pkl")
        )
        tpi_vars_new = {}
        for k, v in tpi_vars.items():
            tpi_vars_new[VAR_NAME_MAPPING.get(k, k)] = v
        baseline_dir = os.path.join(tmpdir, "baseline")
        ss_dir = os.path.join(baseline_dir, "SS")
        utils.mkdirs(ss_dir)
        tpi_dir = os.path.join(baseline_dir, "TPI")
        utils.mkdirs(tpi_dir)
        ss_path = os.path.join(baseline_dir, "SS", "SS_vars.pkl")
        with open(ss_path, "wb") as f:
            pickle.dump(ss_vars_new, f)
        tpi_path = os.path.join(baseline_dir, "TPI", "TPI_vars.pkl")
        with open(tpi_path, "wb") as f:
            pickle.dump(tpi_vars_new, f)
        output_base = os.path.join(tmpdir, "reform")
    p = Specifications(
        baseline=baseline,
        baseline_dir=baseline_dir,
        output_base=output_base,
        num_workers=NUM_WORKERS,
    )
    test_dict = TEST_PARAM_DICT.copy()
    test_dict.update(param_updates)
    p.update_specifications(test_dict)
    p.maxiter = 2  # this test runs through just two iterations

    # Need to run SS first to get results
    SS.ENFORCE_SOLUTION_CHECKS = False
    ss_outputs = SS.run_SS(p, client=dask_client)

    if p.baseline:
        utils.mkdirs(os.path.join(p.baseline_dir, "SS"))
        ss_path = os.path.join(p.baseline_dir, "SS", "SS_vars.pkl")
        with open(ss_path, "wb") as f:
            pickle.dump(ss_outputs, f)
    else:
        utils.mkdirs(os.path.join(p.output_base, "SS"))
        ss_path = os.path.join(p.output_base, "SS", "SS_vars.pkl")
        with open(ss_path, "wb") as f:
            pickle.dump(ss_outputs, f)

    TPI.ENFORCE_SOLUTION_CHECKS = False
    test_dict = TPI.run_TPI(p, client=dask_client)
    expected_dict = utils.safe_read_pickle(filename)

    # if old variable names, update keys with VAR_NAME_MAPPING
    if "Y_vec" in expected_dict.keys():
        expected_dict_updated = {}
        for k, v in expected_dict.items():
            expected_dict_updated[VAR_NAME_MAPPING.get(k, k)] = v
        expected_dict = expected_dict_updated

    for k, v in expected_dict.items():
        print("Checking ", k)
        if np.ndim(v) == 0:  # scalar outputs such as factor
            print("Diff = ", np.absolute(test_dict[k] - v))
            assert np.allclose(test_dict[k], v, rtol=1e-04, atol=1e-04)
            continue
        try:
            print(
                "Diff = ",
                np.absolute(test_dict[k][: p.T] - v[: p.T]).max(),
            )
            assert np.allclose(
                test_dict[k][: p.T],
                v[: p.T],
                rtol=1e-04,
                atol=1e-04,
            )
        except ValueError:
            print(
                "Diff = ",
                np.absolute(test_dict[k][: p.T, :, :] - v[: p.T, :, :]).max(),
            )
            assert np.allclose(
                test_dict[k][: p.T, :, :],
                v[: p.T, :, :],
                rtol=1e-04,
                atol=1e-04,
            )


@pytest.mark.local
def test_run_TPI_anderson_initial_wealth(tmpdir, dask_client):
    """
    With the initial-wealth anchor (initial_wealth_ratio) and the Anderson
    outer loop, initial household wealth is accelerated with the prices:
    the transition converges with B[0] at the target ratio to Y[0] and
    the goods market cleared.
    """
    baseline_dir = os.path.join(tmpdir, "baseline")
    p = Specifications(
        baseline=True,
        baseline_dir=baseline_dir,
        output_base=baseline_dir,
        num_workers=NUM_WORKERS,
    )
    test_params = TEST_PARAM_DICT.copy()
    test_params.update(param_updates_iw)
    test_params.update({"TPI_outer_method": "anderson", "nu": 0.2})
    p.update_specifications(test_params)
    SS.ENFORCE_SOLUTION_CHECKS = True
    ss_outputs = SS.run_SS(p, client=dask_client)
    utils.mkdirs(os.path.join(p.baseline_dir, "SS"))
    with open(os.path.join(p.baseline_dir, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss_outputs, f)
    tpi = TPI.run_TPI(p, client=dask_client)

    # initial wealth is part of the converged fixed point, so its gap to
    # the target is within the outer loop's tolerance
    assert tpi["B"][0] / tpi["Y"][0] == pytest.approx(
        p.initial_wealth_ratio, rel=p.mindist_TPI
    )
    rc = np.abs(np.asarray(tpi["resource_constraint_error"])[: p.T - 1])
    assert rc.max() < p.RC_TPI


M3_GOV_TPI = {
    "frisch": 0.41,
    "cit_rate": [[0.21, 0.25, 0.35]],
    "M": 3,
    "I": 3,
    "epsilon": [1.0, 1.0, 1.0],
    "gamma": [0.3, 0.35, 0.4],
    "gamma_g": [0.1, 0.05, 0.15],
    "alpha_c": [0.2, 0.4, 0.4],
    "c_min": [0.0, 0.0, 0.0],
    "initial_guess_r_SS": 0.11,
    "initial_guess_TR_SS": 0.07,
    "alpha_I": [0.01],
    "initial_Kg_ratio": 0.01,
    "debt_ratio_ss": 1.5,
    "io_matrix": np.vstack(
        [np.eye(3), [[0.2, 0.5, 0.3], [0.6, 0.0, 0.4]]]
    ).tolist(),
    "TPI_outer_method": "anderson",
    "nu": 0.2,
}


@pytest.mark.local
def test_run_TPI_government_from_industries(tmpdir):
    """
    With government consumption and infrastructure bought from several
    industries, the transition path converges with the Anderson outer
    loop; the goods market of every industry clears in every period, the
    government goods are priced from industry prices, and government
    consumption feeding industry output agrees with the budget's.
    """
    baseline_dir = os.path.join(tmpdir, "baseline")
    p = Specifications(
        baseline=True,
        baseline_dir=baseline_dir,
        output_base=baseline_dir,
        num_workers=1,
    )
    test_params = TEST_PARAM_DICT.copy()
    test_params.update(M3_GOV_TPI)
    p.update_specifications(test_params)
    assert p.G_from_industries
    SS.ENFORCE_SOLUTION_CHECKS = True
    TPI.ENFORCE_SOLUTION_CHECKS = True
    ss_outputs = SS.run_SS(p, client=None)
    utils.mkdirs(os.path.join(p.baseline_dir, "SS"))
    with open(os.path.join(p.baseline_dir, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss_outputs, f)
    tpi = TPI.run_TPI(p, client=None)
    rc = np.abs(np.asarray(tpi["resource_constraint_error"])[: p.T - 1])
    assert rc.max() < p.RC_TPI
    # p_g is reported at the prices the last iteration started from
    # (those of the budget, as p_i is) and p_m after its final update, so
    # they agree to the outer loop's tolerance
    p_m = np.asarray(tpi["p_m"])
    assert np.allclose(
        tpi["p_g"],
        (p_m / p_m[:, -1:]) @ np.array([0.2, 0.5, 0.3]),
        rtol=1e-4,
    )
    assert np.allclose(
        tpi["p_Ig"] * tpi["I_g"], p.alpha_I[: p.T] * tpi["Y"], rtol=1e-8
    )


@pytest.mark.local
@pytest.mark.parametrize("zeta_K", [0.0, 0.1], ids=["closed", "partly open"])
def test_run_TPI_capital_from_industries(tmpdir, zeta_K):
    """
    With private capital goods made by several industries, the transition
    path converges with the Anderson outer loop; every industry's goods
    market clears in every period (including industry M's: the Walras
    check), and the capital good is the numeraire in every period.
    """
    baseline_dir = os.path.join(tmpdir, "baseline")
    p = Specifications(
        baseline=True,
        baseline_dir=baseline_dir,
        output_base=baseline_dir,
        num_workers=1,
    )
    test_params = TEST_PARAM_DICT.copy()
    test_params.update(M3_GOV_TPI)
    test_params["zeta_K"] = [zeta_K]
    test_params["io_matrix"] = test_params["io_matrix"] + [[0.1, 0.3, 0.6]]
    # solve tightly, beyond the 35 iterations of the small test
    # configuration, so the check on the goods markets is meaningful
    test_params["maxiter"] = 250
    test_params["mindist_TPI"] = 1e-5
    p.update_specifications(test_params)
    assert p.K_from_industries
    SS.ENFORCE_SOLUTION_CHECKS = True
    TPI.ENFORCE_SOLUTION_CHECKS = True
    ss_outputs = SS.run_SS(p, client=None)
    utils.mkdirs(os.path.join(p.baseline_dir, "SS"))
    with open(os.path.join(p.baseline_dir, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss_outputs, f)
    tpi = TPI.run_TPI(p, client=None)
    rc = np.abs(np.asarray(tpi["resource_constraint_error"])[: p.T - 1])
    assert rc.max() < p.RC_TPI
    # the capital good is the numeraire in every period
    p_m = np.asarray(tpi["p_m"])[: p.T]
    assert np.allclose(p_m @ np.array([0.1, 0.3, 0.6]), 1.0)


class _ReachedTPILoop(Exception):
    """Sentinel raised in place of the household inner loop."""


def test_run_TPI_serial_no_client(tmpdir, monkeypatch):
    """
    Regression test: TPI.run_TPI(p, client=None) must reach the TPI loop.

    run_TPI used to call ``client.scatter(p, broadcast=True)``
    unconditionally, so passing ``client=None`` raised an
    ``AttributeError`` before the TPI loop was ever entered, making the
    serial fallback inside the loop unreachable.  This test does not
    solve a transition path: it seeds the baseline SS results from the
    cached pickles in ``test_io_data`` and monkeypatches
    ``TPI.inner_loop`` to raise a sentinel, so it asserts only that
    execution gets as far as the first serial household solve.
    """
    # Seed cached baseline SS results so no SS solve is needed
    old_baseline_dir = os.path.join(CUR_PATH, "test_io_data", "OUTPUT2")
    ss_vars = utils.safe_read_pickle(
        os.path.join(old_baseline_dir, "SS", "SS_vars.pkl")
    )
    ss_vars_new = {
        SS_VAR_NAME_MAPPING.get(k, k): v for k, v in ss_vars.items()
    }
    baseline_dir = os.path.join(tmpdir, "baseline")
    utils.mkdirs(os.path.join(baseline_dir, "SS"))
    with open(os.path.join(baseline_dir, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss_vars_new, f)

    p = Specifications(
        baseline=True,
        baseline_dir=baseline_dir,
        output_base=baseline_dir,
        num_workers=1,
    )
    p.update_specifications(TEST_PARAM_DICT.copy())
    p.maxiter = 1

    def mock_inner_loop(*args, **kwargs):
        raise _ReachedTPILoop()

    monkeypatch.setattr(TPI, "inner_loop", mock_inner_loop)

    with pytest.raises(_ReachedTPILoop):
        TPI.run_TPI(p, client=None)


@pytest.mark.local
@pytest.mark.parametrize(
    "system_params,regime_params",
    [
        ({}, {}),
        (
            {
                "pension_system": "Defined Benefits",
                "alpha_db": [[0.02]],
                "yr_contrib": 35,
                "avg_earn_num_years": 30,
            },
            {"alpha_db": 0.015, "avg_earn_num_years": 35, "yr_contrib": 30},
        ),
        (
            {
                "pension_system": "Notional Defined Contribution",
                "tau_p": 0.1,
                "ndc_growth_rate": "LR GDP",
                "dir_growth_rate": "LR GDP",
            },
            {"tau_p": 0.12, "k_ret": 0.3},
        ),
        (
            {
                "pension_system": "Notional Defined Contribution",
                "tau_p": 0.1,
                "ndc_growth_rate": "Curr GDP",
                "ndc_growth_avg_years": 6,
                "dir_growth_rate": "wage bill",
            },
            {"tau_p": 0.12, "k_ret": 0.3},
        ),
    ],
    ids=[
        "US-Style Social Security",
        "Defined Benefits",
        "NDC",
        "NDC growth paths",
    ],
)
def test_run_TPI_pension_regime(
    system_params, regime_params, tmpdir, dask_client
):
    """
    A grandfathered regime that raises the retirement age (and, for the
    DB and NDC systems, changes the benefit formula) runs through the
    time path, and the saved pension benefits start at each cohort's
    own retirement period: later for cohorts the regime covers,
    unchanged for the rest.
    """
    baseline_dir = os.path.join(tmpdir, "baseline")
    p = Specifications(
        baseline=True,
        baseline_dir=baseline_dir,
        output_base=baseline_dir,
        num_workers=NUM_WORKERS,
    )
    test_params = TEST_PARAM_DICT.copy()
    test_params.update(system_params)
    test_params["pension_regimes"] = [
        dict(
            {
                "year": p.start_year + 10,
                "max_age_at_start": 54,
                "retirement_age": 67,
            },
            **regime_params,
        )
    ]
    p.update_specifications(test_params)
    p.maxiter = 2  # two iterations are enough to exercise the paths
    assert len(np.unique(p.retire)) == 2

    SS.ENFORCE_SOLUTION_CHECKS = False
    ss_outputs = SS.run_SS(p, client=None)
    utils.mkdirs(os.path.join(p.baseline_dir, "SS"))
    with open(os.path.join(p.baseline_dir, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss_outputs, f)
    TPI.ENFORCE_SOLUTION_CHECKS = False
    tpi_vars = TPI.run_TPI(p, client=dask_client)
    pension = tpi_vars["pension_benefits"]  # (T, S, J)
    assert pension.shape == (p.T, p.S, p.J)

    def first_paid(t, length):
        # cohort of age S - length in period t, followed until age S - 1
        diag = np.diagonal(pension[t : t + p.S, :, 0], offset=p.S - length)
        retire = np.diagonal(p.retire[t : t + p.S, :], offset=p.S - length)
        s0 = p.S - length
        assert np.all(diag[: retire[-1] - s0] == 0.0)
        assert np.all(diag[retire[-1] - s0 :] > 0.0)
        return int(retire[-1])

    base = int(p.retire[0, 0])
    raised = int(p.retire[-1, 0])
    assert raised > base
    # born after the regime starts, and aged 50 or 60 (in years) when it
    # starts, with two years per period in this S = 40 model
    years_per_period = 80 / p.S
    t_switch = int(10 / years_per_period)
    born_later = first_paid(t_switch + 2, p.S)
    young = first_paid(
        0, p.S - int((50 - 10 - p.starting_age) / years_per_period)
    )
    old = first_paid(
        0, p.S - int((60 - 10 - p.starting_age) / years_per_period)
    )
    assert (born_later, young, old) == (raised, raised, base)


def _fdc_tpi_run(
    tmpdir, tau, baseline_dir=None, enforce=True, updates=None, tag=""
):
    SS.ENFORCE_SOLUTION_CHECKS = True
    TPI.ENFORCE_SOLUTION_CHECKS = enforce
    out = os.path.join(tmpdir, f"OUT_{tau}_{baseline_dir is None}{tag}")
    p = Specifications(
        baseline=baseline_dir is None,
        num_workers=1,
        baseline_dir=baseline_dir or out,
        output_base=out,
    )
    with open(os.path.join(CUR_PATH, "testing_params.json")) as f:
        p.update_specifications(json.load(f))
    p.update_specifications(
        {"fdc_tau": tau, "pension_FOC_linkage": True, **(updates or {})}
    )
    utils.mkdirs(os.path.join(out, "SS"))
    ss = SS.run_SS(p, client=None)
    with open(os.path.join(out, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss, f)
    tp = TPI.run_TPI(p, client=None)
    utils.mkdirs(os.path.join(out, "TPI"))
    with open(os.path.join(out, "TPI", "TPI_vars.pkl"), "wb") as f:
        pickle.dump(tp, f)
    return ss, tp, out


@pytest.mark.local
def test_run_TPI_funded_defined_contribution(tmpdir):
    """
    The time path solves with the funded defined contribution pillar,
    both in a baseline that starts from steady-state FDC holdings and
    in a reform that introduces the pillar from a baseline without it
    (all accounts start empty). The fund's assets converge to the
    steady state.
    """
    ss, tp, base_out = _fdc_tpi_run(tmpdir, 0.05)
    assert np.abs(tp["resource_constraint_error"]).max() < 1e-4
    assert tp["F"][0] > 0
    assert np.isclose(tp["F"][-1], ss["F"], rtol=1e-3)
    # a reform introducing FDC, from a baseline without it (that
    # baseline's own path is not checked: with testing_params.json it
    # misses RC_TPI by a little on master too)
    _, _, no_fdc_out = _fdc_tpi_run(tmpdir, 0.0, enforce=False)
    ss_r, tp_r, _ = _fdc_tpi_run(tmpdir, 0.05, baseline_dir=no_fdc_out)
    assert np.abs(tp_r["resource_constraint_error"]).max() < 1e-4
    assert tp_r["F"][0] == 0.0
    assert np.isclose(tp_r["F"][-1], ss_r["F"], rtol=1e-3)


@pytest.mark.local
def test_run_TPI_fdc_introduced_for_younger_cohorts(tmpdir):
    """
    A reform that introduces funded defined contribution accounts only
    for cohorts aged 40 or younger in the start year (through
    pension_regimes): older cohorts never contribute, younger working
    cohorts contribute from the first period, the fund starts empty,
    and the path solves and converges to the reform steady state.
    """
    _, _, no_fdc_out = _fdc_tpi_run(tmpdir, 0.0, enforce=False)
    p0 = Specifications()
    regimes = [
        {"year": p0.start_year, "max_age_at_start": 40, "fdc_tau": 0.05}
    ]
    ss, tp, _ = _fdc_tpi_run(
        tmpdir,
        0.0,
        baseline_dir=no_fdc_out,
        updates={"pension_regimes": regimes},
        tag="_regimes",
    )
    assert np.abs(tp["resource_constraint_error"]).max() < 1e-4
    assert tp["F"][0] == 0.0
    assert np.isclose(tp["F"][-1], ss["F"], rtol=1e-3)
    # with S = 40 model periods, a period is two years and age 40 is
    # model age 10
    contrib0 = tp["fdc_contrib"][0]
    assert np.all(contrib0[11:] == 0.0)
    assert np.all(contrib0[:11] > 0.0)


@pytest.mark.local
def test_run_TPI_fdc_from_payroll_by_income_group(tmpdir):
    """
    A reform that introduces funded defined contribution accounts paid
    for by the government (fdc_from_payroll), with the highest lifetime
    income group left out (a rate of zero for it in pension_regimes):
    the path solves and converges to the reform steady state, the
    government's payment to the fund equals the contributions credited
    in each period, and the group left out holds no account.
    """
    _, _, no_fdc_out = _fdc_tpi_run(tmpdir, 0.0, enforce=False)
    p0 = Specifications()
    with open(os.path.join(CUR_PATH, "testing_params.json")) as f:
        p0.update_specifications(json.load(f))
    rates = [0.05] * (p0.J - 1) + [0.0]
    regimes = [{"year": p0.start_year, "fdc_tau": rates}]
    ss, tp, _ = _fdc_tpi_run(
        tmpdir,
        0.0,
        baseline_dir=no_fdc_out,
        updates={
            "pension_regimes": regimes,
            "fdc_from_payroll": True,
            "pension_FOC_linkage": False,
        },
        tag="_payroll",
    )
    assert np.abs(tp["resource_constraint_error"]).max() < 1e-4
    assert tp["F"][0] == 0.0
    assert np.isclose(tp["F"][-1], ss["F"], rtol=1e-3)
    T = tp["fdc_contrib"].shape[0]
    assert np.allclose(
        tp["fdc_payroll_transfer"],
        (tp["fdc_contrib"] * p0.omega[:T]).sum((1, 2)),
    )
    assert np.all(tp["fdc_payroll_transfer"] > 0.0)
    assert np.all(tp["fdc_contrib"][:, :, -1] == 0.0)
    assert np.all(tp["fdc_holdings"][:, :, -1] == 0.0)
    assert tp["fdc_contrib"][:, :, 0].sum() > 0.0


def _check_fdc_fund_reserve_path(tp, ss, p_growth, tG1):
    """
    The FDC fund reserve follows its flow identity in every period, is
    paid out at the end of period tG1 - 1, and is zero from tG1 on, when
    the spread goes to the government each period, as in the steady
    state (which holds no reserve).
    """
    Z = tp["fdc_fund_reserves"]
    revenue, transfer = tp["fdc_fund_revenue"], tp["fdc_fund_transfer"]
    assert ss["fdc_fund_reserves"] == 0.0
    assert np.all(revenue >= 0.0) and np.all(transfer >= 0.0)
    Z_next = np.append(Z[1:], 0.0)
    # the reserve is computed with the r_p of the last iteration, and the
    # output r_p is updated once more, so they differ by the convergence
    # tolerance
    assert np.allclose(
        p_growth * Z_next,
        (1 + tp["r_p"][: len(Z)]) * Z + tp["fdc_spread"] - revenue + transfer,
        atol=1e-6,
    )
    assert np.all(Z[tG1:] == 0.0)
    assert np.allclose(revenue[tG1:] - transfer[tG1:], tp["fdc_spread"][tG1:])


@pytest.mark.local
def test_run_TPI_fdc_return_wedge(tmpdir):
    """
    The time path solves with a wedge between r_p and the FDC return.
    The FDC fund reserve starts at zero (the steady state holds none),
    accumulates the spread until the budget closure rule begins in
    period tG1, is then paid to the government, and is zero from then
    on, both in a baseline and in a reform that introduces the pillar
    (with the reserve capped at 0.2 of GDP). The spread is the wedge
    times the owed balances, the reserve follows its flow identity, and
    the resource constraint holds.
    """
    p = Specifications(baseline=True, num_workers=1)
    with open(os.path.join(CUR_PATH, "testing_params.json")) as f:
        p.update_specifications(json.load(f))
    T, tG1 = p.T, p.tG1
    growth = (1.0 + np.hstack((p.g_n[: T - 1], p.g_n_ss))) * np.exp(p.g_y)
    wedge = {"r_fdc_wedge": [0.01]}
    ss, tp, _ = _fdc_tpi_run(tmpdir, 0.05, updates=wedge, tag="_wedge")
    assert np.abs(tp["resource_constraint_error"]).max() < 1e-4
    assert np.allclose(tp["fdc_spread"], 0.01 * tp["F"], rtol=1e-8)
    assert tp["fdc_fund_reserves"][0] == 0.0
    assert np.all(tp["fdc_fund_reserves"][1:tG1] > 0.0)
    _check_fdc_fund_reserve_path(tp, ss, growth, tG1)
    # a reform introducing the pillar with a wedge, with the reserve
    # capped at 0.2 of GDP
    _, _, no_fdc_out = _fdc_tpi_run(tmpdir, 0.0, enforce=False)
    ss_r, tp_r, _ = _fdc_tpi_run(
        tmpdir,
        0.05,
        baseline_dir=no_fdc_out,
        updates={**wedge, "fdc_fund_reserve_max_GDPratio": 0.2},
        tag="_wedge",
    )
    assert np.abs(tp_r["resource_constraint_error"]).max() < 1e-4
    assert tp_r["fdc_fund_reserves"][0] == 0.0
    assert ss_r["fdc_fund_revenue"] > 0.0
    _check_fdc_fund_reserve_path(tp_r, ss_r, growth, tG1)


def _stuck_residual(x):
    # f(x) = x^3 - 2x + 2 has its only real root near x = -1.77. From
    # x = 0, Newton steps cycle between 0 and 1 and Levenberg-Marquardt
    # stops at the local minimum of f^2 near x = 0.82, which is not a root.
    return np.array([x[0] ** 3 - 2.0 * x[0] + 2.0])


@pytest.mark.parametrize("method", ["hybr", "lm"])
def test_retry_root_if_failed_fresh_start(method):
    """
    A household problem stuck at a point that is not a root, from the
    previous iteration's solution, is re-solved from the fresh starting
    point; without one, the best stuck result is returned.
    """
    p = SimpleNamespace(FOC_root_method=method, mindist_TPI=1e-10)
    x0 = [0.0]
    first = TPI.opt.root(_stuck_residual, x0, method=method)
    assert np.abs(first.fun).max() > 0.1
    stuck = TPI._retry_root_if_failed(first, _stuck_residual, x0, (), p)
    assert np.abs(stuck.fun).max() > 0.1
    fixed = TPI._retry_root_if_failed(
        first, _stuck_residual, x0, (), p, fresh_x0=[-2.0]
    )
    assert np.abs(fixed.fun).max() < 1e-10
    assert np.isclose(fixed.x[0], -1.7692923542386314)


def test_retry_root_if_failed_converged_untouched():
    """A converged result is returned as is, without any retry."""
    p = SimpleNamespace(FOC_root_method="hybr", mindist_TPI=1e-10)
    sol = TPI.opt.root(_stuck_residual, [-2.0], method="hybr")
    assert (
        TPI._retry_root_if_failed(
            sol, _stuck_residual, [-2.0], (), p, fresh_x0=[0.0]
        )
        is sol
    )


def test_run_TPI_steady_state_is_fixed_point(tmpdir, monkeypatch):
    """
    With several industries, nothing varying over time, and the economy
    starting at the steady state, the transition path stays at the steady
    state: its equations and starting guesses agree with the steady
    state's. A starting guess for the wage and interest rate built from
    the aggregates with the last industry's factor shares fails this.
    """
    baseline_dir = os.path.join(tmpdir, "baseline")
    p = Specifications(
        baseline=True,
        baseline_dir=baseline_dir,
        output_base=baseline_dir,
        num_workers=1,
    )
    test_params = TEST_PARAM_DICT.copy()
    test_params.update(
        {
            "frisch": 0.41,
            "cit_rate": [[0.21, 0.25, 0.35]],
            "M": 3,
            "I": 3,
            "epsilon": [1.0, 1.0, 1.0],
            "gamma": [0.3, 0.35, 0.4],
            "gamma_g": [0.1, 0.05, 0.15],
            "alpha_c": [0.2, 0.4, 0.4],
            "c_min": [0.0, 0.0, 0.0],
            "initial_guess_r_SS": 0.11,
            "initial_guess_TR_SS": 0.07,
            "alpha_I": [0.01],
            "initial_Kg_ratio": 0.01,
            "debt_ratio_ss": 1.5,
            "io_matrix": np.eye(3).tolist(),
            "constant_demographics": True,
            "maxiter": 2,
        }
    )
    p.update_specifications(test_params)
    # tax functions that do not vary over time
    for name in ("etr_params", "mtrx_params", "mtry_params"):
        x = getattr(p, name)
        for t in range(len(x)):
            x[t] = x[-1]
    monkeypatch.setattr(SS, "ENFORCE_SOLUTION_CHECKS", False)
    monkeypatch.setattr(TPI, "ENFORCE_SOLUTION_CHECKS", False)
    ss = SS.run_SS(p, client=None)
    utils.mkdirs(os.path.join(p.baseline_dir, "SS"))
    with open(os.path.join(p.baseline_dir, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss, f)
    # start at the steady state: debt, public capital and government
    # consumption at their steady-state values
    p.update_specifications(
        {
            "initial_debt_ratio": float(ss["D"] / ss["Y"]),
            "initial_Kg_ratio": float(ss["K_g"] / ss["Y"]),
            "initial_foreign_debt_ratio": float(ss["D_f"] / ss["D"]),
            "alpha_G": [float(ss["G"] / ss["Y"])],
        }
    )
    tpi = TPI.run_TPI(p, client=None)
    for k in ["r", "w", "r_p", "B", "L", "K", "D", "Y", "BQ", "TR"]:
        assert np.allclose(
            np.asarray(tpi[k])[: p.T], ss[k], rtol=1e-6, atol=1e-9
        ), k
    assert np.allclose(np.asarray(tpi["p_m"])[: p.T], ss["p_m"], rtol=1e-6)


def test_run_TPI_nan_distance_not_converged(tmpdir, monkeypatch):
    """
    A transition whose distance is not finite (NaN) is not converged: the
    loop stops after two such iterations instead of running to maxiter,
    and the solution check fails with a message saying so.
    """
    p = Specifications(
        baseline=True, num_workers=1, baseline_dir=tmpdir, output_base=tmpdir
    )
    with open(os.path.join(CUR_PATH, "testing_params.json")) as f:
        p.update_specifications(json.load(f))
    p.update_specifications({"maxiter": 10})
    ss = SS.run_SS(p, client=None)
    utils.mkdirs(os.path.join(tmpdir, "SS"))
    with open(os.path.join(tmpdir, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss, f)
    # earlier tests in this module turn the solution checks off
    monkeypatch.setattr(TPI, "ENFORCE_SOLUTION_CHECKS", True)
    monkeypatch.setattr(
        TPI.utils,
        "pct_diff_func",
        lambda simul, data: np.full(np.shape(simul), np.nan),
    )
    # count the iterations through the stall check, called once each
    calls = []
    diagnose_stall = TPI.solvers.diagnose_stall

    def counted(*args, **kwargs):
        calls.append(1)
        return diagnose_stall(*args, **kwargs)

    monkeypatch.setattr(TPI.solvers, "diagnose_stall", counted)
    with pytest.raises(RuntimeError, match="distance is not finite"):
        TPI.run_TPI(p, client=None)
    assert len(calls) == 1


TRADE_ROWS_K = [[0.2, 0.5, 0.3], [0.6, 0.0, 0.4], [0.1, 0.3, 0.6]]
TRADE_SHARES = dict(
    import_shares=[0.1, 0.05, 0.15, 0.2], export_shares=[0.5, 0.3, 0.2]
)


def _trade_specs(out_dir, baseline=True, baseline_dir=None, **updates):
    """A three-industry model with constant demographics and tax
    functions, for the trade tests."""
    p = Specifications(
        baseline=baseline,
        baseline_dir=out_dir if baseline_dir is None else baseline_dir,
        output_base=out_dir,
        num_workers=1,
    )
    test_params = TEST_PARAM_DICT.copy()
    test_params.update(M3_GOV_TPI)
    test_params["io_matrix"] = np.eye(3).tolist() + TRADE_ROWS_K
    test_params["zeta_K"] = [0.1]
    test_params["constant_demographics"] = True
    test_params.update(updates)
    p.update_specifications(test_params)
    for name in ("etr_params", "mtrx_params", "mtry_params"):
        x = getattr(p, name)
        for t in range(len(x)):
            x[t] = x[-1]
    return p


def _save_ss(p, ss):
    utils.mkdirs(os.path.join(p.output_base, "SS"))
    with open(os.path.join(p.output_base, "SS", "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss, f)


def _start_at_ss(p, ss, debt_scale=1.0, **updates):
    """Initial conditions at the steady state (debt scaled)."""
    p.update_specifications(
        {
            "initial_debt_ratio": debt_scale * float(ss["D"] / ss["Y"]),
            "initial_Kg_ratio": float(ss["K_g"] / ss["Y"]),
            "initial_foreign_debt_ratio": float(ss["D_f"] / ss["D"]),
            "alpha_G": [float(ss.get("p_g", 1.0) * ss["G"] / ss["Y"])],
            **updates,
        }
    )


@pytest.mark.local
@pytest.mark.parametrize(
    "updates,force_trade",
    [
        (dict(TRADE_SHARES), False),
        (dict(import_shares=[0.0] * 4, export_shares=[0.0, 0.0, 1.0]), True),
        (dict(TRADE_SHARES, zeta_K=[0.0]), False),
        (dict(TRADE_SHARES, fixed_exports=[[0.0, 0.02, 0.0]]), False),
    ],
    ids=[
        "imports and exports",
        "trade code path, no imports",
        "closed economy",
        "fixed exports",
    ],
)
def test_run_TPI_steady_state_is_fixed_point_trade(
    tmpdir, monkeypatch, updates, force_trade
):
    """
    With foreign trade by industry, the steady state clears every
    industry's market, exports by industry are worth total exports, and
    one iteration of the transition path from the steady state returns
    it. With no imports and all exports from industry M, the trade code
    path gives the same steady state as the model without it.
    """
    monkeypatch.setattr(SS, "ENFORCE_SOLUTION_CHECKS", False)
    monkeypatch.setattr(TPI, "ENFORCE_SOLUTION_CHECKS", False)
    p = _trade_specs(os.path.join(tmpdir, "baseline"), maxiter=2, **updates)
    if force_trade:
        # the trade code path, also when the parameters do not need it
        p.trade_by_industry = True
    assert p.trade_by_industry
    ss = SS.run_SS(p, client=None)
    assert np.abs(ss["resource_constraint_error"]).max() < 1e-6
    # exports by industry are worth total exports
    X_m = aggr.get_exports_by_industry(ss["X"], ss["p_m"], p, "SS")
    assert np.isclose((ss["p_m"] * X_m).sum(), ss["X"], rtol=1e-10)
    if force_trade:
        p0 = copy.deepcopy(p)
        p0.trade_by_industry = False
        ss0 = SS.run_SS(p0, client=None)
        for k in ["r", "w", "Y", "K", "K_f", "C", "G"]:
            assert np.allclose(ss[k], ss0[k], rtol=1e-6, atol=1e-9), k
        assert np.allclose(ss["Y_m"], ss0["Y_m"], rtol=1e-6)
    _save_ss(p, ss)
    _start_at_ss(p, ss)
    if force_trade:
        p.trade_by_industry = True
    tpi = TPI.run_TPI(p, client=None)
    for k in ["r", "w", "r_p", "B", "L", "K", "D", "Y", "BQ", "TR"]:
        assert np.allclose(
            np.asarray(tpi[k])[: p.T], ss[k], rtol=1e-6, atol=1e-9
        ), k
    assert np.allclose(np.asarray(tpi["p_m"])[: p.T], ss["p_m"], rtol=1e-6)
    assert np.abs(tpi["resource_constraint_error"]).max() < 1e-5
    assert np.allclose(tpi["X"], ss["X"], rtol=1e-6, atol=1e-6 * ss["Y"])


@pytest.mark.local
def test_run_TPI_trade_off_steady_state(tmpdir, monkeypatch):
    """
    With foreign trade by industry and the economy starting away from the
    steady state (more government debt), the transition path converges
    with Anderson as the outer update, every industry's market clears,
    and exports move along the path.
    """
    monkeypatch.setattr(SS, "ENFORCE_SOLUTION_CHECKS", False)
    monkeypatch.setattr(TPI, "ENFORCE_SOLUTION_CHECKS", True)
    p = _trade_specs(os.path.join(tmpdir, "baseline"), **TRADE_SHARES)
    ss = SS.run_SS(p, client=None)
    _save_ss(p, ss)
    _start_at_ss(
        p, ss, debt_scale=1.2, TPI_outer_method="anderson", nu=0.2, maxiter=250
    )
    assert p.trade_by_industry
    tpi = TPI.run_TPI(p, client=None)
    assert np.abs(tpi["resource_constraint_error"]).max() < 1e-4
    assert np.ptp(tpi["X"][:20]) > 1e-4
    assert np.allclose(tpi["X"][-1], ss["X"], rtol=1e-3)


@pytest.mark.local
def test_run_TPI_reform_turns_trade_on(tmpdir, monkeypatch):
    """
    A reform that turns on foreign trade by industry from a baseline
    without it: the reform's steady state starts exports as a baseline
    does (the baseline has no exports unknown) and solves, and its
    transition from the baseline's start converges with Anderson with
    every industry's market clearing.
    """
    monkeypatch.setattr(SS, "ENFORCE_SOLUTION_CHECKS", False)
    monkeypatch.setattr(TPI, "ENFORCE_SOLUTION_CHECKS", False)
    base_dir = os.path.join(tmpdir, "baseline")
    p = _trade_specs(base_dir, maxiter=2)
    assert not p.trade_by_industry
    ss = SS.run_SS(p, client=None)
    _save_ss(p, ss)
    _start_at_ss(p, ss)
    TPI.run_TPI(p, client=None)
    assert "X" not in ss
    reform_dir = os.path.join(tmpdir, "reform")
    p_r = _trade_specs(
        reform_dir, baseline=False, baseline_dir=base_dir, **TRADE_SHARES
    )
    _start_at_ss(p_r, ss, TPI_outer_method="anderson", nu=0.2, maxiter=250)
    assert p_r.trade_by_industry
    ss_r = SS.run_SS(p_r, client=None)
    assert np.abs(ss_r["resource_constraint_error"]).max() < 1e-6
    assert "X" in ss_r
    _save_ss(p_r, ss_r)
    monkeypatch.setattr(TPI, "ENFORCE_SOLUTION_CHECKS", True)
    tpi_r = TPI.run_TPI(p_r, client=None)
    assert np.abs(tpi_r["resource_constraint_error"]).max() < 1e-4
