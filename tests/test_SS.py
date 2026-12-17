"""
Test of steady-state module
"""

import multiprocessing
from distributed import Client, LocalCluster
import pytest
import numpy as np
import scipy.optimize as opt
import os
import pickle
import json
from ogcore import SS, utils, aggregates
from ogcore.parameters import Specifications
from ogcore import firm

CUR_PATH = os.path.abspath(os.path.dirname(__file__))
NUM_WORKERS = min(multiprocessing.cpu_count(), 7)

VAR_NAME_MAPPING = {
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


@pytest.fixture(scope="module")
def dask_client():
    cluster = LocalCluster(n_workers=NUM_WORKERS, threads_per_worker=2)
    client = Client(cluster)
    yield client
    # teardown
    client.close()
    cluster.close()


input_tuple = utils.safe_read_pickle(
    os.path.join(CUR_PATH, "test_io_data", "SS_fsolve_inputs.pkl")
)
bssmat, nssmat, TR_ss, factor_ss = input_tuple
# Parameterize the baseline, closed econ case
p1 = Specifications(baseline=True)
p1.update_specifications({"zeta_D": [0.0], "zeta_K": [0.0]})
guesses1 = np.array(
    [0.06, 1.1, 0.2, 0.016, 0.02, 0.02, 0.01, 0.01, 0.02, 0.003, -0.07, 0.051]
)
args1 = (bssmat, nssmat, None, None, None, None, p1, None)
expected1 = np.array(
    [
        -0.03640424626041604,
        -0.03002637958804053,
        0.2262064580426968,
        0.0,
        1.4598033016971916,
        -0.00161369,
        -0.01822709,
        -0.01675017,
        0.006676,
        0.0104632,
        -0.01955018,
        -0.00296457,
        0.13138229715274724,
        0.1237126490720427,
    ]
)
# Parameterize the reform, closed econ case
p2 = Specifications(baseline=False)
p2.update_specifications({"zeta_D": [0.0], "zeta_K": [0.0]})
guesses2 = np.array(
    [0.06, 1.1, 0.2, 0.016, 0.02, 0.02, 0.01, 0.01, 0.02, 0.003, -0.07]
)
args2 = (bssmat, nssmat, None, None, None, 0.51, p2, None)
expected2 = np.array(
    [
        -0.0389819118896058,
        -0.03275578110093917,
        0.253354429177328,
        0.0,
        1.4764069856763156,
        -0.00165626,
        -0.01503618,
        -0.01407456,
        0.00661677,
        0.01038606,
        -0.01932943,
        -0.00294703,
        0.132876628710868,
    ]
)
# Parameterize the reform, closed econ, baseline spending case
p3 = Specifications(baseline=False)
p3.update_specifications(
    {"zeta_D": [0.0], "zeta_K": [0.0], "baseline_spending": True}
)
guesses3 = np.array(
    [0.06, 1.1, 0.2, 0.016, 0.02, 0.02, 0.01, 0.01, 0.02, 0.003, -0.07]
)
args3 = (bssmat, nssmat, 0.13, 0.0, 0.0, 0.51, p3, None)
expected3 = np.array(
    [
        -0.042611174492217574,
        -0.03660486260948588,
        0.2942852551844308,
        0.0,
        0.43144008183325194,
        0.0044546,
        0.00790648,
        0.01043014,
        0.00872496,
        0.01242235,
        0.00952339,
        -0.00284511,
        0.0,
    ]
)
# Parameterize the baseline, partial open economy case (default)
p4 = Specifications(baseline=True)
guesses4 = np.array(
    [0.06, 1.1, 0.2, 0.016, 0.02, 0.02, 0.01, 0.01, 0.02, 0.003, -0.07, 0.051]
)
args4 = (bssmat, nssmat, None, None, None, None, p4, None)
expected4 = np.array(
    [
        -0.04501723939772713,
        -0.039160814474571426,
        0.32336315872334676,
        0.0,
        1.5404736783359936,
        -0.00173474,
        0.00199568,
        0.00591891,
        0.00653568,
        0.01029101,
        0.0075058,
        0.00325183,
        0.13864263105023944,
        0.10922623253142945,
    ]
)
# Parameterize the baseline, small open econ case
p5 = Specifications(baseline=True)
p5.update_specifications({"zeta_D": [0.0], "zeta_K": [1.0]})
guesses5 = np.array(
    [0.06, 1.1, 0.2, 0.016, 0.02, 0.02, 0.01, 0.01, 0.02, 0.003, -0.07, 0.051]
)
args5 = (bssmat, nssmat, None, None, None, 0.51, p5, None)
expected5 = np.array(
    [
        -0.02690768327226259,
        -0.019999999999999962,
        0.1376969417785776,
        0.0,
        1.44721176202231,
        -0.00148021,
        0.00239001,
        0.00638136,
        0.00683071,
        0.01065305,
        0.00799657,
        0.00336337,
        0.1302490585820079,
        0.11156343085283874,
    ]
)
# Parameterize the baseline closed economy, delta tau = 0 case
p6 = Specifications(baseline=True)
p6.update_specifications(
    {"zeta_D": [0.0], "zeta_K": [0.0], "delta_tau_annual": [[0.0]]}
)
guesses6 = np.array(
    [0.06, 1.1, 0.2, 0.016, 0.02, 0.02, 0.01, 0.01, 0.02, 0.003, -0.07, 0.051]
)
args6 = (bssmat, nssmat, None, None, None, None, p6, None)
expected6 = np.array(
    [
        -0.051097905293268894,
        -0.047817638192649635,
        0.42739129061380643,
        0.0,
        1.5904342991581968,
        -0.00187832,
        0.00177827,
        0.00566193,
        0.00637141,
        0.01008918,
        0.00723656,
        0.00319034,
        0.1431390869242377,
        0.10614753083674845,
    ]
)
p7 = Specifications(baseline=True)
p7.update_specifications(
    {
        "M": 4,
        "I": 4,
        "io_matrix": np.eye(4),
        "alpha_c": [0.1, 0.5, 0.3, 0.1],
        "c_min": [0.0, 0.0, 0.0, 0.0],
        "epsilon": [1.0, 1.0, 1.0, 1.0],
        "gamma": [0.3, 0.4, 0.35, 0.45],
        "gamma_g": [0.0, 0.0, 0.0, 0.0],
    }
)
guesses7 = np.array(
    [0.06, 1.1, 0.2, 0.016, 0.02, 0.02, 0.01, 0.01, 0.02, 0.003, -0.07, 0.051]
)
args7 = (bssmat, nssmat, None, None, None, None, p7, None)
expected7 = np.array(
    [
        -0.016956878861903266,
        -0.010723262033649317,
        0.15051083264043585,
        0.4301155144381297,
        0.13869487942169645,
        0.2831623880617331,
        0.0,
        1.7276574818948547,
        0.00029269028724589197,
        0.00490462085745055,
        0.0093831769693025,
        0.008808226632638623,
        0.013137546646491074,
        0.010606334024308876,
        0.003948679659176419,
        0.15548917337053692,
        0.0727982554774049,
    ]
)


@pytest.mark.parametrize(
    "guesses,args,expected",
    [
        (guesses1, args1, expected1),
        (guesses2, args2, expected2),
        (guesses3, args3, expected3),
        (guesses4, args4, expected4),
        (guesses5, args5, expected5),
        (guesses6, args6, expected6),
        (guesses7, args7, expected7),
    ],
    ids=[
        "Baseline, Closed",
        "Reform, Closed",
        "Reform, Baseline spending=True, Closed",
        "Baseline, Partial Open",
        "Baseline, Small Open",
        "Baseline, Closed, delta_tau = 0",
        "Baseline, M=4",
    ],
)
def test_SS_fsolve(tmpdir, guesses, args, expected):
    """
    Test SS.SS_fsolve function.  Provide inputs to function and
    ensure that output returned matches what it has been before.
    """
    # args =
    bssmat, nssmat, TR_ss, Ig_baseline, FA_baseline, factor_ss, p, client = (
        args
    )
    p.baseline_dir = tmpdir
    p.output_base = tmpdir

    # take old format for guesses and put in new format
    r_p = guesses[0]
    r = guesses[0]
    w = firm.get_w_from_r(r_p, p, "SS")
    p_m = np.ones(p.M)

    if p.baseline:
        BQ = guesses[3:-2]
        TR = guesses[-2]
        factor = guesses[-1]
        Y = TR / p.alpha_T[-1]
    else:
        BQ = guesses[3:-1]
        TR = guesses[-1]
        if p.baseline_spending:
            TR = TR_ss
            Y = guesses[2]
        else:
            Y = TR / p.alpha_T[-1]
    if p.baseline:
        new_guesses = [r_p, r, w] + list(p_m) + [Y] + list(BQ) + [TR, factor]
    else:
        new_guesses = [r_p, r, w] + list(p_m) + [Y] + list(BQ) + [TR]

    test_list = SS.SS_fsolve(new_guesses, *args)
    print("Test list = ", test_list)

    assert np.allclose(
        np.hstack(np.array(test_list)), np.array(expected), atol=5e-4
    )


# Parameterize baseline, partially open econ case (default)
param_updates1 = {}
filename1 = "SS_solver_outputs_baseline.pkl"
# Parameterize baseline, balanced budget case
param_updates2 = {"budget_balance": True, "alpha_G": [0.0]}
filename2 = "SS_solver_outputs_baseline_budget_balance.pkl"
# Parameterize the reform, baseline spending case
param_updates3 = {"baseline_spending": True}
filename3 = "SS_solver_outputs_reform_baseline_spending.pkl"
# Parameterize the baseline, small open econ case
param_updates4 = {"zeta_K": [1.0], "initial_guess_r_SS": 0.10}
filename4 = "SS_solver_outputs_baseline_small_open.pkl"


# Note that changing the order in which these tests are run will cause
# failures for the baseline spending=True tests which depend on the
# output of the baseline run just prior
@pytest.mark.parametrize(
    "baseline,param_updates,filename",
    [
        (True, param_updates1, filename1),
        (True, param_updates2, filename2),
        (False, param_updates3, filename3),
        (True, param_updates4, filename4),
    ],
    ids=[
        "Baseline",
        "Baseline, budget balance",
        "Reform, baseline spending=True",
        "Baseline, small open",
    ],
)
def test_SS_solver(baseline, param_updates, filename, dask_client):
    # Test SS.SS_solver function.  Provide inputs to function and
    # ensure that output returned matches what it has been before.
    p = Specifications(baseline=baseline, num_workers=NUM_WORKERS)
    p.update_specifications(param_updates)
    p.frac_tax_payroll = np.zeros(p.frac_tax_payroll.shape)
    p.output_base = CUR_PATH
    b_guess = np.ones((p.S, p.J)) * 0.07
    n_guess = np.ones((p.S, p.J)) * 0.35 * p.ltilde
    if p.zeta_K[-1] == 1.0:
        rguess = p.world_int_rate[-1]
    else:
        rguess = 0.06483431412921253
    r_p_guess = rguess
    wguess = firm.get_w_from_r(rguess, p, "SS")
    TRguess = 0.05738932081035772
    factorguess = 139355.1547340256
    BQguess = aggregates.get_BQ(rguess, b_guess, None, p, "SS", False)
    Yguess = 0.6376591201150815
    p_m_guess = np.ones(p.M)

    # for Ig_baseline and FA_baseline args
    if p.baseline_spending:
        Ig_baseline = 0.0  # tests only have zero infrastructure
        FA_baseline = 0.0  # and zero foreign aid
    else:
        Ig_baseline = None
        FA_baseline = None

    test_dict = SS.SS_solver(
        b_guess,
        n_guess,
        r_p_guess,
        rguess,
        wguess,
        p_m_guess,
        Yguess,
        BQguess,
        TRguess,
        Ig_baseline,
        FA_baseline,
        factorguess,
        p,
        dask_client,
        False,
    )

    expected_dict = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", filename)
    )

    for k, v in expected_dict.items():
        print("Testing ", k)
        print("diff = ", np.abs(test_dict[VAR_NAME_MAPPING[k]] - v).max())

    for k, v in expected_dict.items():
        print("Testing ", k)
        print("diff = ", np.abs(test_dict[VAR_NAME_MAPPING[k]] - v).max())
        assert np.allclose(
            test_dict[VAR_NAME_MAPPING[k]], v, atol=1e-04, equal_nan=True
        )


param_updates5 = {"zeta_K": [1.0], "budget_balance": True, "alpha_G": [0.0]}
filename5 = "SS_solver_outputs_baseline_small_open_budget_balance.pkl"
param_updates6 = {
    "delta_tau_annual": [[0.0]],
    "zeta_K": [0.0],
    "zeta_D": [0.0],
    "initial_guess_r_SS": 0.02,
    "initial_guess_TR_SS": 0.02,
}
filename6 = "SS_solver_outputs_baseline_delta_tau0.pkl"
# Can't seem to get even close to a solution with M=4 here.
# param_updates7 = {
#     'M': 4, 'alpha_c': [0.1, 0.5, 0.3, 0.1],
#     'epsilon': [1.0, 1.0, 1.0, 1.0],
#     'gamma': [0.3, 0.4, 0.35, 0.45],
#     'gamma_g': [0.0, 0.0, 0.0, 0.0],
#     'initial_guess_r_SS': 0.15,
#     'initial_guess_TR_SS': 0.06}
# filename7 = 'SS_solver_outputs_baseline_M4.pkl'


@pytest.mark.parametrize(
    "baseline,param_updates,filename",
    [(True, param_updates5, filename5), (True, param_updates6, filename6)],
    ids=["Baseline, small open, budget balance", "Baseline, delta_tau = 0"],
)
@pytest.mark.local
def test_SS_solver_extra(baseline, param_updates, filename, dask_client):
    # Test SS.SS_solver function.  Provide inputs to function and
    # ensure that output returned matches what it has been before.
    p = Specifications(baseline=baseline, num_workers=NUM_WORKERS)
    p.update_specifications(param_updates)
    p.output_base = CUR_PATH
    b_guess = np.ones((p.S, p.J)) * 0.07
    n_guess = np.ones((p.S, p.J)) * 0.35 * p.ltilde
    if p.zeta_K[-1] == 1.0:
        rguess = p.world_int_rate[-1]
    else:
        rguess = 0.06483431412921253
    r_p_guess = rguess
    if p.baseline_spending:
        Ig_baseline = 0.0
        FA_baseline = 0.0
    else:
        Ig_baseline = None
        FA_baseline = None
    wguess = firm.get_w_from_r(rguess, p, "SS")
    TRguess = 0.05738932081035772
    factorguess = 139355.1547340256
    BQguess = aggregates.get_BQ(rguess, b_guess, None, p, "SS", False)
    Yguess = 0.6376591201150815
    p_m_guess = np.ones(p.M)

    test_dict = SS.SS_solver(
        b_guess,
        n_guess,
        r_p_guess,
        rguess,
        wguess,
        p_m_guess,
        Yguess,
        BQguess,
        TRguess,
        Ig_baseline,
        FA_baseline,
        factorguess,
        p,
        dask_client,
        False,
    )

    expected_dict = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", filename)
    )

    for k, v in expected_dict.items():
        print("Testing ", k)
        assert np.allclose(
            test_dict[VAR_NAME_MAPPING[k]], v, atol=1e-05, equal_nan=True
        )


def test_solve_for_j():
    """
    Test SS.solve_for_j function. Provide inputs to function and ensure
    that solution matches what is expected.
    """
    p = Specifications()
    b_guess = np.ones((p.S)) * 0.07
    n_guess = np.ones((p.S)) * 0.35 * p.ltilde
    guesses = np.hstack((b_guess, n_guess))
    r_p = 0.04
    w = 1.2
    p_tilde = 1.0
    p_i = 1.0
    bq_j = 0.0002
    rm_j = 0.005
    tr_j = 0.1
    ubi_j = 0.0
    factor = 100000
    j = 1
    test_result = SS.solve_for_j(
        guesses, r_p, w, p_tilde, p_i, bq_j, rm_j, tr_j, ubi_j, factor, j, p
    )
    expected_result = 0.15574086659957984
    assert np.allclose(test_result.x[4], expected_result)


param_updates1 = {"zeta_K": [1.0]}
filename1 = "inner_loop_outputs_baseline_small_open.pkl"
param_updates2 = {"budget_balance": True, "alpha_G": [0.0]}
filename2 = "inner_loop_outputs_baseline_balance_budget.pkl"
param_updates3 = {}
filename3 = "inner_loop_outputs_baseline.pkl"
param_updates4 = {}
filename4 = "inner_loop_outputs_reform.pkl"
param_updates5 = {"baseline_spending": True}
filename5 = "inner_loop_outputs_reform_baselinespending.pkl"
param_updates7 = {
    "M": 4,
    "I": 4,
    "io_matrix": np.eye(4),
    "alpha_c": [0.1, 0.5, 0.3, 0.1],
    "c_min": [0.0, 0.0, 0.0, 0.0],
    "epsilon": [1.0, 1.0, 1.0, 1.0],
    "gamma": [0.3, 0.4, 0.35, 0.45],
    "gamma_g": [0.0, 0.0, 0.0, 0.0],
}
filename7 = "inner_loop_outputs_reform_M4.pkl"
param_updates8 = {
    "M": 4,
    "I": 5,
    "io_matrix": np.array(
        [
            [0.2, 0.2, 0.2, 0.4],
            [0.3, 0.1, 0.4, 0.2],
            [0.25, 0.25, 0.25, 0.25],
            [0.1, 0.7, 0.0, 0.2],
            [0.0, 0.0, 1.0, 0.0],
        ]
    ),
    "alpha_c": [0.1, 0.4, 0.3, 0.1, 0.1],
    "c_min": [0.0, 0.0, 0.0, 0.0, 0.0],
    "epsilon": [1.0, 1.0, 1.0, 1.0],
    "gamma": [0.3, 0.4, 0.35, 0.45],
    "gamma_g": [0.0, 0.0, 0.0, 0.0],
}
filename8 = "inner_loop_outputs_reform_MneI.pkl"
_p_j1_tmp = Specifications()
param_updates9 = {
    "J": 1,
    "lambdas": np.array([1.0]),
    "e": np.ones((80, 1)),
    "beta_annual": [0.96],
    "chi_b": [80],
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1]],
    "wealth_tax_filer": [[1]],
    "eta": np.ones((80, 1)) * (1 / 80),
    "eta_RM": np.ones((80, 1)) * (1 / 80),
    "replacement_rate_adjust": [[1.0]],
    "omega": _p_j1_tmp.omega.sum(axis=2, keepdims=True),
    "omega_SS": _p_j1_tmp.omega_SS.sum(axis=1, keepdims=True),
    "omega_S_preTP": _p_j1_tmp.omega_S_preTP.sum(axis=1, keepdims=True),
    "rho": _p_j1_tmp.rho[:, :, :1],
    "rho_preTP": _p_j1_tmp.rho_preTP[:, :1],
    "imm_rates": _p_j1_tmp.imm_rates[:, :, :1],
    "imm_rates_preTP": _p_j1_tmp.imm_rates_preTP[:, :1],
}
filename9 = "inner_loop_outputs_J1.pkl"


@pytest.mark.parametrize(
    "baseline,r_p,param_updates,filename",
    [
        (True, 0.03309231672773741, param_updates1, filename1),
        (True, 0.05, param_updates2, filename2),
        (True, 0.04260341179572245, param_updates3, filename3),
        (False, 0.04260341179572245, param_updates4, filename4),
        (False, 0.04260341179572245, param_updates5, filename5),
        (False, 0.04759112768438152, param_updates7, filename7),
        (False, 0.04759112768438152, param_updates8, filename8),
        (True, 0.04, param_updates9, filename9),
    ],
    ids=[
        "Baseline, Small Open",
        "Baseline, Balanced Budget",
        "Baseline",
        "Reform",
        "Reform, baseline spending",
        "Reform, M>1",
        "Reform, I!=>M",
        "J=1",
    ],
)
def test_inner_loop(baseline, r_p, param_updates, filename, dask_client):
    # Test SS.inner_loop function. Provide inputs to function and ensure that
    # output returned matches what it has been before.
    p = Specifications(baseline=baseline, num_workers=NUM_WORKERS)
    p.update_specifications(param_updates)
    p.output_base = CUR_PATH
    bssmat = np.ones((p.S, p.J)) * 0.07
    nssmat = np.ones((p.S, p.J)) * 0.4 * p.ltilde
    if p.zeta_K[-1] == 1.0:
        r = p.world_int_rate[-1]
    else:
        r = 0.05
    w = firm.get_w_from_r(r, p, "SS")
    TR = 0.12
    Y = 1.3
    p_m = np.ones(p.M)
    factor = 100000
    BQ = np.ones(p.J) * 0.00019646295986015257
    if p.budget_balance:
        outer_loop_vars = (
            bssmat,
            nssmat,
            r_p,
            r,
            w,
            p_m,
            Y,
            BQ,
            TR,
            None,
            None,
            factor,
        )
    else:
        if p.baseline_spending:
            Ig_baseline = 0.0
            FA_baseline = 0.0
        else:
            Ig_baseline = None
            FA_baseline = None
        outer_loop_vars = (
            bssmat,
            nssmat,
            r_p,
            r,
            w,
            p_m,
            Y,
            BQ,
            TR,
            Ig_baseline,
            FA_baseline,
            factor,
        )
    test_tuple = SS.inner_loop(outer_loop_vars, p, dask_client)

    # The output format for the inner loop
    try:
        (
            euler_errors,
            bssmat,
            nssmat,
            new_r,
            new_r_gov,
            new_r_p,
            new_w,
            new_RM,
            new_TR,
            Y,
            new_factor,
            new_BQ,
            average_income_model,
        ) = utils.safe_read_pickle(
            os.path.join(CUR_PATH, "test_io_data", filename)
        )
        (
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            K_vec,
            L_vec,
            Y_vec,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = test_tuple
        expected_tuple = (
            euler_errors,
            bssmat,
            nssmat,
            new_r,
            new_r_gov,
            new_r_p,
            new_w,
            1.0,
            K_vec,
            L_vec,
            Y_vec,
            new_RM,
            new_TR,
            Y,
            new_factor,
            new_BQ,
            average_income_model,
        )
    except ValueError:
        expected_tuple = utils.safe_read_pickle(
            os.path.join(CUR_PATH, "test_io_data", filename)
        )

    for i, v in enumerate(expected_tuple):
        print("Max diff = ", np.absolute(test_tuple[i] - v).max())
        print("Checking item = ", i)
        if np.absolute(test_tuple[i] - v).max() > 1.0:
            print("test_value = ", test_tuple[i])
            print("expected_value = ", v)

    for i, v in enumerate(expected_tuple):
        print("Max diff = ", np.absolute(test_tuple[i] - v).max())
        print("Checking item = ", i)
        assert np.allclose(test_tuple[i], v, atol=4e-05)


param_updates6 = {"zeta_K": [0.0], "zeta_D": [0.0]}
filename6 = "inner_loop_outputs_baseline_delta_tau0.pkl"


@pytest.mark.parametrize(
    "baseline,param_updates,filename",
    [(False, param_updates6, filename6)],
    ids=["Baseline, delta_tau = 0"],
)
@pytest.mark.local
def test_inner_loop_extra(baseline, param_updates, filename, dask_client):
    # Test SS.inner_loop function.  Provide inputs to function and
    # ensure that output returned matches what it has been before.
    p = Specifications(baseline=baseline, num_workers=NUM_WORKERS)
    p.update_specifications(param_updates)
    p.output_base = CUR_PATH
    bssmat = np.ones((p.S, p.J)) * 0.07
    nssmat = np.ones((p.S, p.J)) * 0.4 * p.ltilde
    r = 0.05
    w = firm.get_w_from_r(r, p, "SS")
    TR = 0.12
    Y = 1.3
    factor = 100000
    BQ = np.ones(p.J) * 0.00019646295986015257
    p_m = np.array([1.0])
    r_p = 0.04260341179572245
    if p.baseline_spending:
        Ig_baseline = 0.0
        FA_baseline = 0.0
    else:
        Ig_baseline = None
        FA_baseline = None
    outer_loop_vars = (
        bssmat,
        nssmat,
        r_p,
        r,
        w,
        p_m,
        Y,
        BQ,
        TR,
        Ig_baseline,
        FA_baseline,
        factor,
    )
    test_tuple = SS.inner_loop(outer_loop_vars, p, dask_client)
    expected_tuple = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", filename)
    )
    for i, v in enumerate(expected_tuple):
        print("Max diff = ", np.absolute(test_tuple[i] - v).max())
        print("Checking item = ", i)
        assert np.allclose(test_tuple[i], v, atol=1e-05)


input_tuple = utils.safe_read_pickle(
    os.path.join(CUR_PATH, "test_io_data", "euler_eqn_solver_inputs.pkl")
)
p1 = Specifications()
ubi_j1 = np.zeros(p1.S)
expected1 = np.array(
    [
        1.51538712e01,
        -2.56197959e00,
        -2.54265884e00,
        -3.28629424e00,
        -3.22778974e00,
        -3.41561489e00,
        -3.51017369e00,
        -3.75042314e00,
        -3.80383214e00,
        -4.14829718e00,
        -4.44514599e00,
        -4.67960243e00,
        -4.87283749e00,
        -5.18463537e00,
        -5.34423297e00,
        -5.68063373e00,
        -5.94916029e00,
        -6.38177119e00,
        -6.80812242e00,
        -7.28522062e00,
        -7.85145988e00,
        -8.66878353e00,
        -9.37562765e00,
        -1.03414011e01,
        -1.14081246e01,
        -1.25964679e01,
        -1.39480872e01,
        -1.52910868e01,
        -1.68180780e01,
        -1.83558158e01,
        -2.00575245e01,
        -2.18537125e01,
        -2.36884268e01,
        -2.55965567e01,
        -2.76079141e01,
        -2.97881573e01,
        -3.21294338e01,
        -3.44195741e01,
        -3.66247981e01,
        -3.89743765e01,
        -4.15665336e01,
        -4.44618843e01,
        -4.78531228e01,
        -5.07117561e01,
        -5.61340661e01,
        -6.11117052e01,
        -6.66779805e01,
        -7.28228235e01,
        -7.94109507e01,
        -8.66941024e01,
        -9.51612705e01,
        -1.04586761e02,
        -1.14680002e02,
        -1.25424091e02,
        -1.37538484e02,
        -1.50993053e02,
        -1.66832207e02,
        -1.84034819e02,
        -2.02926084e02,
        -2.23890548e02,
        -2.48093486e02,
        -2.75713079e02,
        -3.06078037e02,
        -3.39247892e02,
        -3.75917422e02,
        -4.17115902e02,
        -4.63605146e02,
        -5.15906513e02,
        -5.74281262e02,
        -6.38710545e02,
        -7.09090498e02,
        -7.85233553e02,
        -8.66911313e02,
        -9.53868333e02,
        -1.04585181e03,
        -1.13779879e03,
        -1.22821994e03,
        -1.31552956e03,
        -1.39805877e03,
        -4.83324702e03,
        4.00442507e00,
        7.96773877e-01,
        1.39237547e00,
        1.23660392e00,
        1.44880997e00,
        1.51531791e00,
        1.55462435e00,
        1.56389001e00,
        1.58687813e00,
        1.47274349e00,
        1.46704464e00,
        1.45168631e00,
        1.44092323e00,
        1.39732199e00,
        1.40790708e00,
        1.37934851e00,
        1.38521215e00,
        1.36048613e00,
        1.45235320e00,
        1.45320126e00,
        1.29772329e00,
        1.24589321e00,
        1.32296088e00,
        1.32456130e00,
        1.33750596e00,
        1.30805420e00,
        1.27939152e00,
        1.31109538e00,
        1.30998662e00,
        1.35165111e00,
        1.35437375e00,
        1.36173552e00,
        1.37248669e00,
        1.35943498e00,
        1.20191457e00,
        1.21529308e00,
        1.21953605e00,
        1.23370464e00,
        1.21452561e00,
        1.16058807e00,
        1.14935749e00,
        1.13913804e00,
        1.07074025e00,
        1.03428234e00,
        -7.71278789e-02,
        -2.73717009e-01,
        -3.16680626e-01,
        -4.12334380e-01,
        -4.96057463e-01,
        -4.79703674e-01,
        -9.29914867e-01,
        -8.62809736e-01,
        -9.06156963e-01,
        -6.81184476e-01,
        -8.63294517e-01,
        -8.16049710e-01,
        -9.23872676e-01,
        -9.10806284e-01,
        -9.87876289e-01,
        -1.06439023e00,
        -9.08063202e-01,
        -1.10809932e00,
        -1.15307801e00,
        -1.18854161e00,
        -1.20320964e00,
        -1.25640695e00,
        -1.39558084e00,
        -1.45512478e00,
        -1.73159290e00,
        -1.79171004e00,
        -1.98857334e00,
        -1.99474109e00,
        -2.54596323e00,
        -2.76229109e00,
        -2.91253931e00,
        -3.00742349e00,
        -3.25085876e00,
        -3.44541790e00,
        -3.59962203e00,
        -3.80400716e00,
    ]
)
p2 = Specifications()
ubi_params = {"ubi_nom_017": 1000, "ubi_nom_1864": 1500, "ubi_nom_65p": 500}
p2.update_specifications(ubi_params)
ubi_j2 = np.ones(p2.S) * 1.19073748e-06
expected2 = np.array(
    [
        1.51534392e01,
        -2.56199950e00,
        -2.54268223e00,
        -3.28630802e00,
        -3.22780451e00,
        -3.41562683e00,
        -3.51018448e00,
        -3.75043149e00,
        -3.80384094e00,
        -4.14830372e00,
        -4.44515126e00,
        -4.67960714e00,
        -4.87284201e00,
        -5.18463857e00,
        -5.34423632e00,
        -5.68063612e00,
        -5.94916278e00,
        -6.38177299e00,
        -6.80812414e00,
        -7.28522248e00,
        -7.85146169e00,
        -8.66878423e00,
        -9.37562887e00,
        -1.03414021e01,
        -1.14081257e01,
        -1.25964689e01,
        -1.39480877e01,
        -1.52910875e01,
        -1.68180784e01,
        -1.83558164e01,
        -2.00575251e01,
        -2.18537130e01,
        -2.36884274e01,
        -2.55965573e01,
        -2.76079145e01,
        -2.97881577e01,
        -3.21294342e01,
        -3.44195746e01,
        -3.66247987e01,
        -3.89743768e01,
        -4.15665337e01,
        -4.44618848e01,
        -4.78531231e01,
        -5.07117617e01,
        -5.61340662e01,
        -6.11117053e01,
        -6.66779808e01,
        -7.28228236e01,
        -7.94109510e01,
        -8.66941027e01,
        -9.51612705e01,
        -1.04586762e02,
        -1.14680002e02,
        -1.25424092e02,
        -1.37538484e02,
        -1.50993054e02,
        -1.66832208e02,
        -1.84034820e02,
        -2.02926084e02,
        -2.23890549e02,
        -2.48093486e02,
        -2.75713080e02,
        -3.06078038e02,
        -3.39247893e02,
        -3.75917423e02,
        -4.17115902e02,
        -4.63605147e02,
        -5.15906514e02,
        -5.74281263e02,
        -6.38710545e02,
        -7.09090499e02,
        -7.85233554e02,
        -8.66911314e02,
        -9.53868334e02,
        -1.04585181e03,
        -1.13779879e03,
        -1.22821994e03,
        -1.31552956e03,
        -1.39805878e03,
        -4.83324703e03,
        4.00430717e00,
        7.96743070e-01,
        1.39234573e00,
        1.23657688e00,
        1.44878368e00,
        1.51529330e00,
        1.55460112e00,
        1.56386830e00,
        1.58685749e00,
        1.47272458e00,
        1.46702689e00,
        1.45166945e00,
        1.44090726e00,
        1.39730708e00,
        1.40789273e00,
        1.37933501e00,
        1.38519906e00,
        1.36047368e00,
        1.45234104e00,
        1.45318944e00,
        1.29771202e00,
        1.24588257e00,
        1.32295006e00,
        1.32455077e00,
        1.33749565e00,
        1.30804422e00,
        1.27938187e00,
        1.31108565e00,
        1.30997702e00,
        1.35164135e00,
        1.35436405e00,
        1.36172584e00,
        1.37247700e00,
        1.35942541e00,
        1.20190512e00,
        1.21528357e00,
        1.21952648e00,
        1.23369495e00,
        1.21451603e00,
        1.16057869e00,
        1.14934809e00,
        1.13912837e00,
        1.07073058e00,
        1.03427254e00,
        -7.71324513e-02,
        -2.73721717e-01,
        -3.16685410e-01,
        -4.12339087e-01,
        -4.96062316e-01,
        -4.79708537e-01,
        -9.29919474e-01,
        -8.62814900e-01,
        -9.06162195e-01,
        -6.81189299e-01,
        -8.63298778e-01,
        -8.16054579e-01,
        -9.23877222e-01,
        -9.10811055e-01,
        -9.87880938e-01,
        -1.06439480e00,
        -9.08067734e-01,
        -1.10810385e00,
        -1.15308259e00,
        -1.18854629e00,
        -1.20321451e00,
        -1.25641184e00,
        -1.39558574e00,
        -1.45512970e00,
        -1.73159783e00,
        -1.79171499e00,
        -1.98857832e00,
        -1.99474610e00,
        -2.54596828e00,
        -2.76229618e00,
        -2.91254446e00,
        -3.00742873e00,
        -3.25086411e00,
        -3.44542340e00,
        -3.59962769e00,
        -3.80401297e00,
    ]
)


@pytest.mark.parametrize(
    "input_tuple,ubi_j,p,expected",
    [
        (input_tuple, ubi_j1, p1, expected1),
        (input_tuple, ubi_j2, p2, expected2),
    ],
    ids=["Baseline", "w/ UBI"],
)
def test_euler_equation_solver(input_tuple, ubi_j, p, expected):
    # Test SS.inner_loop function.  Provide inputs to function and
    # ensure that output returned matches what it has been before.
    guesses, r, w, bq, rm, tr, _, factor, j = input_tuple
    args = (r, w, 1.0, 1.0, bq, rm, tr, ubi_j, factor, j, p)
    test_list = SS.euler_equation_solver(guesses, *args)
    print(repr(test_list))

    assert np.allclose(np.array(test_list), np.array(expected))


param_updates1 = {"initial_guess_r_SS": 0.035}
filename1 = "run_SS_baseline_outputs.pkl"
param_updates2 = {
    "use_zeta": True,
    "initial_guess_r_SS": 0.065,
    "initial_guess_TR_SS": 0.06,
}
filename2 = "run_SS_baseline_use_zeta.pkl"
param_updates3 = {"zeta_K": [1.0], "initial_guess_r_SS": 0.04}
filename3 = "run_SS_baseline_small_open.pkl"
param_updates4 = {
    "zeta_K": [1.0],
    "use_zeta": True,
    "initial_guess_r_SS": 0.12,
    "initial_guess_TR_SS": 0.04,
    # "initial_guess_r_SS": 0.033092316727737416,
    # "initial_guess_TR_SS": 0.06323878350496814,
    "initial_guess_factor_SS": 111267.90426318572,
}
filename4 = "run_SS_baseline_small_open_use_zeta.pkl"
param_updates5 = {"initial_guess_r_SS": 0.04}
filename5 = "run_SS_reform.pkl"
param_updates6 = {
    "use_zeta": True,
    "initial_guess_r_SS": 0.06,
    "initial_guess_TR_SS": 0.06,
}
filename6 = "run_SS_reform_use_zeta.pkl"
param_updates7 = {"zeta_K": [1.0], "initial_guess_r_SS": 0.04}
filename7 = "run_SS_reform_small_open.pkl"
param_updates8 = {
    "zeta_K": [1.0],
    "use_zeta": True,
    "initial_guess_r_SS": 0.04,
    "initial_guess_TR_SS": 0.07,
}
filename8 = "run_SS_reform_small_open_use_zeta.pkl"
param_updates9 = {
    "baseline_spending": True,
    "initial_guess_r_SS": 0.04,
}
filename9 = "run_SS_reform_baseline_spend.pkl"
param_updates10 = {
    "baseline_spending": True,
    "use_zeta": True,
    "initial_guess_r_SS": 0.065,
    "initial_guess_TR_SS": 0.06,
}
filename10 = "run_SS_reform_baseline_spend_use_zeta.pkl"
param_updates11 = {
    "delta_tau_annual": [[0.0]],
    "zeta_K": [0.0],
    "zeta_D": [0.0],
    "initial_guess_r_SS": 0.015,
}
filename11 = "run_SS_baseline_delta_tau0.pkl"
param_updates12 = {
    "delta_g_annual": 0.02,
    "alpha_I": [0.01],
    "gamma_g": [0.07],
    "initial_guess_r_SS": 0.06,
    "initial_guess_TR_SS": 0.03,
    "initial_Kg_ratio": 0.01,
}
filename12 = "run_SS_baseline_Kg_nonzero.pkl"
param_updates13 = {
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
filename13 = "run_SS_baseline_M3_Kg_nonzero.pkl"
param_updates14 = {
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
}
filename14 = "run_SS_baseline_M3_Kg_zero.pkl"
param_updates15 = {
    "zeta_K": [1.0],
    "initial_guess_r_SS": 0.04,
    "reform_use_baseline_solution": False,
}
param_updates16 = {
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
    "c_min": [0.002, 0.004, 0.0004],
    "initial_guess_r_SS": 0.11,
    "initial_guess_TR_SS": 0.07,
    "debt_ratio_ss": 1.5,
}
filename16 = "run_SS_baseline_M3_Kg_zero_cmin.pkl"


# Note that changing the order in which these tests are run will cause
# failures for the baseline spending=True tests which depend on the
# output of the baseline run just prior
@pytest.mark.parametrize(
    "baseline,param_updates,filename",
    [
        (True, param_updates1, filename1),
        (False, param_updates9, filename9),
        (True, param_updates2, filename2),
        (False, param_updates10, filename10),
        (True, param_updates3, filename3),
        # (True, param_updates4, filename4),
        (False, param_updates5, filename5),
        (False, param_updates6, filename6),
        (False, param_updates7, filename7),
        (False, param_updates8, filename8),
        (False, param_updates11, filename11),
        (True, param_updates12, filename12),
        (True, param_updates13, filename13),
        (True, param_updates14, filename14),
        (False, param_updates15, filename3),
        (True, param_updates16, filename16),
    ],
    ids=[
        "Baseline",
        "Reform, baseline spending",
        "Baseline, use zeta",
        "Reform, baseline spending, use zeta",
        "Baseline, small open",
        # "Baseline, small open use zeta",
        "Reform",
        "Reform, use zeta",
        "Reform, small open",
        "Reform, small open use zeta",
        "Reform, delta_tau=0",
        "Baseline, non-zero Kg",
        "Baseline, M=3, non-zero Kg",
        "Baseline, M=3, zero Kg",
        "Reform, not use baseline solution",
        "Baseline, M=3, zero Kg, cmin > 0",
    ],
)
@pytest.mark.local
def test_run_SS(tmpdir, baseline, param_updates, filename, dask_client):
    # Test SS.run_SS function. Provide inputs to function and ensure that
    # output returned matches what it has been before.
    SS.ENFORCE_SOLUTION_CHECKS = True
    # if running reform, then need to solve baseline first to get values
    baseline_dir = os.path.join(tmpdir, "OUTPUT_BASELINE")
    if baseline is False:
        p_base = Specifications(
            output_base=baseline_dir,
            baseline_dir=baseline_dir,
            baseline=True,
            num_workers=NUM_WORKERS,
        )
        param_updates_base = param_updates.copy()
        param_updates_base["baseline_spending"] = False
        p_base.update_specifications(param_updates_base)
        base_ss_outputs = SS.run_SS(p_base, client=dask_client)
        utils.mkdirs(os.path.join(baseline_dir, "SS"))
        ss_path = os.path.join(baseline_dir, "SS", "SS_vars.pkl")
        with open(ss_path, "wb") as f:
            pickle.dump(base_ss_outputs, f)
    # now run specification for test
    p = Specifications(
        baseline=baseline, num_workers=NUM_WORKERS, baseline_dir=baseline_dir
    )
    p.update_specifications(param_updates)
    test_dict = SS.run_SS(p, client=dask_client)
    expected_dict = utils.safe_read_pickle(
        os.path.join(CUR_PATH, "test_io_data", filename)
    )

    try:
        expected_dict["r_p_ss"] = expected_dict.pop("r_hh_ss")
    except KeyError:
        pass
    for k, v in expected_dict.items():
        print("Checking item = ", k)
        try:
            assert np.allclose(test_dict[VAR_NAME_MAPPING[k]], v, atol=5e-04)
        except KeyError:
            print(f"Assertion failed for variable {k}")
            assert np.allclose(test_dict[k], v, atol=5e-04)


@pytest.mark.parametrize(
    "use_zeta", [True, False], ids=["use_zeta=True", "use_zeta=False"]
)
def test_initial_guesses(tmpdir, use_zeta):
    """
    Test SS.SS_initial_guesses function. Provide inputs to function and ensure
    that a tuple is returned with the correct number of elements.
    """
    baseline_dir = os.path.join(tmpdir, "OUTPUT_BASELINE")
    p = Specifications(
        output_base=baseline_dir,
        baseline_dir=baseline_dir,
        baseline=True,
        num_workers=NUM_WORKERS,
    )
    p.use_zeta = use_zeta
    guesses, n_guess, b_guess = SS.SS_initial_guesses(p)

    if use_zeta:
        assert len(guesses) == 7 + 1
    else:
        assert len(guesses) == 7 + p.J
    assert n_guess.shape == (p.S, p.J)
    assert b_guess.shape == (p.S, p.J)


@pytest.mark.parametrize(
    "use_zeta", [True, False], ids=["use_zeta=True", "use_zeta=False"]
)
def test_initial_guesses_from_params(tmpdir, use_zeta):
    """The b and n initial guesses come from the model parameters and can be
    changed without touching the solver code (OG-Core issue #1007)."""
    baseline_dir = os.path.join(tmpdir, "OUTPUT_BASELINE")
    p = Specifications(
        output_base=baseline_dir,
        baseline_dir=baseline_dir,
        baseline=True,
        num_workers=NUM_WORKERS,
    )
    p.use_zeta = use_zeta
    # SS_initial_guesses returns (guesses, b_guess, n_guess).
    _, b_guess, n_guess = SS.SS_initial_guesses(p)
    if use_zeta:
        b_param, n_param = p.initial_guess_b_SS, p.initial_guess_n_SS
    else:
        b_param = p.initial_guess_b_SS_no_zeta
        n_param = p.initial_guess_n_SS_no_zeta
    assert np.allclose(b_guess, b_param)
    assert np.allclose(n_guess, n_param * p.ltilde)

    # Changing the parameter changes the guess.
    if use_zeta:
        p.initial_guess_b_SS = 0.02
    else:
        p.initial_guess_b_SS_no_zeta = 0.02
    _, b_guess2, _ = SS.SS_initial_guesses(p)
    assert np.allclose(b_guess2, 0.02)


class ScatterCountingClient:
    """
    Minimal fake Dask client that counts calls to `scatter` and runs
    submitted tasks synchronously.  Used to check that model parameters
    are scattered once per SS solve rather than once per residual
    evaluation (see OG-Core issue #1211).
    """

    def __init__(self):
        self.scatter_calls = 0

    def scatter(self, obj, broadcast=False):
        self.scatter_calls += 1
        return obj

    def submit(self, func, *args, **kwargs):
        return func(*args)

    def gather(self, futures):
        return list(futures)

    def __bool__(self):
        return True


@pytest.fixture(scope="module")
def scatter_test_params():
    """Small (J=1) parameters object plus inner loop inputs."""
    _p = Specifications()
    j1_updates = {
        "J": 1,
        "lambdas": np.array([1.0]),
        "e": np.ones((80, 1)),
        "beta_annual": [0.96],
        "chi_b": [80],
        "labor_income_tax_noncompliance_rate": [[0.0]],
        "capital_income_tax_noncompliance_rate": [[0.0]],
        "income_tax_filer": [[1]],
        "wealth_tax_filer": [[1]],
        "eta": np.ones((80, 1)) * (1 / 80),
        "eta_RM": np.ones((80, 1)) * (1 / 80),
        "replacement_rate_adjust": [[1.0]],
        "omega": _p.omega.sum(axis=2, keepdims=True),
        "omega_SS": _p.omega_SS.sum(axis=1, keepdims=True),
        "omega_S_preTP": _p.omega_S_preTP.sum(axis=1, keepdims=True),
        "rho": _p.rho[:, :, :1],
        "rho_preTP": _p.rho_preTP[:, :1],
        "imm_rates": _p.imm_rates[:, :, :1],
        "imm_rates_preTP": _p.imm_rates_preTP[:, :1],
    }
    p = Specifications(baseline=True, num_workers=1)
    p.update_specifications(j1_updates)
    bssmat = np.ones((p.S, p.J)) * 0.07
    nssmat = np.ones((p.S, p.J)) * 0.4 * p.ltilde
    r = 0.04
    w = firm.get_w_from_r(r, p, "SS")
    outer_loop_vars = (
        bssmat,
        nssmat,
        r,
        r,
        w,
        np.ones(p.M),
        1.3,
        np.ones(p.J) * 0.00019646295986015257,
        0.12,
        None,
        None,
        100000,
    )
    return p, outer_loop_vars


def test_inner_loop_reuses_scattered_p(scatter_test_params):
    """
    inner_loop should not re-scatter the parameters when the caller has
    already scattered them, but must still scatter when called with the
    legacy (outer_loop_vars, p, client) signature.
    """
    p, outer_loop_vars = scatter_test_params

    # Legacy signature: scatters once per call
    client = ScatterCountingClient()
    SS.inner_loop(outer_loop_vars, p, client)
    SS.inner_loop(outer_loop_vars, p, client)
    assert client.scatter_calls == 2

    # New signature: parameters scattered by the caller, never again
    client = ScatterCountingClient()
    scattered_p = SS.scatter_params(p, client)
    assert client.scatter_calls == 1
    for _ in range(3):
        SS.inner_loop(outer_loop_vars, p, client, scattered_p)
    assert client.scatter_calls == 1

    # No client => no scatter and no future
    assert SS.scatter_params(p, None) is None


def test_SS_fsolve_scatters_once(scatter_test_params):
    """
    Repeated residual evaluations (as done by the root finder) must not
    re-scatter the parameters when a scattered future is passed through.
    """
    p, outer_loop_vars = scatter_test_params
    bssmat, nssmat = outer_loop_vars[0], outer_loop_vars[1]
    r = outer_loop_vars[3]
    w = outer_loop_vars[4]
    guesses = (
        [r, r, w]
        + list(np.ones(p.M))
        + [1.3]
        + list(np.ones(p.J) * 0.00019646295986015257)
        + [0.12, 100000]
    )

    # With a scattered future threaded through: one scatter total,
    # regardless of the number of residual evaluations
    client = ScatterCountingClient()
    scattered_p = SS.scatter_params(p, client)
    for _ in range(3):
        SS.SS_fsolve(
            guesses,
            bssmat,
            nssmat,
            None,
            None,
            None,
            None,
            p,
            client,
            scattered_p,
        )
    assert client.scatter_calls == 1

    # Args tuple without scattered_p still works (and scatters once per
    # evaluation, the old behavior)
    client = ScatterCountingClient()
    for _ in range(2):
        SS.SS_fsolve(
            guesses, bssmat, nssmat, None, None, None, None, p, client
        )
    assert client.scatter_calls == 2


def _small_SS_params(updates):
    import json

    p = Specifications(baseline=True, num_workers=1)
    with open(os.path.join(CUR_PATH, "testing_params.json")) as f:
        p.update_specifications(json.load(f))
    p.update_specifications(updates)
    return p


def _solve_small_SS(updates):
    SS.ENFORCE_SOLUTION_CHECKS = True
    return SS.run_SS(_small_SS_params(updates), client=None)


def test_SS_funded_defined_contribution():
    """
    The steady state solves with a funded defined contribution pillar:
    the resource constraint holds with the fund's assets in the capital
    stock, private savings fall but total savings rise, and the fund's
    accounts are reported.
    """
    base = _solve_small_SS({})
    fdc = _solve_small_SS({"fdc_tau": 0.05, "pension_FOC_linkage": True})
    assert base["F"] == 0.0 and base["agg_fdc_contrib"] == 0.0
    assert np.all(base["fdc_holdings"] == 0.0)
    assert np.abs(fdc["resource_constraint_error"]).max() < 1e-7
    assert fdc["F"] > 0.0
    assert fdc["agg_fdc_contrib"] > 0.0 and fdc["agg_fdc_benefits"] > 0.0
    assert fdc["B"] < base["B"]
    assert fdc["B"] + fdc["F"] > base["B"]
    assert fdc["K"] > base["K"] and fdc["r"] < base["r"]
    assert fdc["fdc_contrib"].shape == fdc["n"].shape
    assert fdc["fdc_fund_reserves"] == 0.0
    assert fdc["fdc_fund_revenue"] == 0.0
    assert fdc["fdc_fund_transfer"] == 0.0


def test_SS_hybrid_db_fdc():
    """
    The steady state solves with the hybrid DB-FDC pension system: a
    defined benefit on labor income up to the first cutoff, paid by the
    government, and funded contributions on labor income between the
    two cutoffs. It is the same economy as the Defined Benefits system
    capped at the first cutoff with the FDC pillar's floor set at that
    cutoff and its cap at the second.
    """
    caps = {
        "db_earn_cap_factor": [0.3, 0.3],
        "dc_earn_cap_factor": [1.0, 1.0],
        "fdc_tau": 0.05,
        "alpha_db": [[0.02]],
        # contributions start at the first cutoff, which puts a jump in
        # the marginal return to labor there that the default hybr root
        # finder does not get past
        "FOC_root_method": "lm",
    }
    hybrid = _solve_small_SS(dict(caps, pension_system="Hybrid DB-FDC"))
    assert np.abs(hybrid["resource_constraint_error"]).max() < 1e-7
    assert hybrid["agg_pension_outlays"] > 0.0
    assert hybrid["F"] > 0.0 and hybrid["agg_fdc_contrib"] > 0.0
    same = _solve_small_SS(
        dict(
            caps,
            pension_system="Defined Benefits",
            pension_earn_cap=True,
            fdc_earn_floor_factor=[0.3, 0.3],
        )
    )
    for var in ("Y", "K", "L", "r", "w", "F", "agg_pension_outlays"):
        assert np.allclose(hybrid[var], same[var], rtol=1e-8), var


@pytest.mark.parametrize(
    "wedge", [0.01, -0.01], ids=["wedge", "negative wedge"]
)
def test_SS_funded_defined_contribution_wedge(wedge):
    """
    With a wedge between r_p and r_fdc, the fund earns the spread on the
    balances it owes. In the steady state it holds no reserve: the
    spread is paid to the government each period, or, with a negative
    wedge, covered by a transfer from the government. The resource
    constraint holds in each case.
    """
    fdc = _solve_small_SS(
        {"fdc_tau": 0.05, "r_fdc_wedge": [wedge], "pension_FOC_linkage": True}
    )
    assert np.abs(fdc["resource_constraint_error"]).max() < 1e-7
    assert fdc["F"] > 0.0
    assert np.isclose(fdc["fdc_spread"], wedge * fdc["F"], rtol=1e-8)
    assert fdc["fdc_fund_reserves"] == 0.0
    assert fdc["fdc_fund_revenue"] == max(fdc["fdc_spread"], 0.0)
    assert fdc["fdc_fund_transfer"] == max(-fdc["fdc_spread"], 0.0)


def test_SS_fdc_from_payroll():
    """
    With fdc_from_payroll, the government pays the FDC contributions to
    the fund instead of households: the resource constraint holds, the
    government's payment equals the contributions credited, and
    households, who no longer pay for accounts they still receive,
    save less privately than when they pay the contributions.
    """
    updates = {"fdc_tau": 0.05, "pension_FOC_linkage": False}
    paid = _solve_small_SS(updates)
    gov = _solve_small_SS({**updates, "fdc_from_payroll": True})
    assert paid["fdc_payroll_transfer"] == 0.0
    assert np.abs(gov["resource_constraint_error"]).max() < 1e-7
    assert gov["agg_fdc_contrib"] > 0.0 and gov["F"] > 0.0
    assert np.isclose(gov["fdc_payroll_transfer"], gov["agg_fdc_contrib"])
    assert gov["G"] < paid["G"] or gov["TR"] < paid["TR"]


def test_SS_fdc_tau_by_income_group():
    """
    The steady state solves with an FDC rate that differs by lifetime
    income group, and a group with a rate of zero holds no account.
    """
    p0 = _small_SS_params({})
    rates = [0.05] * (p0.J - 1) + [0.0]
    ss = _solve_small_SS(
        {"pension_regimes": [{"year": p0.start_year, "fdc_tau": rates}]}
    )
    assert np.abs(ss["resource_constraint_error"]).max() < 1e-7
    assert np.all(ss["fdc_contrib"][:, -1] == 0.0)
    assert np.all(ss["fdc_holdings"][:, -1] == 0.0)
    assert ss["fdc_contrib"][:, 0].sum() > 0.0


def test_SS_nan_resource_constraint_fails(tmpdir, monkeypatch):
    """
    A steady state whose resource constraint error is not finite (NaN)
    fails the solution check instead of passing it.
    """
    p = Specifications(baseline=True, num_workers=1, output_base=tmpdir)
    with open(os.path.join(CUR_PATH, "testing_params.json")) as f:
        p.update_specifications(json.load(f))
    # other tests may leave the solution checks off
    monkeypatch.setattr(SS, "ENFORCE_SOLUTION_CHECKS", True)
    monkeypatch.setattr(
        SS.aggr,
        "resource_constraint",
        lambda *args: np.full(np.shape(args[0]), np.nan),
    )
    with pytest.raises(RuntimeError, match="resource constraint"):
        SS.run_SS(p, client=None)


def test_root_solved_rejects_non_finite_errors():
    """
    The steady state counts as solved only if the root finder reports
    success and its errors are finite: some methods report success when
    every error is NaN.
    """
    ok = opt.OptimizeResult(success=True, fun=np.array([1e-12, -1e-12]))
    assert SS._root_solved(ok)
    nan = opt.OptimizeResult(success=True, fun=np.array([np.nan, 0.0]))
    assert not SS._root_solved(nan)
    failed = opt.OptimizeResult(success=False, fun=np.array([0.0, 0.0]))
    assert not SS._root_solved(failed)


M3_GOV = {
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
}


def _numeric_outputs_equal(a, b):
    for k, v in a.items():
        try:
            va = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            continue
        if not np.array_equal(va, np.asarray(b[k], dtype=float)):
            return k
    return None


@pytest.mark.parametrize(
    "updates,io_rows",
    [
        ({}, [[1.0]]),
        (M3_GOV, np.eye(3).tolist()),
    ],
    ids=["M=1", "M=3"],
)
def test_SS_government_rows_on_last_industry(updates, io_rows):
    """
    An io_matrix whose government rows put all government consumption
    and infrastructure investment on industry M gives exactly the same
    steady state as one with only the consumption rows, which is the
    model before these rows existed.
    """
    M = len(io_rows[0])
    last = [0.0] * (M - 1) + [1.0]
    base = _solve_small_SS(dict(updates, io_matrix=io_rows))
    rows = _solve_small_SS(dict(updates, io_matrix=io_rows + [last, last]))
    assert base["p_g"] == 1.0 and base["p_Ig"] == 1.0
    assert _numeric_outputs_equal(base, rows) is None


def test_SS_government_from_other_industries():
    """
    With government consumption and infrastructure bought from several
    industries, the steady state solves; every industry's goods market
    clears, the first M - 1 industries produce what households and the
    government demand from them, the government goods are priced from
    industry prices, and alpha_I is a share of GDP in value.
    """
    row_g = [0.2, 0.5, 0.3]
    row_Ig = [0.6, 0.0, 0.4]
    ss = _solve_small_SS(
        dict(M3_GOV, io_matrix=np.eye(3).tolist() + [row_g, row_Ig])
    )
    base = _solve_small_SS(dict(M3_GOV, io_matrix=np.eye(3).tolist()))
    assert np.abs(ss["resource_constraint_error"]).max() < 1e-6
    assert np.isclose(ss["p_g"], np.dot(row_g, ss["p_m"]))
    assert np.isclose(ss["p_Ig"], np.dot(row_Ig, ss["p_m"]))
    assert np.isclose(ss["p_Ig"] * ss["I_g"], 0.01 * ss["Y"])
    demand = (
        ss["C_i"] + np.array(row_g) * ss["G"] + np.array(row_Ig) * ss["I_g"]
    )
    assert np.allclose(ss["Y_m"][:-1], demand[:-1], rtol=1e-6)
    # government outlays are valued at the composite prices
    assert np.isclose(
        ss["total_primary_government_outlays"],
        ss["agg_pension_outlays"]
        + ss["TR"]
        + ss["UBI"]
        + ss["p_g"] * ss["G"]
        + ss["p_Ig"] * ss["I_g"],
    )
    # industry 2 now supplies half of government consumption, so it is a
    # larger share of value added than when industry 3 supplied all of it
    va = ss["p_m"] * ss["Y_m"] / ss["Y"]
    va_base = base["p_m"] * base["Y_m"] / base["Y"]
    assert va[1] > va_base[1] and va[2] < va_base[2]


def test_SS_capital_row_on_last_industry():
    """
    A capital-goods row that puts all private investment on industry M
    gives exactly the steady state without it.
    """
    io = np.eye(3).tolist()
    last = [0.0, 0.0, 1.0]
    rows = [[0.2, 0.5, 0.3], [0.6, 0.0, 0.4]]
    base = _solve_small_SS(dict(M3_GOV, io_matrix=io + rows))
    with_K = _solve_small_SS(dict(M3_GOV, io_matrix=io + rows + [last]))
    assert base["p_m"][-1] == 1.0
    assert _numeric_outputs_equal(base, with_K) is None


@pytest.mark.parametrize("zeta_K", [0.0, 0.1], ids=["closed", "partly open"])
def test_SS_capital_from_other_industries(zeta_K):
    """
    With private capital goods made by several industries, the capital
    good is the numeraire: its price is one, industry M's is not. The
    steady state solves, every industry's goods market clears including
    industry M's (the Walras check), and foreign-owned capital, a solver
    unknown, is zeta_K times the excess demand for capital at the world
    interest rate, with that demand at industry M's price.
    """
    row_K = [0.1, 0.3, 0.6]
    p = _small_SS_params(
        dict(
            M3_GOV,
            zeta_K=[zeta_K],
            io_matrix=np.eye(3).tolist()
            + [[0.2, 0.5, 0.3], [0.6, 0.0, 0.4], row_K],
        )
    )
    SS.ENFORCE_SOLUTION_CHECKS = True
    ss = SS.run_SS(p, client=None)
    assert np.isclose(np.dot(row_K, ss["p_m"]), 1.0)
    assert not np.isclose(ss["p_m"][-1], 1.0)
    assert np.abs(ss["resource_constraint_error"]).max() < 1e-6
    r_world = p.world_int_rate[-1]
    w_open = firm.get_w_open(r_world, p, "SS")
    K_open = sum(
        firm.get_K(r_world, w_open, ss["L_m"][m], p, "SS", m)
        for m in range(p.M)
    )
    assert np.isclose(
        ss["K_f"], zeta_K * (K_open - ss["K_d"]), rtol=1e-6, atol=1e-10
    )


def test_SS_trade_by_industry():
    """
    With foreign trade by industry, the steady state solves and every
    industry's goods market clears (the Walras check); exports by
    industry are worth total exports, and imports are the import content
    of final demand.
    """
    p = _small_SS_params(
        dict(
            M3_GOV,
            zeta_K=[0.1],
            io_matrix=np.eye(3).tolist()
            + [[0.2, 0.5, 0.3], [0.6, 0.0, 0.4], [0.1, 0.3, 0.6]],
            import_shares=[0.1, 0.05, 0.15, 0.2],
            export_shares=[0.5, 0.3, 0.2],
        )
    )
    assert p.trade_by_industry
    SS.ENFORCE_SOLUTION_CHECKS = True
    ss = SS.run_SS(p, client=None)
    assert np.abs(ss["resource_constraint_error"]).max() < 1e-6
    X_m = aggregates.get_exports_by_industry(ss["X"], ss["p_m"], p, "SS")
    assert np.isclose((ss["p_m"] * X_m).sum(), ss["X"], rtol=1e-10)
    I_f = aggregates.get_I(None, ss["K_f"], ss["K_f"], p, "total_ss")
    imports = aggregates.get_imports(
        float(np.dot(ss["p_i"], ss["C_i"])),
        ss["p_g"] * ss["G"],
        ss["p_Ig"] * ss["I_g"],
        ss["I_d"] + I_f,
        p,
    )
    assert np.isclose(ss["imports"], imports, rtol=1e-8)


def test_SS_import_shares_by_good():
    """
    Import shares can differ by consumption good (I + 3 entries). With
    every good at the same share the steady state is the one with that
    share given once (4 entries); with different shares it solves, every
    goods market clears and imports are each good's import content plus
    the other categories'.
    """
    base = dict(
        M3_GOV,
        zeta_K=[0.1],
        io_matrix=np.eye(3).tolist()
        + [[0.2, 0.5, 0.3], [0.6, 0.0, 0.4], [0.1, 0.3, 0.6]],
        export_shares=[0.5, 0.3, 0.2],
    )
    SS.ENFORCE_SOLUTION_CHECKS = True
    one = SS.run_SS(
        _small_SS_params(dict(base, import_shares=[0.1, 0.05, 0.15, 0.2])),
        client=None,
    )
    p = _small_SS_params(
        dict(base, import_shares=[0.1, 0.1, 0.1, 0.05, 0.15, 0.2])
    )
    assert np.allclose(p.import_shares_c, 0.1)
    each = SS.run_SS(p, client=None)
    for k in ("Y", "r", "w", "p_m", "C_i", "X", "imports", "K_f"):
        assert np.allclose(each[k], one[k], rtol=1e-8, atol=1e-12), k
    p = _small_SS_params(
        dict(base, import_shares=[0.02, 0.3, 0.1, 0.05, 0.15, 0.2])
    )
    ss = SS.run_SS(p, client=None)
    assert np.abs(ss["resource_constraint_error"]).max() < 1e-6
    I_f = aggregates.get_I(None, ss["K_f"], ss["K_f"], p, "total_ss")
    C_imports = float(
        (ss["p_m"] * aggregates.get_C_m(ss["C_i"], p, "imported")).sum()
    )
    imports = aggregates.get_imports(
        float(np.dot(ss["p_i"], ss["C_i"])),
        ss["p_g"] * ss["G"],
        ss["p_Ig"] * ss["I_g"],
        ss["I_d"] + I_f,
        p,
        C_imports=C_imports,
    )
    assert np.isclose(ss["imports"], imports, rtol=1e-8)


def test_SS_budget_balance_uses_solved_GDP():
    """
    With a balanced budget GDP is a root-finder unknown. The final pass
    of the steady-state solver must use the solved GDP, not transfers
    over alpha_T (which applies only when transfers are a share of GDP):
    with public capital, the wrong GDP changed infrastructure and output
    and left the goods market uncleared.
    """
    ss = _solve_small_SS(
        {
            "budget_balance": True,
            "alpha_G": [0.0],
            "alpha_I": [0.02],
            "gamma_g": [0.05],
            "initial_Kg_ratio": 0.01,
            "initial_guess_r_SS": 0.06,
        }
    )
    assert np.abs(ss["resource_constraint_error"]).max() < 1e-8
    assert np.isclose(ss["I_g"], 0.02 * ss["Y"])
