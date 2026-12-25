import numpy as np
import copy
import pytest
from ogcore import pensions, tax
from ogcore.parameters import Specifications

p = Specifications()
rho_vec = np.zeros((1, 4, 1))
rho_vec[0, -1, :] = 1.0
new_param_values = {
    "S": 4,
    "rho": rho_vec.tolist(),
    "rho_preTP": rho_vec[0, :, :].tolist(),
    "lambdas": [1.0],
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1]],
    "wealth_tax_filer": [[1]],
    "replacement_rate_adjust": [[1.0]],
    "J": 1,
    "T": 4,
    "chi_n": np.ones(4),
    "eta": (np.ones((4, 1)) / (4 * 1)),
    "e": np.ones((4, 1)),
    "omega": (np.ones((1, 4, 1)) / 4).tolist(),
    "omega_SS": (np.ones((4, 1)) / 4).tolist(),
    "omega_S_preTP": (np.ones((4, 1)) / 4).tolist(),
    "imm_rates": np.zeros((1, 4, 1)).tolist(),
    "imm_rates_preTP": np.zeros((4, 1)).tolist(),
}
p.update_specifications(new_param_values)
p.retire = np.full((p.T + p.S, p.S), 3)
p1 = Specifications()
p1.update_specifications(
    {
        "S": 4,
        "rho": np.tile(rho_vec, (1, 1, 2)).tolist(),
        "rho_preTP": np.tile(rho_vec[0, :, :], (1, 2)).tolist(),
        "lambdas": [0.5, 0.5],
        "labor_income_tax_noncompliance_rate": [[0.0]],
        "capital_income_tax_noncompliance_rate": [[0.0]],
        "income_tax_filer": [[1]],
        "wealth_tax_filer": [[1]],
        "replacement_rate_adjust": [[1.0]],
        "J": 2,
        "T": 4,
        "chi_n": np.ones(4),
        "eta": (np.ones((4, 2)) / (4 * 2)),
        "e": np.ones((4, 2)),
        "omega": (np.ones((1, 4, 2)) / (4 * 2)).tolist(),
        "omega_SS": (np.ones((4, 2)) / (4 * 2)).tolist(),
        "omega_S_preTP": (np.ones((4, 2)) / (4 * 2)).tolist(),
        "imm_rates": np.zeros((1, 4, 2)).tolist(),
        "imm_rates_preTP": np.zeros((4, 2)).tolist(),
    }
)
p1.retire = np.full((p1.T + p1.S, p1.S), 3)
p2 = copy.deepcopy(p1)
p3 = copy.deepcopy(p1)
# Use just a column of e
p1.e = np.transpose(np.array([[0.1, 0.3, 0.5, 0.2], [0.1, 0.3, 0.5, 0.2]]))
# e has two dimensions
p2.e = np.array([[0.4, 0.3], [0.5, 0.4], [0.6, 0.4], [0.4, 0.3]])
p3.e = np.array([[0.35, 0.3], [0.55, 0.4], [0.65, 0.4], [0.45, 0.3]])
p5 = copy.deepcopy(p3)
p5.PIA_minpayment = 125.0
wss = 0.5
n1 = np.array([0.5, 0.5, 0.5, 0.5])
n2 = nssmat = np.array([[0.4, 0.4], [0.4, 0.4], [0.4, 0.4], [0.4, 0.4]])
n3 = nssmat = np.array([[0.3, 0.35], [0.3, 0.35], [0.3, 0.35], [0.3, 0.35]])
factor1 = 100000
factor3 = 10000
factor4 = 1000
expected1 = np.array([0.042012])
expected2 = np.array([0.042012, 0.03842772])
expected3 = np.array([0.1145304, 0.0969304])
expected4 = np.array([0.1755, 0.126])
expected5 = np.array([0.1755, 0.126 * 1.1904761904761905])
p6 = copy.deepcopy(p5)
p6.baseline = False
p6.baseline_theta = True
p6.SS_theta = expected5
p7 = copy.deepcopy(p1)
p7.baseline = False
p7.baseline_theta = True
p7.SS_theta = expected1

test_data = [
    (n1, wss, factor1, 0, p1, expected1),
    (n2, wss, factor1, None, p2, expected2),
    (n3, wss, factor3, None, p3, expected3),
    (n3, wss, factor4, None, p3, expected4),
    (n3, wss, factor4, None, p5, expected5),
    (n3, wss, factor4, None, p6, expected5),
    (n1, wss, factor1, 0, p7, expected1),
]


@pytest.mark.parametrize(
    "n,w,factor,j,p_in,expected",
    test_data,
    ids=[
        "1D e",
        "2D e",
        "AIME case 2",
        "AIME case 3",
        "Min PIA case",
        "use_baseline_theta",
        "use_baseline_theta, j not None",
    ],
)
def test_replacement_rate_vals(n, w, factor, j, p_in, expected):
    # Test replacement rate function, making sure to trigger all three
    # cases of AIME
    # make e 3D
    p = copy.deepcopy(p_in)
    # p.e = np.tile(np.reshape(p.e, (1, p.S, p.J)), (p.T, 1, 1))
    p.e = np.tile(
        np.reshape(p.e, (1, p.e.shape[0], p.e.shape[1])), (p.T, 1, 1)
    )
    theta = pensions.replacement_rate_vals(n, w, factor, j, p)
    assert np.allclose(theta, expected)


p = Specifications()
p.S = 7
p.alpha_db = np.ones((p.T + p.S, p.J)) * 0.2
p.retire = 4
p.avg_earn_num_years = 50
p.yr_contrib = 55
p.g_y = np.ones(p.T) * 0.03
j = 1
w = np.array([1.2, 1.1, 1.21, 1.0, 1.01, 0.99, 0.8])
e = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
n = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
equiv_periods = int(round((p.S / 80.0) * p.avg_earn_num_years)) - 1
equiv_contrib_periods = int(round((p.S / 80.0) * p.yr_contrib)) - 1
DB = np.zeros(p.S)
DB_loop_expected1 = np.array(
    [0, 0, 0, 0, 0.337864778, 0.327879365, 0.318189065]
)

# the loop takes the household's own retirement period, averaging
# window, replacement rate, and credited periods at each age u
args1 = (
    w,
    e,
    n,
    np.full(p.S, p.retire),
    p.S,
    p.g_y,
    DB,
    np.full(p.S, equiv_periods),
    np.full(p.S, 0.2),  # rate in effect at each age u
    np.full(p.S, equiv_contrib_periods),
)

test_data = [(args1, DB_loop_expected1)]


@pytest.mark.parametrize(
    "args,DB_loop_expected", test_data, ids=["SS/Complete"]
)
def test_DB_1dim_loop(args, DB_loop_expected):
    """
    Test of the pensions.DB_1dim_loop() function.
    """

    DB_loop = pensions.DB_1dim_loop(*args)
    assert np.allclose(DB_loop, DB_loop_expected)


p = Specifications()
p.S = 7
p.retire = 4
per_rmn = p.S
p.avg_earn_num_years = 50
p.yr_contrib = 55
p.alpha_db = np.ones((p.T + p.S, p.J)) * 0.2
p.g_y = np.ones(p.T) * 0.03
w = np.array([1.2, 1.1, 1.21, 1, 1.01, 0.99, 0.8])
e = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
deriv_DB_loop_expected = np.array(
    [0.352, 0.3256, 0.2904, 0.232, 0.0, 0.0, 0.0]
)
d_theta_empty = np.zeros_like(w)
equiv_periods = int(round((p.S / 80.0) * p.avg_earn_num_years)) - 1
equiv_contrib_periods = int(round((p.S / 80.0) * p.yr_contrib)) - 1
args3 = (
    w,
    e,
    p.S,
    p.retire,
    per_rmn,
    equiv_periods,
    np.full(per_rmn, 0.2),  # rate in effect at each remaining period
    equiv_contrib_periods,
)

test_data = [(args3, deriv_DB_loop_expected)]


@pytest.mark.parametrize("args,deriv_DB_loop_expected", test_data)
def test_deriv_DB_loop(args, deriv_DB_loop_expected):
    """
    Test of the pensions.deriv_DB_loop() function.
    """
    w, e, S, retire, per_rmn, last_career_yrs, rep_rate_py, yr_contrib = args
    deriv_DB_loop = pensions.deriv_DB_loop(
        w, e, S, retire, per_rmn, last_career_yrs, rep_rate_py, yr_contrib
    )

    assert np.allclose(deriv_DB_loop, deriv_DB_loop_expected)


p = Specifications()
p.S = 7
p.retire = 4
p.vpoint = 0.4
w = np.array([1.2, 1.1, 1.21, 1, 1.01, 0.99, 0.8])
e = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
p.g_y = np.ones(p.T) * 0.03
factor = 2
d_theta_empty = np.zeros_like(w)
deriv_PS_loop_expected1 = np.array(
    [0.003168, 0.0029304, 0.0026136, 0.002088, 0, 0, 0]
)
args3 = (w, e, p.S, p.retire, per_rmn, d_theta_empty, p.vpoint, factor)

test_data = [(args3, deriv_PS_loop_expected1)]


@pytest.mark.parametrize(
    "args,deriv_PS_loop_expected", test_data, ids=["SS/Complete"]
)
def test_deriv_PS_loop(args, deriv_PS_loop_expected):
    """
    Test of the pensions.deriv_PS_loop() function.
    """
    w, e, S, retire, per_rmn, d_theta_empty, vpoint, factor = args

    deriv_PS_loop = pensions.deriv_PS_loop(
        w, e, S, retire, per_rmn, d_theta_empty, vpoint, factor
    )

    assert np.allclose(deriv_PS_loop, deriv_PS_loop_expected)


#############non-zero d_theta: case 1############
p = Specifications()
p.S = 7
p.retire = 4
p.avg_earn_num_years = 50
p.yr_contrib = 55
p.alpha_db = np.ones((p.T + p.S, p.J)) * 0.2
p.g_y = np.ones(p.T) * 0.03
n_ddb1 = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
w_ddb1 = np.array([1.2, 1.1, 1.21, 1, 1.01, 0.99, 0.8])
e_ddb1 = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
per_rmn = n_ddb1.shape[0]
d_theta_empty = np.zeros_like(per_rmn)
deriv_DB_expected1 = np.array([0.33, 0.30525, 0.27225, 0.2175, 0.0, 0.0, 0.0])
args_ddb1 = (w_ddb1, e_ddb1, per_rmn, 0, 1, p)

#############non-zero d_theta: case 2############
p2 = Specifications()
p2.S = 7
p2.retire = 5
p2.last_career_yrs = 2
p2.yr_contrib = 55
p2.alpha_db = np.ones((p2.T + p2.S, p2.J)) * 0.2
p2.g_y = 0.03
n_ddb2 = np.array([0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
w_ddb1 = np.array([1.1, 1.21, 1, 1.01, 0.99, 0.8])
e_ddb1 = np.array([1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
per_rmn = n_ddb2.shape[0]
d_theta_empty = np.zeros_like(per_rmn)
# p2 keeps the default avg_earn_num_years=35 (3 periods), 5 periods credited
deriv_DB_expected2 = np.array([0.407, 0.363, 0.29, 0.2929, 0.0, 0.0])
args_ddb2 = (w_ddb1, e_ddb1, per_rmn, 0, 1, p2)

# Rate that varies over time: the derivative for a household of age s
# at time t is evaluated at the rate in effect when it retires, period
# t + R - s.  With S=7, R=4 and the rate doubling from period 2 on, the
# household of age 0 at t=0 retires in period 4 (0.4), age 1 in period 3
# (0.4), age 2 in period 2 (0.4), age 3 in period 1 (0.2).
p3 = copy.deepcopy(p)
p3.alpha_db = np.ones((p3.T + p3.S, p3.J)) * 0.2
p3.alpha_db[2:, :] = 0.4
deriv_DB_expected3 = deriv_DB_expected1 * np.array(
    [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0]
)
args_ddb3 = (
    np.array([1.2, 1.1, 1.21, 1, 1.01, 0.99, 0.8]),
    np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6]),
    7,
    0,
    1,
    p3,
)

test_data = [
    (args_ddb1, deriv_DB_expected1),
    (args_ddb2, deriv_DB_expected2),
    (args_ddb3, deriv_DB_expected3),
]


@pytest.mark.parametrize(
    "args,deriv_DB_expected",
    test_data,
    ids=[
        "non-zero d_theta: case 1",
        "non-zero d_theta: case 2",
        "time-varying alpha_db",
    ],
)
def test_deriv_DB(args, deriv_DB_expected):
    """
    Test of the pensions.deriv_DB() function.
    """
    w, e, per_rmn, t, j, p = args
    deriv_DB = pensions.deriv_DB(w, e, per_rmn, t, j, p)

    assert np.allclose(deriv_DB, deriv_DB_expected)


#############PS deriv SS or complete lifetimes############
p = Specifications()
p.S = 7
p.retire = 4
p.vpoint = 0.4
omegas = 1 / (p.S) * np.ones(p.S)
p.omega_SS = omegas
p.g_y = np.ones(p.T) * 0.03
per_rmn_dps1 = p.S
factor = 2
w = np.array([1.2, 1.1, 1.21, 1, 1.01, 0.99, 0.8])
e = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
deriv_PS_expected1 = np.array(
    [0.003168, 0.0029304, 0.0026136, 0.002088, 0, 0, 0]
)
args_dps1 = (w, e, per_rmn_dps1, factor, p)

##############PS deriv incomplete lifetimes############
p2 = Specifications()
p2.S = 7
p2.retire = 4
p2.vpoint = 0.4
omegas = 1 / (p2.S) * np.ones(p2.S)
p2.omega_SS = omegas
p2.g_y = 0.03
per_rmn_dps2 = 5
factor = 2
w = np.array([1.2, 1.1, 1.21, 1, 1.01, 0.99, 0.8])
e = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
deriv_PS_expected2 = np.array([0.0026136, 0.002088, 0, 0, 0])
args_dps2 = (w, e, per_rmn_dps2, factor, p2)
test_data = [(args_dps1, deriv_PS_expected1), (args_dps2, deriv_PS_expected2)]


@pytest.mark.parametrize(
    "args,deriv_PS_expected", test_data, ids=["SS/Complete", "Incomplete"]
)
def test_deriv_S(args, deriv_PS_expected):
    """
    Test of the pensions.deriv_PS() function.
    """
    w, e, per_rmn, factor, p = args

    deriv_PS = pensions.deriv_PS(w, e, per_rmn, factor, p)

    assert np.allclose(deriv_PS, deriv_PS_expected)


#############complete lifetimes, S = 4###################
p = Specifications()
p.S = 4
p.retire = 2
per_rmn = p.S
p.g_y = np.ones(p.T) * np.ones(p.T) * 0.03
p.g_n = np.ones(p.T) * 0.0
p.g_n_ss = 0.0
p.ndc_growth_rate = "LR GDP"
p.dir_growth_rate = "r"
p.tau_p = 0.3
p.k_ret = 0.4615
p.mort_rates_SS = np.array([0.01, 0.05, 0.3, 1])
w = np.array([1.2, 1.1, 1.21, 1])
e = np.array([1.1, 1.11, 0.9, 0.87])
r = np.ones(p.T) * 0.02
# annuity factor 1 + 0.7 / 1.02 (survival timing fixed in Issue #1268)
d_NDC_expected1 = np.array([0.34331811, 0.30818366, 0.0, 0.0])
args1 = (r, w, e, None, per_rmn, p)

#############Incomplete lifetimes###################
p2 = Specifications()
p2.S = 4
p2.retire = 2
per_rmn2 = 3
p2.g_y = np.ones(p2.T) * 0.04
p2.g_n = np.ones(p2.T) * 0.0
p2.g_n_ss = 0.0
p2.ndc_growth_rate = "LR GDP"
p2.dir_growth_rate = "LR GDP"
p2.tau_p = 0.3
p2.k_ret = 0.4615
p2.mort_rates_SS = np.array([0.1, 0.2, 0.4, 0.6, 1.0])
w2 = np.array([1.1, 1.21, 1.25])
e2 = np.array([1.11, 0.9, 1.0])
r2 = np.ones(p2.T) * 0.04
d_NDC_expected2 = np.array([0.34193542, 0.0, 0.0])
args2 = (r2, w2, e2, None, per_rmn2, p2)

test_data = [(args1, d_NDC_expected1), (args2, d_NDC_expected2)]


@pytest.mark.parametrize(
    "args,d_NDC_expected", test_data, ids=["SS/Complete", "Incomplete"]
)
def test_deriv_NDC(args, d_NDC_expected):
    """
    Test of the pensions.deriv_NDC() function.
    """
    r, w, e, Y, per_rmn, p = args
    d_NDC = pensions.deriv_NDC(r, w, e, Y, per_rmn, p)

    assert np.allclose(d_NDC, d_NDC_expected)


## For all parameterizations below ##
t = 1
shift = False
method = "SS"
theta = None

################pension benefit: DB############
p = Specifications()
p.pension_system = "Defined Benefits"
p.S = 7
p.retire = 4
p.avg_earn_num_years = 50
p.yr_contrib = 55
p.alpha_db = np.ones((p.T + p.S, p.J)) * 0.2
p.g_y = np.ones(p.T) * 0.03
w_db = np.array([1.2, 1.1, 1.21, 1.0, 1.01, 0.99, 0.8])
e_db = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
n_db = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
Y = None
j = 1
factor = 2
omegas = None
lambdas = 1
pension_expected_db = [0, 0, 0, 0, 0.433821727, 0.421000358, 0.408557917]
args_pb = (r, w_db, n_db, Y, theta, t, j, shift, method, e_db, factor, p)

################pension benefit: NDC############
p2 = Specifications()
p2.pension_system = "Notional Defined Contribution"
p2.ndc_growth_rate = "LR GDP"
p2.dir_growth_rate = "r"
p2.S = 4
p2.retire = 2
w_ndc = np.array([1.2, 1.1, 1.21, 1])
e_ndc = np.array([1.1, 1.11, 0.9, 0.87])
n_ndc = np.array([0.4, 0.45, 0.4, 0.3])
Y = None
j = 1
p2.g_y = np.ones(p2.T) * 0.03
p2.g_n_ss = 0.0
r = np.ones(p2.T) * 0.03
factor = 2
p2.tau_p = 0.3
p2.k_ret = 0.4615
p2.mort_rates_SS = np.array([0.01, 0.05, 0.3, 0.4, 1])
omegas = None
lambdas = 1
pension_expected_ndc = [0, 0, 0.26535745, 0.25751495]
args_ndc = (r, w_ndc, n_ndc, Y, theta, t, j, shift, method, e_ndc, factor, p2)

################pension benefit: PS############
p3 = Specifications()
p3.pension_system = "Points System"
p3.S = 7
p3.retire = 4
w_ps = np.array([1.2, 1.1, 1.21, 1.0, 1.01, 0.99, 0.8])
e_ps = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
n_ps = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
omegas = (1 / p3.S) * np.ones(p3.S)
p3.omega_SS = omegas
p3.vpoint = 0.4
factor = 2
Y = None
lambdas = 1
j = 1
p3.g_y = np.ones(p3.T) * 0.03
pension_expected_ps = [0, 0, 0, 0, 0.004164689, 0.004041603, 0.003922156]
args_ps = (r, w_db, n_db, Y, theta, t, j, shift, method, e_db, factor, p3)

## SS ##
p4 = Specifications()
p4.pension_system = "US-Style Social Security"
p4.S = 7
p4.retire = np.full((p4.T + p4.S, p4.S), 4)
w_ss = np.array([1.2, 1.1, 1.21, 1.0, 1.01, 0.99, 0.8])
e_ss = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
n_ss = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
omegas = (1 / p4.S) * np.ones(p4.S)
theta = np.array([0.4, 0.4])
p4.replacement_rate_adjust = np.ones((p4.T, p4.J))
pension_expected_ss = [0, 0, 0, 0, 0.404, 0.396, 0.32]
method = "TPI"
shift = False
# the cohort (1D) path takes the unadjusted scalar theta for group j
args_ss = (
    r,
    w_ss,
    n_ss,
    Y,
    theta[j],
    t,
    j,
    shift,
    method,
    e_ss,
    factor,
    p4,
)


test_data = [
    (args_pb, pension_expected_db),
    (args_ndc, pension_expected_ndc),
    (args_ps, pension_expected_ps),
    (args_ss, pension_expected_ss),
]


@pytest.mark.parametrize(
    "args,pension_expected", test_data, ids=["DB", "NDC", "PS", "SS"]
)
def test_pension_amount(args, pension_expected):
    """
    Test of pensions.pension_amount
    """
    r, w, n, Y, theta, t, j, shift, method, e, factor, p = args

    pension = pensions.pension_amount(
        r, w, n, Y, theta, t, j, shift, method, e, factor, p
    )
    assert np.allclose(pension, pension_expected)


############SS or complete lifetimes############
p = Specifications()
p.S = 3
p.retire = 2
per_rmn = p.S
p.g_n_ss = 0.0
p.g_y = np.ones(p.T) * np.ones(p.T) * 0.03
p.ndc_growth_rate = "LR GDP"
p.dir_growth_rate = "r"
w = np.array([1.2, 1.1, 1.21])
e = np.array([1.1, 1.11, 0.9])
r = np.ones(p.T) * 0.02
p.tau_p = 0.3
p.k_ret = 0.4615
delta_ret = 0.816476822
g_ndc = p.g_y[-1] + p.g_n_ss
p.mort_rates_SS = np.array([0.1, 0.2, 0.4, 1.0])
deriv_NDC_loop_expected1 = np.array([0.3430153, 0.30804772, 0.0])
d_theta_empty = np.zeros_like(w)
args3 = (w, e, per_rmn, g_ndc, delta_ret, d_theta_empty, p)

################Incomplete lifetimes#################
p2 = Specifications()
p2.S = 4
p2.retire = 2
per_rmn = 3
w2 = np.array([1.1, 1.21, 1.25])
e2 = np.array([1.11, 0.9, 1.0])
p2.g_y = np.ones(p.T) * 0.04
p2.g_n_ss = 0.0
p2.ndc_growth_rate = "LR GDP"
p2.dir_growth_rate = "r"
r = np.array([0.03, 0.04, 0.03])
p2.tau_p = 0.3
p2.k_ret = 0.4615
delta_ret2 = 0.896520810
g_ndc2 = p2.g_y[-1] + p2.g_n_ss
p2.mort_rates_SS = np.array([0.2, 0.4, 1.0])
deriv_NDC_loop_expected2 = np.array([0.3415314, 0.0, 0.0])
d_theta_empty = np.zeros(per_rmn)
args4 = (w2, e2, per_rmn2, g_ndc2, delta_ret2, d_theta_empty, p2)

test_data = [
    (args3, deriv_NDC_loop_expected1),
    (args4, deriv_NDC_loop_expected2),
]


@pytest.mark.parametrize(
    "args,deriv_NDC_loop_expected", test_data, ids=["SS", "incomplete"]
)
def test_deriv_NDC_loop(args, deriv_NDC_loop_expected):
    """
    Test of the pensions.deriv_NDC_loop() function.
    """
    w, e, per_rmn, g_ndc_value, delta_ret_value, d_theta, p = args

    print("TESTING", p.tau_p, delta_ret_value, g_ndc_value)
    deriv_NDC_loop = pensions.deriv_NDC_loop(
        w,
        e,
        per_rmn,
        p.S,
        p.retire,
        p.tau_p,
        g_ndc_value,
        delta_ret_value,
        d_theta,
    )

    assert np.allclose(deriv_NDC_loop, deriv_NDC_loop_expected)


############SS or complete lifietimes############
p = Specifications()
p.S = 4
p.retire = 2
p.g_y = np.ones(p.T) * np.ones(p.T) * 0.04
p.g_n_ss = 0.0
p.ndc_growth_rate = "LR GDP"
p.dir_growth_rate = "r"
r = 0.02
g_ndc_amount = p.g_y[-1] + p.g_n_ss
p.mort_rates_SS = np.array([0.1, 0.2, 0.4, 0.6, 1.0])
dir_delta_s_empty = np.zeros(p.S - p.retire + 1)
# 1 + (1 - 0.4) / 1.04: payments at ages 2 and 3
dir_delta_ret_expected1 = 1.576923077
surv_rates = np.zeros(p.S - p.retire + 1)
surv_rates = 1 - p.mort_rates_SS
args5 = (surv_rates, g_ndc_amount, dir_delta_s_empty, p)
test_data = [(args5, dir_delta_ret_expected1)]


@pytest.mark.parametrize("args,dir_delta_ret_expected", test_data, ids=["SS"])
def test_delta_ret_loop(args, dir_delta_ret_expected):
    """
    Test of the pensions.delta_ret_loop() function.
    """
    surv_rates, g_ndc_value, dir_delta_s_empty, p = args
    dir_delta = pensions.delta_ret_loop(p.S, p.retire, surv_rates, g_ndc_value)

    assert np.allclose(dir_delta, dir_delta_ret_expected)


#####################SS / Complete lifetimes############
p = Specifications()
p.S = 7
p.retire = 4
p.avg_earn_num_years = 50
p.yr_contrib = 55
p.alpha_db = np.ones((p.T + p.S, p.J)) * 0.2
p.g_y = np.ones(p.T) * 0.03
j = 1
w = np.array([1.2, 1.1, 1.21, 1.0, 1.01, 0.99, 0.8])
e = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
n = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
DB_expected1 = np.array([0, 0, 0, 0, 0.433821727, 0.421000358, 0.408557917])
args1 = (w, e, n, None, j, "SS", p)

# Same steady state, but with a replacement rate that differs across
# lifetime income groups: group j=1 keeps 0.2 and the other groups get
# a very different rate, so the result for j=1 is unchanged only if the
# group-specific rate is used.
p_J = copy.deepcopy(p)
p_J.alpha_db = np.ones((p_J.T + p_J.S, p_J.J)) * 0.9
p_J.alpha_db[:, 1] = 0.2
args1_J = (w, e, n, None, j, "SS", p_J)

#####################Incomplete############
p2 = Specifications()
p2.S = 7
p2.retire = 4
p2.avg_earn_num_years = 50
p2.yr_contrib = 55
p2.alpha_db = np.ones((p2.T + p2.S, p2.J)) * 0.2
p2.g_y = np.ones(p2.T) * 0.03
j = 1
w2 = np.array([1.21, 1.0, 1.01, 0.99, 0.8])
e2 = np.array(
    [
        [1.1, 1.1],
        [1.11, 1.11],
        [0.9, 0.9],
        [0.87, 0.87],
        [0.87, 0.87],
        [0.7, 0.7],
        [0.6, 0.6],
    ]
)
n2 = np.array([0.4, 0.42, 0.3, 0.2, 0.2])
p2.w_preTP = np.array([1.05])
p2.n_preTP = np.array(
    [
        [0.4, 0.4],
        [0.3, 0.3],
        [0.2, 0.2],
        [0.3, 0.3],
        [0.4, 0.4],
        [0.45, 0.45],
        [0.5, 0.5],
    ]
)
p2.e = e2
DB_expected2 = np.array([0, 0, 0.40132004, 0.389459241, 0.377948981])
args2 = (w2, e2, n2, 0, j, "TPI", p2)

# Incomplete lifetime straddling a change in the replacement rate.  This
# household is age 2 at t=0 (S=7, 5 periods remaining) so its benefits
# at ages 4, 5, 6 are paid in periods 2, 3, 4.  The rate doubles from
# period 3 on, so the age-4 benefit is unchanged and the age-5 and
# age-6 benefits double: the rate in effect when the benefit is paid
# applies, not the rate at retirement.
p2_tv = copy.deepcopy(p2)
p2_tv.alpha_db = np.ones((p2_tv.T + p2_tv.S, p2_tv.J)) * 0.2
p2_tv.alpha_db[3:, :] = 0.4
DB_expected2_tv = DB_expected2 * np.array([1.0, 1.0, 1.0, 2.0, 2.0])
args2_tv = (w2, e2, n2, 0, j, "TPI", p2_tv)

test_data = [
    (args1, DB_expected1),
    (args1_J, DB_expected1),
    (args2, DB_expected2),
    (args2_tv, DB_expected2_tv),
]


@pytest.mark.parametrize(
    "args,DB_expected",
    test_data,
    ids=[
        "SS/Complete",
        "SS/Complete, alpha_db varies by J",
        "Incomplete",
        "Incomplete, alpha_db varies over time",
    ],
)
def test_DB(args, DB_expected):
    """
    Test of the pensions.DB_amount() function.
    """
    w, e, n, t, j, method, p = args
    DB = pensions.DB_amount(w, e, n, t, j, method, p)

    assert np.allclose(DB, DB_expected)


def test_DB_cross_section_varies_by_J():
    """
    In the steady state with all groups computed at once (S x J inputs),
    each group's DB benefit should scale with its own replacement rate.
    """
    p_xs = Specifications()
    p_xs.S = 7
    p_xs.J = 3
    p_xs.retire = 4
    p_xs.avg_earn_num_years = 50
    p_xs.yr_contrib = 55
    p_xs.g_y = 0.03
    alpha_J = np.array([0.1, 0.2, 0.4])
    p_xs.alpha_db = np.tile(alpha_J.reshape(1, 3), (p_xs.T + p_xs.S, 1))
    w_xs = np.array([1.2, 1.1, 1.21, 1.0, 1.01, 0.99, 0.8])
    e_xs = np.tile(
        np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6]).reshape(7, 1),
        (1, 3),
    )
    n_xs = np.tile(
        np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2]).reshape(7, 1), (1, 3)
    )
    DB = pensions.DB_amount(w_xs, e_xs, n_xs, None, None, "SS", p_xs)
    assert DB.shape == (7, 3)
    # identical earnings histories, so benefits differ only by the rate
    assert np.allclose(DB[:, 1], DB_expected1)
    assert np.allclose(DB[:, 0], DB_expected1 * 0.5)
    assert np.allclose(DB[:, 2], DB_expected1 * 2.0)


def test_DB_time_path_consistent_with_cohort_solves():
    """
    With a replacement rate that varies over time and by group, the DB
    benefits computed for the full time path at once (the T x S x J
    branch used for aggregates) must agree with the benefits computed
    cohort by cohort (the partial- and full-lifetime branches used in
    the household solves), since both index the rate by the period in
    which the benefit is paid.
    """
    p_tp = Specifications()
    p_tp.S = 7
    p_tp.J = 2
    p_tp.T = 12
    p_tp.retire = 4
    p_tp.avg_earn_num_years = 50
    p_tp.yr_contrib = 55
    p_tp.g_y = 0.03
    rng = np.random.RandomState(3)
    p_tp.alpha_db = 0.1 + 0.3 * rng.rand(p_tp.T + p_tp.S, p_tp.J)
    p_tp.e = np.tile(
        np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6]).reshape(1, 7, 1),
        (p_tp.T + p_tp.S, 1, 2),
    )
    p_tp.e[:, :, 1] *= 1.5
    # constant wage and labor supply over time so that the pre-time-path
    # history used by the two branches is the same
    w_path = np.ones(p_tp.T) * 1.2
    n_ss = np.tile(
        np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2]).reshape(7, 1), (1, 2)
    )
    n_path = np.tile(n_ss.reshape(1, 7, 2), (p_tp.T, 1, 1))
    p_tp.n_preTP = n_ss
    DB_3D = pensions.DB_amount(w_path, None, n_path, 0, None, "TPI", p_tp)
    assert DB_3D.shape == (p_tp.T, p_tp.S, p_tp.J)
    for j in range(p_tp.J):
        # cohorts alive at t=0, of age a, with S - a periods remaining
        for a in range(1, p_tp.S):
            per_rmn = p_tp.S - a
            DB_1D = pensions.DB_amount(
                w_path[:per_rmn],
                p_tp.e[-1, a:, j],
                n_ss[a:, j],
                0,
                j,
                "TPI",
                p_tp,
            )
            path_vals = np.array(
                [DB_3D[tt, a + tt, j] for tt in range(per_rmn)]
            )
            assert np.allclose(DB_1D, path_vals), (j, a)
        # cohorts born at t >= 0 with full lifetimes inside the path
        for t0 in range(p_tp.T - p_tp.S + 1):
            DB_1D = pensions.DB_amount(
                w_path[t0 : t0 + p_tp.S],
                p_tp.e[-1, :, j],
                n_ss[:, j],
                t0,
                j,
                "TPI",
                p_tp,
            )
            path_vals = np.array([DB_3D[t0 + u, u, j] for u in range(p_tp.S)])
            assert np.allclose(DB_1D, path_vals), (j, t0)


def test_DB_partial_lifetime_uses_time_varying_e():
    """
    For a cohort alive when the time path begins (the partial-lifetime
    branch), the earnings profile used in the benefit formula must be
    the one in effect in the period each age is lived in, not the
    steady-state profile.  Check this against the full-lifetime branch
    called with the lifetime profile built by hand, and check that the
    answer differs from the one using the steady-state profile.
    """
    p_tv = Specifications()
    p_tv.S = 7
    p_tv.J = 2
    p_tv.T = 12
    p_tv.retire = 4
    p_tv.avg_earn_num_years = 50
    p_tv.yr_contrib = 55
    p_tv.g_y = 0.03
    p_tv.alpha_db = np.ones((p_tv.T + p_tv.S, p_tv.J)) * 0.2
    e_ss = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
    # profile drifts up over the path, settling at the steady state
    scale = np.linspace(0.6, 1.0, p_tv.T).reshape(p_tv.T, 1, 1)
    p_tv.e = scale * np.tile(e_ss.reshape(1, 7, 1), (p_tv.T, 1, 2))
    p_tv.e[:, :, 1] *= 1.5
    w_path = np.linspace(1.2, 1.3, p_tv.T)
    n_ss = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
    p_tv.n_preTP = np.tile(n_ss.reshape(7, 1), (1, 2))
    j = 1
    for t in range(0, 3):
        for a in range(1, p_tv.S):
            per_rmn = p_tv.S - a
            birth = t - a
            # lifetime path as seen by DB_amount's partial branch
            w_S = np.append(np.full(a, w_path[t]), w_path[t : t + per_rmn])
            n_S = np.append(p_tv.n_preTP[:a, j], n_ss[a:])
            periods = np.clip(birth + np.arange(p_tv.S), 0, p_tv.T - 1)
            e_S = p_tv.e[periods, np.arange(p_tv.S), j]
            expected = pensions.DB_amount(
                w_S, e_S, n_S, birth, j, "TPI", p_tv
            )[-per_rmn:]
            DB_partial = pensions.DB_amount(
                w_path[t : t + per_rmn],
                e_S[a:],
                n_ss[a:],
                t,
                j,
                "TPI",
                p_tv,
            )
            assert np.allclose(DB_partial, expected), (t, a)
            if per_rmn > p_tv.S - p_tv.retire:
                # a retiree whose benefit was computed before the SS
                # profile applies: the SS profile would give a different
                # (here larger) benefit
                DB_ss_e = pensions.DB_amount(
                    w_S, p_tv.e[-1, :, j], n_S, birth, j, "TPI", p_tv
                )[-per_rmn:]
                assert not np.allclose(DB_partial, DB_ss_e), (t, a)


################pension benefit derivative: DB############
p = Specifications()
p.pension_system = "Defined Benefits"
p.S = 7
p.retire = 4
per_rmn = p.S
p.avg_earn_num_years = 50
p.yr_contrib = 55
p.alpha_db = np.ones((p.T + p.S, p.J)) * 0.2
w_ddb = np.array([1.2, 1.1, 1.21, 1, 1.01, 0.99, 0.8])
e_ddb = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
p.g_y = np.ones(p.T) * 0.03
Y = None
r_ddb = np.ones(p.T) * 0.03
factor = 2
d_theta_expected_ddb = np.array(
    [0.33, 0.30525, 0.27225, 0.2175, 0.0, 0.0, 0.0]
)
args_ddb = (r_ddb, w_ddb, e_ddb, Y, per_rmn, factor, 0, 1, p)

################pension benefit derivative: NDC############
p2 = Specifications()
p2.pension_system = "Notional Defined Contribution"
p2.S = 4
p2.retire = 2
per_rmn = p2.S
w_dndc = np.array([1.2, 1.1, 1.21, 1])
e_dndc = np.array([1.1, 1.11, 0.9, 0.87])
p2.g_y = np.ones(p2.T) * 0.03
p2.g_n_ss = 0.0
p2.ndc_growth_rate = "LR GDP"
p2.dir_growth_rate = "r"
r_dndc = np.ones(p2.T) * 0.02
p2.tau_p = 0.3
p2.k_ret = 0.4615
p2.mort_rates_SS = np.array([0.01, 0.05, 0.3, 1])
d_theta_expected_dndc = np.array([0.34331811, 0.30818366, 0, 0])
Y = None
factor = 2
args_dndc = (r_dndc, w_dndc, e_dndc, Y, per_rmn, factor, 0, 1, p2)


################pension benefit derivative: PS############
p3 = Specifications()
p3.pension_system = "Points System"
p3.S = 7
p3.retire = 4
w_dps = np.array([1.2, 1.1, 1.21, 1, 1.01, 0.99, 0.8])
e_dps = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
p3.g_y = np.ones(p3.T) * 0.03
Y = None
factor = 2
r_dps = np.ones(p3.T) * 0.03
p3.vpoint = 0.4
omegas = 1 / (p3.S) * np.ones(p3.S)
p3.omega_SS = omegas
per_rmn_ps = 5
d_theta_expected_dps = np.array([0.0026136, 0.002088, 0, 0, 0])
args_dps = (r_dps, w_dps, e_dps, Y, per_rmn_ps, factor, 0, 1, p3)

test_data = [
    (args_ddb, d_theta_expected_ddb),
    (args_dndc, d_theta_expected_dndc),
    (args_dps, d_theta_expected_dps),
]


@pytest.mark.parametrize(
    "args,d_theta_expected", test_data, ids=["DB", "NDC", "PS"]
)
def test_deriv_theta(args, d_theta_expected):
    """
    Test of pensions.deriv_theta
    """
    r, w, e, Y, per_rmn, factor, t, j, p = args
    d_theta = pensions.deriv_theta(r, w, e, Y, per_rmn, factor, t, j, p)
    assert np.allclose(d_theta, d_theta_expected)


#############complete lifetimes, S = 4###################
p = Specifications()
p.S = 4
p.retire = 2
j = 1
w = np.array([1.2, 1.1, 1.21, 1])
e = np.array([1.1, 1.11, 0.9, 0.87])
n = np.array([0.4, 0.45, 0.4, 0.3])
p.g_y = np.ones(p.T) * 0.03
p.g_n_ss = 0.0
p.ndc_growth_rate = "LR GDP"
p.dir_growth_rate = "r"
r = np.ones(p.T) * 0.03
p.tau_p = 0.3
p.k_ret = 0.4615
p.mort_rates_SS = np.array([0.01, 0.05, 0.3, 0.4, 1])
NDC_expected1 = np.array([0, 0, 0.26535745, 0.25751495])
args1 = (w, e, n, r, None, None, j, "SS", p)

#############incomplete lifetimes###################
p2 = Specifications()
p2.S = 4
p2.retire = 2
j = 1
w = np.array([1.1, 1.21, 1])
e = np.array([[1.0, 1.0], [1.11, 1.11], [0.9, 0.9], [0.87, 0.87]])
n = np.array([0.45, 0.4, 0.3])
p2.w_preTP = np.array([1.05])
p2.n_preTP = np.array([[0.4, 0.4], [0.2, 0.2], [0.3, 0.3], [0.5, 0.5]])
p2.g_y = np.ones(p2.T) * 0.03
p2.g_n_ss = 0.0
p2.ndc_growth_rate = "LR GDP"
p2.dir_growth_rate = "r"
r = np.ones(p2.T) * 0.03
p2.tau_p = 0.3
p2.k_ret = 0.4615
p2.mort_rates_SS = np.array([0.01, 0.05, 0.3, 0.4, 1])
p2.e = e
# Pre-time-path wages are anchored to the period-0 wage of the passed
# path (w[0] = 1.1), not the old w_preTP attribute. Earlier expected
# values under the old convention (and with balances credited only through
# the period before retirement), kept for reference:
# NDC_expected2 = np.array([0, 0.25185784, 0.24441432])
# TODO: why move from numbers below to those above ?  Diff in numpy rounding??
# NDC_expected2 = np.array([0, 0.251721214, 0.244281728])
NDC_expected2 = np.array([0, 0.24368456, 0.23648259])
args2 = (w, e, n, r, None, 0, j, "TPI", p2)

test_data = [(args1, NDC_expected1), (args2, NDC_expected2)]


@pytest.mark.parametrize(
    "args,NDC_expected", test_data, ids=["SS/Complete", "Incomplete"]
)
def test_NDC(args, NDC_expected):
    """
    Test of the pensions.NDC() function.
    """
    w, e, n, r, Y, t, j, method, p = args
    NDC = pensions.NDC_amount(w, e, n, r, Y, t, j, method, p)
    assert np.allclose(NDC, NDC_expected)


#############complete lifetimes, S = 7###################
p = Specifications()
p.S = 7
p.retire = 4
p.vpoint = 0.4
j = 1
w = np.array([1.2, 1.1, 1.21, 1.0, 1.01, 0.99, 0.8])
e = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
n = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
p.g_y = np.ones(p.T) * 0.03
factor = 2
points_py_s = np.zeros(p.retire)
L_inc_avg_s = np.zeros(p.retire)
L_inc_avg = np.zeros(1)
PS = np.zeros(p.S)
PS_loop_expected = np.array(
    [0, 0, 0, 0, 0.004164689, 0.004041603, 0.003922156]
)
args1 = (w, e, n, p.retire, p.S, p.g_y, p.vpoint, factor, L_inc_avg_s, PS)

test_data = [(args1, PS_loop_expected)]


@pytest.mark.parametrize(
    "args,PS_loop_expected", test_data, ids=["SS/Complete"]
)
def test_PS_1dim_loop(args, PS_loop_expected):
    """
    Test of the pensions.PS_1dim_loop() function.
    """
    w, e, n, S_ret, S, g_y, vpoint, factor, L_inc_avg_s, PS = args
    PS_loop = pensions.PS_1dim_loop(
        w, e, n, S_ret, S, g_y, vpoint, factor, L_inc_avg_s, PS
    )
    assert np.allclose(PS_loop, PS_loop_expected)


#####################SS / Complete lifetimes############
p = Specifications()
p.S = 7
p.retire = 4
p.g_y = np.ones(p.T) * 0.03
j = 1
lambdas = 1
w = np.array([1.2, 1.1, 1.21, 1.0, 1.01, 0.99, 0.8])
e = np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6])
n = np.array([0.4, 0.45, 0.4, 0.42, 0.3, 0.2, 0.2])
omegas = (1 / p.S) * np.ones(p.S)
p.omega_SS = omegas
factor = 2
points_py_s = np.zeros(p.retire)
L_inc_avg_s = np.zeros(p.retire)
L_inc_avg = np.zeros(1)
PS = np.zeros(p.S)
p.vpoint = 0.4
PS_expected1 = np.array([0, 0, 0, 0, 0.004164689, 0.004041603, 0.003922156])
args1 = (w, e, n, j, factor, p)

####################Incomplete############
p2 = Specifications()
p2.S = 7
p2.retire = 4
p2.omega_SS = omegas
factor = 2
p2.g_y = np.ones(p2.T) * 0.03
p2.vpoint = 0.4
j = 1
lambdas = 1
points_py_s = np.zeros(p.retire)
L_inc_avg_s = np.zeros(p.retire)
L_inc_avg = np.zeros(1)
PS = np.zeros(p.S)
w2 = np.array([1.21, 1.0, 1.01, 0.99, 0.8])
e2 = np.array(
    [
        [1.1, 1.1],
        [1.11, 1.11],
        [0.9, 0.9],
        [0.87, 0.87],
        [0.87, 0.87],
        [0.7, 0.7],
        [0.6, 0.6],
    ]
)
n2 = np.array([0.4, 0.42, 0.3, 0.2, 0.2])
p2.w_preTP = np.array([1.05])
p2.n_preTP = np.array(
    [
        [0.4, 0.4],
        [0.3, 0.3],
        [0.2, 0.2],
        [0.3, 0.3],
        [0.4, 0.4],
        [0.45, 0.45],
        [0.5, 0.5],
    ]
)
p2.e = e2
# Pre-time-path wages anchored to the period-0 wage (w2[0] = 1.21)
PS_expected2 = np.array([0, 0, 0.003852672, 0.003738809, 0.00362831])
args2 = (w2, e2, n2, j, factor, p2)

test_data = [(args1, PS_expected1), (args2, PS_expected2)]


@pytest.mark.parametrize(
    "args,PS_expected", test_data, ids=["SS/Complete", "Incomplete"]
)
def test_get_PS(args, PS_expected):
    """
    Test of the pensions.get_PS() function.
    """
    w, e, n, j, factor, p = args
    PS = pensions.PS_amount(w, e, n, j, factor, p)
    print("PS inside of the test", PS)
    assert np.allclose(PS, PS_expected)


# Regression tests for the array/scalar bugs hit when the non-US pension
# systems run against a real Specifications object (Issues #1014 and #1075):
# p.retire is an array (time-varying since PR #433) but was passed as the
# scalar S_ret into the numba loops; p.g_y is a scalar but the loops index
# it; and in the SS the wage is a scalar but the loops index it as a path.
# The mock-parameter tests above pre-scalarize these inputs, so they never
# exercised the real interface.
@pytest.mark.parametrize(
    "system,updates",
    [
        (
            "Defined Benefits",
            {"alpha_db": [[0.02]], "yr_contrib": 35, "avg_earn_num_years": 40},
        ),
        ("Points System", {"vpoint": 0.5}),
        # The NDC growth-rate settings (ndc_growth_rate,
        # dir_growth_rate) became parameters with Issue #1169; tau_p
        # must be positive for the pension to be nonzero
        (
            "Notional Defined Contribution",
            {
                "tau_p": 0.1,
                "ndc_growth_rate": "LR GDP",
                "dir_growth_rate": "r",
            },
        ),
        (
            "Hybrid DB-NDC",
            {
                "alpha_db": [[0.02]],
                "yr_contrib": 35,
                "avg_earn_num_years": 40,
                "tau_p": 0.1,
                "ndc_growth_rate": "LR GDP",
                "dir_growth_rate": "r",
                "db_earn_cap_factor": [0.5],
                "dc_earn_cap_factor": [1.5],
                "avg_labor_inc_t1_model_units": 0.8,
            },
        ),
        (
            "Hybrid DB-FDC",
            {
                "alpha_db": [[0.02]],
                "yr_contrib": 35,
                "avg_earn_num_years": 40,
                "fdc_tau": 0.05,
                "db_earn_cap_factor": [0.5],
                "dc_earn_cap_factor": [1.5],
                "avg_labor_inc_t1_model_units": 0.8,
            },
        ),
    ],
    ids=["DB", "PS", "NDC", "Hybrid", "Hybrid DB-FDC"],
)
def test_pension_amount_with_real_specifications(system, updates):
    """
    pension_amount must accept a real Specifications object in the SS:
    retire is an array, g_y a scalar, and the steady-state wage a scalar.
    """
    p = Specifications()
    p.update_specifications(dict(updates, pension_system=system))
    j = 0
    w = 1.2  # steady-state wage is a scalar
    r, Y, factor = 0.05, 1.0, 100000.0
    n = 0.4 * np.ones(p.S)
    e = p.e[-1, :, j]
    theta = np.zeros(p.J)
    pension = pensions.pension_amount(
        r, w, n, Y, theta, None, j, False, "SS", e, factor, p
    )
    S_ret = int(p.retire[-1, -1])
    assert pension.shape == (p.S,)
    assert np.all(pension[:S_ret] == 0.0)
    assert np.all(pension[S_ret:] > 0.0)


@pytest.mark.parametrize(
    "system,updates",
    [
        ("US-Style Social Security", {}),
        ("Defined Benefits", {"alpha_db": [[0.01]], "yr_contrib": 40}),
        (
            "Points System",
            {"vpoint": 0.4, "points_growth_rate": "LR GDP"},
        ),
        (
            "Notional Defined Contribution",
            {
                "tau_p": 0.1,
                "ndc_growth_rate": "LR GDP",
                "dir_growth_rate": "r",
            },
        ),
        (
            "Hybrid DB-NDC",
            {
                "alpha_db": [[0.02]],
                "yr_contrib": 35,
                "avg_earn_num_years": 40,
                "tau_p": 0.1,
                "ndc_growth_rate": "LR GDP",
                "dir_growth_rate": "r",
                "db_earn_cap_factor": [0.5],
                "dc_earn_cap_factor": [1.5],
                "avg_labor_inc_t1_model_units": 0.8,
            },
        ),
        (
            "Hybrid DB-FDC",
            {
                "alpha_db": [[0.02]],
                "yr_contrib": 35,
                "avg_earn_num_years": 40,
                "fdc_tau": 0.05,
                "db_earn_cap_factor": [0.5],
                "dc_earn_cap_factor": [1.5],
                "avg_labor_inc_t1_model_units": 0.8,
            },
        ),
    ],
    ids=["SS", "DB", "PS", "NDC", "Hybrid", "Hybrid DB-FDC"],
)
def test_replacement_rate_adjust_applies_to_every_system(system, updates):
    """
    replacement_rate_adjust must scale benefits under every pension system.

    It was previously read only inside SS_amount, so setting it under any
    system other than US-Style Social Security was silently ignored.
    """

    def pension_for(adjust):
        p = Specifications()
        p.update_specifications(dict(updates, pension_system=system))
        adjust_arr = np.asarray(p.replacement_rate_adjust).copy()
        adjust_arr[:, :] = adjust
        p.replacement_rate_adjust = adjust_arr
        j = 0
        return pensions.pension_amount(
            0.05,
            1.2,
            0.4 * np.ones(p.S),
            1.0,
            0.1,
            None,
            j,
            False,
            "SS",
            p.e[-1, :, j],
            100000.0,
            p,
        )

    full = pension_for(1.0)
    halved = pension_for(0.5)
    assert np.any(full > 0.0), "test would be vacuous with a zero benefit"
    assert np.allclose(halved, 0.5 * full)


HYBRID_UPDATES = {
    "alpha_db": [[0.02]],
    "yr_contrib": 35,
    "avg_earn_num_years": 40,
    "tau_p": 0.1,
    "ndc_growth_rate": "LR GDP",
    "dir_growth_rate": "r",
}


def _hybrid_params(
    factor1, factor2, avg_inc=0.8, system="Hybrid DB-NDC", **updates
):
    """
    Specifications for the hybrid system (or another pension system
    with the hybrid cutoff parameters set); factor1 and factor2 may be
    single values (held constant over time) or lists of values by year,
    and avg_inc is the average labor income in the first model period,
    in model units. Further keyword arguments are passed to
    update_specifications.
    """

    def _path(f):
        # a single entered value would be indexed to remove trend
        # growth, so repeat it to hold the factor constant
        f = np.atleast_1d(f).tolist()
        return f * 2 if len(f) == 1 else f

    p = Specifications()
    p.update_specifications(
        dict(
            HYBRID_UPDATES,
            pension_system=system,
            db_earn_cap_factor=_path(factor1),
            dc_earn_cap_factor=_path(factor2),
            avg_labor_inc_t1_model_units=avg_inc,
            **updates,
        )
    )
    # labor supply before the time path, normally set by the TPI solver
    p.n_preTP = 0.4 * np.ones((p.S, p.J))
    return p


def test_earnings_band_at():
    """
    earnings_band_at returns the part of labor income between the
    cutoffs in effect at the period and age it was earned, and leaves it
    unchanged with lo = 0 and hi = inf. Periods outside the arrays read
    their first or last row, and a single column applies at every age.
    """
    x = np.array([0.2, 0.7, 1.2, 3.0])

    def band(x, lo, hi, period=0, age=0):
        return pensions.earnings_band_at(
            x,
            np.full((1, 1), float(lo)),
            np.full((1, 1), float(hi)),
            period,
            age,
        )

    assert np.allclose(band(x, 0.0, np.inf), x)
    assert np.allclose(band(x, 0.0, 1.0), [0.2, 0.7, 1.0, 1.0])
    assert np.allclose(band(x, 1.0, 2.0), [0.0, 0.0, 0.2, 1.0])
    assert np.isclose(band(1.2, 1.0, 2.0), 0.2)
    # a path by period (one column, applied at every age)
    lo, hi = np.array([[0.0], [1.0]]), np.array([[1.0], [2.0]])
    assert np.allclose(
        pensions.earnings_band_at(x, lo, hi, 0, 5), [0.2, 0.7, 1.0, 1.0]
    )
    assert np.allclose(
        pensions.earnings_band_at(x, lo, hi, 1, 5), [0.0, 0.0, 0.2, 1.0]
    )
    assert np.allclose(
        pensions.earnings_band_at(x, lo, hi, -3, 0),
        pensions.earnings_band_at(x, lo, hi, 0, 0),
    )
    assert np.allclose(
        pensions.earnings_band_at(x, lo, hi, 50, 0),
        pensions.earnings_band_at(x, lo, hi, 1, 0),
    )
    # cutoffs by period and age: the cohort's own cell applies
    lo = np.zeros((2, 3))
    hi = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0]])
    assert np.allclose(
        pensions.earnings_band_at(x, lo, hi, 1, 1), [0.2, 0.7, 1.2, 2.0]
    )
    assert np.allclose(
        pensions.earnings_band_at(x, lo, hi, 1, 2), [0.2, 0.7, 1.0, 1.0]
    )


@pytest.mark.parametrize("ndim", [1, 2], ids=["S", "SxJ"])
def test_DB_NDC_hybrid_amount_SS(ndim):
    """
    In the steady state the hybrid benefit equals the DB benefit on labor
    income capped at factor1 * avg_inc plus the NDC benefit on labor
    income between factor1 * avg_inc and factor2 * avg_inc.
    """
    factor1, factor2 = 0.5, 1.5
    p = _hybrid_params(factor1, factor2)
    r, w, ndc_rates = 0.05, 1.2, None
    if ndim == 1:
        # the top income group, whose earnings reach both bands
        j = p.J - 1
        e = p.e[-1, :, j]
        n = 0.4 * np.ones(p.S)
    else:
        j = None
        e = p.e[-1, :, :]
        n = 0.4 * np.ones((p.S, p.J))
    hybrid = pensions.DB_NDC_hybrid_amount(
        w, e, n, r, ndc_rates, None, j, "SS", p
    )
    # same benefits computed by hand from the labor supply that delivers
    # each band's labor income
    cut1 = factor1 * p.avg_labor_inc_t1_model_units
    cut2 = factor2 * p.avg_labor_inc_t1_model_units
    inc = w * e * n
    n_db = np.minimum(inc, cut1) / (w * e)
    n_ndc = np.clip(inc - cut1, 0.0, cut2 - cut1) / (w * e)
    db = pensions.DB_amount(w, e, n_db, None, j, "SS", p)
    ndc = pensions.NDC_amount(w, e, n_ndc, r, ndc_rates, None, j, "SS", p)
    assert np.any(ndc > 0.0) and np.any(db > 0.0)
    assert np.allclose(hybrid, db + ndc)
    # and the band cutoffs bind: both parts are below the uncapped ones
    assert np.all(db <= pensions.DB_amount(w, e, n, None, j, "SS", p) + 1e-12)


@pytest.mark.parametrize("method", ["SS", "TPI"])
def test_DB_NDC_hybrid_amount_limits(method):
    """
    With factor1 above all earnings the hybrid is the pure DB system, and
    with factor1 = 0 and factor2 above all earnings it is the pure NDC
    system. Checked on the full time-path array and the SS cross section.
    """
    big = 100.0
    r, ndc_rates = 0.05, None
    p_db = _hybrid_params(big, big)
    p_ndc = _hybrid_params(0.0, big)
    if method == "SS":
        w, t, j = 1.2, None, None
        e = p_db.e[-1, :, :]
        n = 0.4 * np.ones((p_db.S, p_db.J))
    else:
        # the full time-path array has at least S periods
        T = p_db.S + 5
        w, t, j = np.linspace(1.0, 1.2, T), 0, None
        # time-varying credited and discount rates along the path
        n_per = p_db.T + p_db.S
        ndc_rates = pensions.NDCRates(
            np.linspace(0.01, 0.03, n_per), np.linspace(0.03, 0.02, n_per)
        )
        e = p_db.e[-1, :, :]
        n = 0.4 * np.ones((T, p_db.S, p_db.J))
    assert np.allclose(
        pensions.DB_NDC_hybrid_amount(
            w, e, n, r, ndc_rates, t, j, method, p_db
        ),
        pensions.DB_amount(w, e, n, t, j, method, p_db),
    )
    assert np.allclose(
        pensions.DB_NDC_hybrid_amount(
            w, e, n, r, ndc_rates, t, j, method, p_ndc
        ),
        pensions.NDC_amount(w, e, n, r, ndc_rates, t, j, method, p_ndc),
    )


def test_DB_NDC_hybrid_amount_partial_path():
    """
    A cohort alive when the time path begins (partial lifetime path) is
    handled, and matches the DB limit when factor1 exceeds all earnings.
    """
    r, ndc_rates, j, t = 0.05, None, 0, 0
    p = _hybrid_params(100.0, 100.0)
    per_rmn = p.S // 2
    w = np.ones(per_rmn) * 1.1
    n = 0.4 * np.ones(per_rmn)
    e = p.e[-1, -per_rmn:, j]
    hybrid = pensions.DB_NDC_hybrid_amount(
        w, e, n, r, ndc_rates, t, j, "TPI", p
    )
    assert hybrid.shape == (per_rmn,)
    assert np.allclose(hybrid, pensions.DB_amount(w, e, n, t, j, "TPI", p))


@pytest.mark.parametrize("method", ["SS", "TPI"])
def test_DB_NDC_hybrid_amount_cutoffs_in_levels(method):
    """
    The cutoffs are factor * avg_labor_inc_t1_model_units, levels of
    labor income that do not move with the wage: scaling the factors by
    c and the average income by 1 / c leaves the benefit unchanged, and
    raising the wage moves more income above the cutoffs, so the
    benefit rises less than in proportion.
    """
    r, ndc_rates = 0.05, None
    p = _hybrid_params(0.5, 1.5, avg_inc=0.8)
    p_scaled = _hybrid_params(0.25, 0.75, avg_inc=1.6)
    if method == "SS":
        w, t, j = 1.2, None, None
        e = p.e[-1, :, :]
        n = 0.4 * np.ones((p.S, p.J))
    else:
        T = p.S + 5
        w, t, j = np.linspace(1.0, 1.2, T), 0, None
        e = p.e[-1, :, :]
        n = 0.4 * np.ones((T, p.S, p.J))
    base = pensions.DB_NDC_hybrid_amount(
        w, e, n, r, ndc_rates, t, j, method, p
    )
    assert np.any(base > 0.0)
    assert np.allclose(
        base,
        pensions.DB_NDC_hybrid_amount(
            w, e, n, r, ndc_rates, t, j, method, p_scaled
        ),
    )
    doubled = pensions.DB_NDC_hybrid_amount(
        2.0 * np.asarray(w), e, n, r, ndc_rates, t, j, method, p
    )
    assert np.all(doubled <= 2.0 * base + 1e-12)
    assert np.any(doubled < 2.0 * base - 1e-12)


def test_hybrid_factors_scalar_is_indexed():
    """
    A single value entered for an earnings cap factor (as in the defaults) is
    the initial value of a path with trend growth removed,
    init_val / e^{g_y t}; two or more values are used as given.
    """
    p = Specifications()
    t = np.arange(p.T + p.S)
    assert p.db_earn_cap_factor.shape == (p.T + p.S, p.S)
    assert np.allclose(
        p.db_earn_cap_factor, 1.0 * np.exp(-p.g_y * t)[:, np.newaxis]
    )
    assert np.allclose(
        p.dc_earn_cap_factor, 2.0 * np.exp(-p.g_y * t)[:, np.newaxis]
    )
    assert p.avg_labor_inc_t1_model_units == 1.0
    p.update_specifications(
        {
            "db_earn_cap_factor": [0.5],
            "dc_earn_cap_factor": [1.5, 1.5],
        }
    )
    assert np.allclose(
        p.db_earn_cap_factor, 0.5 * np.exp(-p.g_y * t)[:, np.newaxis]
    )
    assert np.allclose(p.dc_earn_cap_factor, 1.5)


def test_earn_cap_factors_deprecated_names():
    """
    The old names factor1_db_ndc_hybrid and factor2_db_ndc_hybrid set
    db_earn_cap_factor and dc_earn_cap_factor with a DeprecationWarning,
    and setting an old name together with its new name raises.
    """
    revision = {
        "factor1_db_ndc_hybrid": [0.5, 0.5],
        "factor2_db_ndc_hybrid": [1.5, 1.5],
    }
    p = Specifications()
    with pytest.warns(DeprecationWarning, match="has been renamed"):
        p.update_specifications(revision)
    assert list(revision) == [
        "factor1_db_ndc_hybrid",
        "factor2_db_ndc_hybrid",
    ]
    assert np.allclose(p.db_earn_cap_factor, 0.5)
    assert np.allclose(p.dc_earn_cap_factor, 1.5)
    assert not hasattr(p, "factor1_db_ndc_hybrid")
    with pytest.raises(ValueError):
        Specifications().update_specifications(
            {"factor1_db_ndc_hybrid": [0.5], "db_earn_cap_factor": [0.5]}
        )


def test_DB_NDC_hybrid_amount_bad_factors():
    """dc_earn_cap_factor below db_earn_cap_factor raises."""
    p = _hybrid_params(1.0, 2.0)
    p.db_earn_cap_factor = 3.0
    with pytest.raises(ValueError):
        pensions.DB_NDC_hybrid_amount(
            1.2,
            p.e[-1, :, 0],
            0.4 * np.ones(p.S),
            0.05,
            None,
            None,
            0,
            "SS",
            p,
        )


def _cap_inputs(p, method):
    """
    Inputs for pension_amount in the steady state (cross section over
    ages and lifetime income groups) or on the full time path, with
    labor supply rising in age so the cap binds for some but not all
    ages. Returns w, n, ndc_rates, t, j, e.
    """
    r = 0.05
    e = p.e[-1, :, :]
    n_s = np.linspace(0.2, 0.9, p.S).reshape(p.S, 1) * np.ones((1, p.J))
    if method == "SS":
        return 1.2, n_s, None, None, None, e
    T = p.S + 5
    n_per = p.T + p.S
    ndc_rates = pensions.NDCRates(
        np.linspace(0.01, 0.03, n_per), np.linspace(0.03, 0.02, n_per)
    )
    w = np.linspace(1.0, 1.2, T)
    n = np.tile(n_s.reshape(1, p.S, p.J), (T, 1, 1))
    return w, n, ndc_rates, 0, None, e


def _pension(p, method, w, n, ndc_rates, t, j, e):
    r, theta, factor = 0.05, np.zeros(p.J), 100000.0
    return pensions.pension_amount(
        r, w, n, ndc_rates, theta, t, j, False, method, e, factor, p
    )


def test_pension_earn_cap_default_off():
    """
    pension_earn_cap defaults to False, and with it off the Defined
    Benefits and Notional Defined Contribution benefits from
    pension_amount ignore the hybrid cutoff parameters.
    """
    assert not Specifications().pension_earn_cap
    cap = 0.3  # below most labor income, so it would bind if applied
    p_db = _hybrid_params(cap, cap, system="Defined Benefits")
    p_ndc = _hybrid_params(0.0, cap, system="Notional Defined Contribution")
    assert not p_db.pension_earn_cap
    w, n, ndc_rates, t, j, e = _cap_inputs(p_db, "SS")
    adj = pensions.replacement_rate_adjustment(None, t, j, "SS", p_db)
    assert np.allclose(
        _pension(p_db, "SS", w, n, ndc_rates, t, j, e),
        pensions.DB_amount(w, e, n, t, j, "SS", p_db) * adj,
    )
    assert np.allclose(
        _pension(p_ndc, "SS", w, n, ndc_rates, t, j, e),
        pensions.NDC_amount(w, e, n, 0.05, ndc_rates, t, j, "SS", p_ndc) * adj,
    )


@pytest.mark.parametrize("method", ["SS", "TPI"])
@pytest.mark.parametrize(
    "system", ["Defined Benefits", "Notional Defined Contribution"]
)
def test_pension_earn_cap_equals_degenerate_hybrid(system, method):
    """
    With pension_earn_cap True, the Defined Benefits benefit equals the
    hybrid benefit with an empty NDC band (factor1 = factor2), and the
    Notional Defined Contribution benefit equals the hybrid benefit
    with an empty DB band (factor1 = 0). The cap binds: the capped
    benefit is below the uncapped one for some household and never
    above it.
    """
    cap = 0.5
    if system == "Defined Benefits":
        factor1, factor2 = cap, cap
    else:
        factor1, factor2 = 0.0, cap
    p_cap = _hybrid_params(
        factor1, factor2, system=system, pension_earn_cap=True
    )
    p_hyb = _hybrid_params(factor1, factor2)
    p_off = _hybrid_params(factor1, factor2, system=system)
    w, n, ndc_rates, t, j, e = _cap_inputs(p_cap, method)
    capped = _pension(p_cap, method, w, n, ndc_rates, t, j, e)
    hybrid = _pension(p_hyb, method, w, n, ndc_rates, t, j, e)
    uncapped = _pension(p_off, method, w, n, ndc_rates, t, j, e)
    assert np.allclose(capped, hybrid)
    assert np.any(uncapped > 0.0)
    assert np.all(capped <= uncapped + 1e-12)
    assert np.any(capped < uncapped)


def test_pension_earn_cap_uses_own_cutoff():
    """
    The Defined Benefits cap is factor1 times average income and the
    Notional Defined Contribution cap is factor2 times average income,
    read in the period of each earning, so a capped benefit equals the
    band-aware function called with that cutoff path.
    """
    avg_inc = 0.8
    p_db = _hybrid_params(
        [0.4, 0.6],
        [2.0, 2.0],
        avg_inc=avg_inc,
        system="Defined Benefits",
        pension_earn_cap=True,
    )
    p_ndc = _hybrid_params(
        [0.1, 0.1],
        [0.5, 0.7],
        avg_inc=avg_inc,
        system="Notional Defined Contribution",
        pension_earn_cap=True,
    )
    w, n, ndc_rates, t, j, e = _cap_inputs(p_db, "TPI")
    adj_db = pensions.replacement_rate_adjustment(
        np.zeros(n.shape), t, j, "TPI", p_db
    )
    cut1, _ = pensions.pension_earn_caps(p_db)
    assert cut1.shape == (p_db.T + p_db.S, p_db.S)
    assert np.allclose(cut1[:3, 0], np.array([0.4, 0.6, 0.6]) * avg_inc)
    assert np.allclose(
        _pension(p_db, "TPI", w, n, ndc_rates, t, j, e),
        pensions.DB_amount(w, e, n, t, j, "TPI", p_db, earn_hi=cut1) * adj_db,
    )
    _, cut2 = pensions.pension_earn_caps(p_ndc)
    assert np.allclose(cut2[:3, 0], np.array([0.5, 0.7, 0.7]) * avg_inc)
    assert np.allclose(
        _pension(p_ndc, "TPI", w, n, ndc_rates, t, j, e),
        pensions.NDC_amount(
            w, e, n, 0.05, ndc_rates, t, j, "TPI", p_ndc, earn_hi=cut2
        )
        * adj_db,
    )


def test_pension_earn_cap_missing_attribute_is_off():
    """
    Specifications objects pickled before pension_earn_cap existed have
    no such attribute and are treated as uncapped.
    """
    p = _hybrid_params(0.3, 0.3, system="Defined Benefits")
    w, n, ndc_rates, t, j, e = _cap_inputs(p, "SS")
    expected = _pension(p, "SS", w, n, ndc_rates, t, j, e)
    del p.pension_earn_cap
    assert not hasattr(p, "pension_earn_cap")
    assert np.allclose(_pension(p, "SS", w, n, ndc_rates, t, j, e), expected)


def _best_years_by_hand(w, e, n, R, ny, g_y, u, cap=np.inf):
    """Average of the ny highest real earnings before R, as of age u."""
    earned = [min(w[s] * e[s] * n[s], cap) for s in range(R)]
    real = sorted(x / np.exp(g_y * (u - s)) for s, x in enumerate(earned))
    return sum(real[-ny:]) / ny


@pytest.mark.parametrize("cap", [np.inf, 0.45], ids=["no cap", "cap"])
def test_DB_best_years_by_hand(cap):
    """
    With best_years True, DB_1dim_loop averages the highest earnings
    before retirement, after any cap, and not the last ones.
    """
    S, R, ny, g_y = 7, 5, 2, 0.03
    band = (
        ()
        if np.isinf(cap)
        else (np.zeros((2 * S, S)), np.full((2 * S, S), cap))
    )
    args = (
        w,
        e,
        n,
        np.full(S, R),
        S,
        np.array([g_y]),
    )
    rates = (np.full(S, ny), np.full(S, 0.2), np.full(S, 4))
    best = pensions.DB_1dim_loop(
        *args, np.zeros(S), *rates, *band, best_years=True
    )
    last = pensions.DB_1dim_loop(*args, np.zeros(S), *rates, *band)
    expected = np.array(
        [
            (
                4 * 0.2 * _best_years_by_hand(w, e, n, R, ny, g_y, u, cap)
                if u >= R
                else 0.0
            )
            for u in range(S)
        ]
    )
    assert np.allclose(best, expected)
    # earnings peak early here, so the last years pay less
    assert np.all(best[R:] > last[R:])


def _best_years_params(best, **changes):
    p = Specifications()
    p.update_specifications(
        {
            "pension_system": "Defined Benefits",
            "alpha_db": [[0.02]],
            "yr_contrib": 35,
            "avg_earn_num_years": 10,
            "pension_avg_earn_years_best": best,
            **changes,
        }
    )
    return p


def test_DB_best_years_cohort_and_cross_section_agree():
    """
    With hours cut ten years before retirement, each household's own
    path (used in the household problem) and the full time path (used in
    the aggregates) give the same benefits based on the highest years,
    for cohorts born before and after the time path begins.
    """
    p = _best_years_params(True)
    T, j = 2 * p.S, 2
    S_ret = pensions.pension_periods(p)[2][-1, -1]
    n_age = np.where(np.arange(p.S) < S_ret - 10, 0.5, 0.1)
    n = np.tile(n_age.reshape(1, p.S, 1), (T, 1, p.J))
    p.n_preTP = n[0]
    w = np.linspace(1.0, 1.2, T)
    e = p.e[-1, :, :]
    full = pensions.DB_amount(w, e, n, 0, None, "TPI", p)
    # born S - 20 periods before the time path begins
    old = pensions.DB_amount(w[:20], e[-20:, j], n[0, -20:, j], 0, j, "TPI", p)
    assert np.allclose(old, np.diagonal(full[:, :, j], offset=p.S - 20)[:20])
    # born in period 5
    young = pensions.DB_amount(
        w[5 : 5 + p.S], e[:, j], n[0, :, j], 5, j, "TPI", p
    )
    assert np.allclose(young, np.diagonal(full[5:, :, j])[: p.S])
    last = pensions.DB_amount(
        w, e, n, 0, None, "TPI", _with_n_preTP(_best_years_params(False), n[0])
    )
    assert np.all(full >= last - 1e-12)
    assert np.any(full > last + 1e-6)


def _with_n_preTP(p, n_preTP):
    p.n_preTP = n_preTP
    return p


def test_DB_best_years_steady_state_shapes_agree():
    """
    The steady-state benefit is the same for one income group at a time
    and for all groups at once, and the highest years are found
    separately for each group.
    """
    p = _best_years_params(True)
    e = p.e[-1, :, :]
    n = 0.4 - 0.25 * np.linspace(0, 1, p.S).reshape(p.S, 1) ** np.arange(
        1, p.J + 1
    )
    together = pensions.DB_amount(1.2, e, n, None, None, "SS", p)
    for j in range(p.J):
        alone = pensions.DB_amount(1.2, e[:, j], n[:, j], None, j, "SS", p)
        assert np.allclose(alone, together[:, j])


def test_DB_best_years_whole_career():
    """
    When the averaging window is the whole working life, the highest and
    the last years are the same years.
    """
    pensions_paid = []
    for best in (True, False):
        p = _best_years_params(best)
        # one model period is one year at the default S
        career = int(pensions.pension_periods(p)[2][-1, -1])
        p.update_specifications({"avg_earn_num_years": career})
        assert pensions.pension_periods(p)[0][-1, -1] == career
        w, n, _, t, j, e = _cap_inputs(p, "SS")
        pensions_paid.append(pensions.DB_amount(w, e, n, t, j, "SS", p))
    assert np.allclose(*pensions_paid)


def test_DB_best_years_default_off():
    """
    The option is off by default, and Specifications objects pickled
    before it existed average the last years.
    """
    assert not Specifications().pension_avg_earn_years_best
    p = _best_years_params(False)
    w, n, _, t, j, e = _cap_inputs(p, "SS")
    n = n[::-1]  # labor supply falls with age, so the two rules differ
    last = pensions.DB_amount(w, e, n, t, j, "SS", p)
    best = pensions.DB_amount(w, e, n, t, j, "SS", _best_years_params(True))
    assert np.any(best > last + 1e-6)
    del p.pension_avg_earn_years_best
    assert np.allclose(pensions.DB_amount(w, e, n, t, j, "SS", p), last)


@pytest.mark.local
@pytest.mark.parametrize(
    "best_years", [False, True], ids=["last years", "best years"]
)
def test_SS_solve_defined_benefits(tmp_path, best_years):
    """
    The steady state must solve with the Defined Benefits pension system
    and produce positive aggregate pension outlays (Issue #1014 asked for
    model-run tests of each pension system; the analogous NDC and Points
    System runs should be added with the resolution of that issue).
    """
    from ogcore.execute import runner
    from ogcore import utils

    p = Specifications(baseline=True, num_workers=1)
    p.update_specifications(
        {
            "pension_system": "Defined Benefits",
            "alpha_db": [[0.02]],
            "yr_contrib": 35,
            "avg_earn_num_years": 40 if not best_years else 10,
            "pension_avg_earn_years_best": best_years,
        }
    )
    p.baseline_dir = p.output_base = str(tmp_path)
    runner(p, time_path=False, client=None)
    ss = utils.safe_read_pickle(str(tmp_path / "SS" / "SS_vars.pkl"))
    Y = np.asarray(ss["Y"]).sum()
    assert ss["agg_pension_outlays"] > 0.0
    assert 0.0 < ss["agg_pension_outlays"] / Y < 1.0


def test_hybrid_factors_time_varying_parameters():
    """
    The hybrid cutoffs are (T + S) x S arrays by period and age: values
    given by year are held at the last value entered and apply at every
    age, the two lists may have different lengths, and factor2 below
    factor1 in any period raises.
    """
    p = _hybrid_params([0.5, 0.6, 0.7], [1.5, 1.6])
    assert p.db_earn_cap_factor.shape == (p.T + p.S, p.S)
    assert p.dc_earn_cap_factor.shape == (p.T + p.S, p.S)
    assert np.allclose(
        p.db_earn_cap_factor[:4],
        np.array([0.5, 0.6, 0.7, 0.7])[:, np.newaxis],
    )
    assert np.allclose(
        p.dc_earn_cap_factor[:4],
        np.array([1.5, 1.6, 1.6, 1.6])[:, np.newaxis],
    )
    assert np.allclose(p.db_earn_cap_factor[-1], 0.7)
    with pytest.raises(ValueError, match="in every period"):
        _hybrid_params([0.5, 0.6, 2.0], [1.5, 1.6])


def _time_varying_hybrid_params():
    """Cutoffs that change in each of the first S + 10 years."""
    p0 = Specifications()
    n_years = p0.S + 10
    factor1 = np.linspace(0.3, 0.9, n_years)
    factor2 = np.linspace(1.0, 2.0, n_years)
    return _hybrid_params(factor1, factor2)


def test_DB_NDC_hybrid_amount_time_varying_cohort():
    """
    Along the time path a cohort's benefit uses the cutoffs in effect in
    the period of each earning: it equals the DB and NDC benefits on the
    labor supply that delivers each band's effective earnings, with the
    cutoffs read down the cohort's own path.
    """
    p = _time_varying_hybrid_params()
    r, ndc_rates, t = 0.05, None, 3
    j = p.J - 1
    w = np.linspace(1.0, 1.3, p.S)
    e = p.e[-1, :, j]
    n = 0.4 * np.ones(p.S)
    hybrid = pensions.DB_NDC_hybrid_amount(
        w, e, n, r, ndc_rates, t, j, "TPI", p
    )
    # the household is age 0 in period t, so age s is lived in t + s
    f1 = p.db_earn_cap_factor[t : t + p.S, 0]
    f2 = p.dc_earn_cap_factor[t : t + p.S, 0]
    cut1 = f1 * p.avg_labor_inc_t1_model_units
    cut2 = f2 * p.avg_labor_inc_t1_model_units
    inc = w * e * n
    n_db = np.minimum(inc, cut1) / (w * e)
    n_ndc = np.clip(inc - cut1, 0.0, cut2 - cut1) / (w * e)
    db = pensions.DB_amount(w, e, n_db, t, j, "TPI", p)
    ndc = pensions.NDC_amount(w, e, n_ndc, r, ndc_rates, t, j, "TPI", p)
    assert np.any(db > 0.0) and np.any(ndc > 0.0)
    assert np.allclose(hybrid, db + ndc)
    # the time variation matters: holding the cutoffs at their period-t
    # values gives a different benefit
    p_const = _hybrid_params(f1[0], f2[0])
    const = pensions.DB_NDC_hybrid_amount(
        w, e, n, r, ndc_rates, t, j, "TPI", p_const
    )
    assert not np.allclose(hybrid, const)


def test_DB_NDC_hybrid_amount_time_varying_3d_matches_cross_sections():
    """
    With constant wages and labor supply, the full time-path array the
    aggregates use agrees with the cross section of each period, so the
    two read the time-varying cutoffs at the same periods.
    """
    p = _time_varying_hybrid_params()
    r, ndc_rates = 0.05, None
    T = p.S + 5
    w_val = 1.1
    e = p.e[-1, :, :]
    n3 = 0.4 * np.ones((T, p.S, p.J))
    hybrid3 = pensions.DB_NDC_hybrid_amount(
        np.full(T, w_val), e, n3, r, ndc_rates, 0, None, "TPI", p
    )
    assert hybrid3.shape == (T, p.S, p.J)
    for tt in (0, 7, 40, T - 1):
        hybrid2 = pensions.DB_NDC_hybrid_amount(
            np.full(p.S, w_val),
            e,
            0.4 * np.ones((p.S, p.J)),
            r,
            ndc_rates,
            tt,
            None,
            "TPI",
            p,
        )
        assert np.allclose(hybrid3[tt], hybrid2)
    # and the benefits change over time as the cutoffs do
    assert not np.allclose(hybrid3[0], hybrid3[40])


def test_DB_NDC_hybrid_amount_earn_cap_regime():
    """
    A pension regime that changes db_earn_cap_factor for younger
    cohorts only gives cutoffs by period and age. The full time-path
    array agrees with the cross section of each period and with the
    lifetime of a covered cohort, the regime changes the benefits of
    the cohorts it covers, and it leaves those of older cohorts
    unchanged.
    """
    year = Specifications().start_year + 10
    regime = {"year": year, "max_age_at_start": 45, "db_earn_cap_factor": 0.6}
    p = _hybrid_params(0.3, 1.0, pension_regimes=[regime])
    p0 = _hybrid_params(0.3, 1.0)
    r, ndc_rates = 0.05, None
    T = p.S + 30
    w_val, n_val = 1.1, 0.4
    e = p.e[-1, :, :]
    n3 = n_val * np.ones((T, p.S, p.J))
    w3 = np.full(T, w_val)
    hybrid3 = pensions.DB_NDC_hybrid_amount(
        w3, e, n3, r, ndc_rates, 0, None, "TPI", p
    )
    base3 = pensions.DB_NDC_hybrid_amount(
        w3, e, n3, r, ndc_rates, 0, None, "TPI", p0
    )
    for tt in (0, 12, 40, T - 1):
        hybrid2 = pensions.DB_NDC_hybrid_amount(
            np.full(p.S, w_val),
            e,
            n_val * np.ones((p.S, p.J)),
            r,
            ndc_rates,
            tt,
            None,
            "TPI",
            p,
        )
        assert np.allclose(hybrid3[tt], hybrid2)
    # a cohort born in period 5 is 25 years old in the regime year, so
    # covered from then on; its lifetime matches the diagonal of the
    # full array
    t_birth, j = 5, p.J - 1
    cohort = pensions.DB_NDC_hybrid_amount(
        np.full(p.S, w_val),
        e[:, j],
        n_val * np.ones(p.S),
        r,
        ndc_rates,
        t_birth,
        j,
        "TPI",
        p,
    )
    diag = hybrid3[t_birth + np.arange(p.S), np.arange(p.S), j]
    assert np.allclose(cohort, diag)
    base_diag = base3[t_birth + np.arange(p.S), np.arange(p.S), j]
    assert not np.allclose(diag, base_diag)
    # a cohort aged 60 in the regime year (period 10) is not covered:
    # its benefits are those without the regime
    rows = np.arange(10, T)
    ages = (60 - p.starting_age) + rows - 10
    keep = ages < p.S
    rows, ages = rows[keep], ages[keep]
    assert np.allclose(hybrid3[rows, ages, :], base3[rows, ages, :])


@pytest.mark.local
def test_SS_solve_hybrid_db_ndc(tmp_path):
    """
    The steady state must solve with the hybrid DB-NDC pension system
    and produce positive aggregate pension outlays.
    """
    from ogcore.execute import runner
    from ogcore import utils

    p = Specifications(baseline=True, num_workers=1)
    p.update_specifications(
        dict(
            HYBRID_UPDATES,
            pension_system="Hybrid DB-NDC",
            db_earn_cap_factor=[0.5],
            dc_earn_cap_factor=[1.5],
            avg_labor_inc_t1_model_units=0.8,
        )
    )
    p.baseline_dir = p.output_base = str(tmp_path)
    runner(p, time_path=False, client=None)
    ss = utils.safe_read_pickle(str(tmp_path / "SS" / "SS_vars.pkl"))
    Y = np.asarray(ss["Y"]).sum()
    assert ss["agg_pension_outlays"] > 0.0
    assert 0.0 < ss["agg_pension_outlays"] / Y < 1.0


def test_pension_periods_conversion_and_bounds():
    """
    The calendar-year pension parameters are converted to model periods
    by rounding S/80 * years, with no shift, so the average is taken over
    ``avg_earn_num_years`` years and ``yr_contrib`` years are credited.
    A window shorter than one model period or longer than the working
    life (which would index before the start of the lifetime) raises.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_system": "Defined Benefits",
            "alpha_db": [[0.02]],
            "yr_contrib": 40,
            "avg_earn_num_years": 35,
        }
    )
    ny, cy, S_ret = pensions.pension_periods(p)
    assert ny.shape == cy.shape == S_ret.shape == (p.T + p.S, p.S)
    assert (ny[-1, -1], cy[-1, -1], S_ret[-1, -1]) == (
        35,
        40,
        int(p.retire[-1, -1]),
    )
    n = np.linspace(0.5, 0.2, p.S)
    e = np.asarray(p.e)[-1, :, 0]
    assert np.isfinite(pensions.DB_amount(1.0, e, n, None, 0, "SS", p)).all()
    # window exactly the working life is allowed
    p.avg_earn_num_years = int(p.retire[-1, -1])
    assert np.all(pensions.pension_periods(p)[0] == int(p.retire[-1, -1]))
    # one year longer would index before the first period of life
    p.avg_earn_num_years = int(p.retire[-1, -1]) + 1
    with pytest.raises(ValueError, match="working life"):
        pensions.DB_amount(1.0, e, n, None, 0, "SS", p)
    with pytest.raises(ValueError, match="working life"):
        pensions.replacement_rate_vals(n, 1.0, 1e5, 0, p)
    # a one-year window is one period under Social Security, not 0/0
    p.avg_earn_num_years = 1
    theta = pensions.replacement_rate_vals(n, 1.0, 1e5, 0, p)
    assert np.isfinite(theta).all()
    # fewer than one model period
    p.S = 40
    with pytest.raises(ValueError, match="at least one model period"):
        pensions.pension_periods(p)


def test_DB_amount_first_doughnut_ring_t_none():
    """
    TPI.firstdoughnutring solves the household in its last period of life
    at t = 0 and passes t = None with method 'TPI_scalar'.  DB_amount must
    treat that as period 0 rather than raise on ``t - (S - per_rmn)``.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_system": "Defined Benefits",
            "alpha_db": [[0.02]],
            "yr_contrib": 35,
            "avg_earn_num_years": 40,
        }
    )
    p.n_preTP = np.full((p.S, p.J), 0.4)
    j = 0
    w, n, e = 1.2, np.array([0.3]), np.asarray(p.e)[-1, -1:, j]
    scalar = pensions.DB_amount(w, e, n, None, j, "TPI_scalar", p)
    period0 = pensions.DB_amount(w, e, n, 0, j, "TPI_scalar", p)
    assert np.isfinite(scalar).all()
    assert np.allclose(scalar, period0)
    # the oldest household at t = 0 is paid under the period-0 rate
    alpha_path = np.full((p.T + p.S, p.J), 0.02)
    alpha_path[0, :] = 0.05
    p.alpha_db = alpha_path
    raised = pensions.DB_amount(w, e, n, None, j, "TPI_scalar", p)
    assert np.allclose(raised, period0 * 0.05 / 0.02)


def test_replacement_rate_adjustment_indexes_by_cohort_year():
    """
    On the time path the adjustment must vary with each cohort's own year.

    A single adjust[t] applied to the whole path would pass a constant-
    adjustment test and silently flatten a glide, so this checks the
    per-row offset directly.
    """
    p = Specifications()
    j, t, length = 0, 3, 5
    adjust = np.ones((p.T + p.S, p.J))
    adjust[:, j] = np.arange(p.T + p.S) + 1.0
    p.replacement_rate_adjust = adjust
    expected = np.arange(t, t + length) + 1.0

    two_d = pensions.replacement_rate_adjustment(
        np.ones((length, p.S)), t, j, "TPI", p
    )
    assert np.allclose(two_d.flatten(), expected)

    three_d = pensions.replacement_rate_adjustment(
        np.ones((length, p.S, p.J)), t, None, "TPI", p
    )
    assert np.allclose(three_d[:, 0, j], expected)

    # a 1D array is one cohort's remaining lifetime from period t, so
    # it takes the same per-year slice rather than a single adjust[t]
    one_d = pensions.replacement_rate_adjustment(
        np.ones(length), t, j, "TPI", p
    )
    assert np.allclose(one_d, expected)

    # the steady state takes the terminal value
    ss = pensions.replacement_rate_adjustment(np.ones(p.S), None, j, "SS", p)
    assert np.isclose(ss, adjust[-1, j])


def _glide_params(j, switch_year, cut, regimes=None):
    """
    Specifications with replacement_rate_adjust = 1 before switch_year
    and = cut from switch_year on, for lifetime income group j only,
    and optionally a list of pension regimes.
    """
    p = Specifications()
    if regimes is not None:
        p.update_specifications({"pension_regimes": regimes})
    adjust = np.ones((p.T + p.S, p.J))
    adjust[switch_year:, j] = cut
    p.replacement_rate_adjust = adjust
    return p


# retirement age 67 from 2030 for everyone at or below age 54 in 2030;
# older households keep the base retirement age of 65
GRANDFATHERED_67 = [
    {"year": 2030, "max_age_at_start": 54, "retirement_age": 67}
]


def test_retirement_mask_follows_each_cohort():
    """
    retirement_mask must read each household's own retirement age: on
    the household (cohort) path that is the diagonal of p.retire, and
    the cross-section masks must agree with it cell by cell.
    """
    p = Specifications()
    p.update_specifications({"pension_regimes": GRANDFATHERED_67})
    S, T = p.S, p.T
    ages = np.arange(S)
    base, raised = 44, 46  # model periods for ages 65 and 67
    assert np.unique(p.retire).tolist() == [base, raised]

    # steady state: the final row, one age earlier when shift is True
    ss = pensions.retirement_mask(None, None, False, "SS", 1, p)
    assert np.array_equal(ss, ages >= raised)
    ss_shift = pensions.retirement_mask(None, None, True, "SS", 1, p)
    assert np.array_equal(ss_shift, ages >= raised - 1)
    assert pensions.retirement_mask(None, None, False, "SS", 2, p).shape == (
        S,
        1,
    )

    # the oldest household in period 0 is retired
    assert pensions.retirement_mask(None, None, False, "TPI_scalar", 1, p)

    # a cohort born in 2032 (t = 7) is under the regime for its whole life
    born_later = pensions.retirement_mask(7, S, False, "TPI", 1, p)
    assert np.array_equal(born_later, ages >= raised)

    # households alive in period 0 solve partial lifetimes from t = 0.
    # Aged 60 in 2030 (55 in 2025, 45 periods left): above the cutoff,
    # so the base age applies. Aged 50 in 2030 (45 in 2025, 55 periods
    # left): the regime applies.
    for age_2025, expected in [(55, base), (45, raised)]:
        s0 = age_2025 - p.starting_age
        length = S - s0
        mask = pensions.retirement_mask(0, length, False, "TPI", 1, p)
        assert mask.shape == (length,)
        assert np.array_equal(mask, ages[s0:] >= expected)

    # cross sections agree with the cohort paths cell by cell
    two_d = pensions.retirement_mask(0, T, False, "TPI", 2, p)
    three_d = pensions.retirement_mask(0, T, False, "TPI", 3, p)
    assert two_d.shape == (T, S) and three_d.shape == (T, S, 1)
    assert np.array_equal(three_d[:, :, 0], two_d)
    assert np.array_equal(np.diagonal(two_d[7 : 7 + S, :]), born_later)
    s0 = 45 - p.starting_age
    assert np.array_equal(
        np.diagonal(two_d[:S, :], offset=s0),
        pensions.retirement_mask(0, S - s0, False, "TPI", 1, p),
    )
    # In 2045 (t = 20) the household aged 65 (age 50 in 2030) is under
    # the regime and not yet retired, while the one aged 66 (51 in
    # 2030) is retired. In 2029 (t = 4) age 65 is retired under the
    # base age.
    assert not two_d[20, base] and two_d[20, raised]
    assert two_d[4, base]

    with pytest.raises(ValueError, match="method"):
        pensions.retirement_mask(0, S, False, "nope", 1, p)


def test_household_path_pension_uses_year_of_payment():
    """
    On the household (cohort) path the replacement rate adjustment must
    be the factor for the year each benefit is paid, applied once.

    TPI used to pre-scale theta by the factor before passing it to the
    household problem, and SS_amount then scaled it again. For a uniform
    cut the household saw the factor squared. For a glide path it saw
    the factor for its entry year, so a cohort entering before the cut
    planned on full benefits that the aggregates never paid.
    """
    j, t, theta_j, cut = 2, 5, 0.4, 0.5
    switch_year = 30
    p = _glide_params(j, switch_year, cut)
    w = np.ones(p.S)
    n = 0.3 * np.ones(p.S)
    pension = pensions.pension_amount(
        np.full(p.S, 0.04),
        w,
        n,
        1.0,
        theta_j,
        t,
        j,
        False,
        "TPI",
        p.e[t, :, j],
        1.0,
        p,
    )
    cohort_retire = np.diagonal(p.retire[t : t + p.S, :])
    assert np.all(cohort_retire == cohort_retire[0])
    retire = int(cohort_retire[0])
    years_paid = t + np.arange(retire, p.S)
    expected = theta_j * p.replacement_rate_adjust[years_paid, j] * w[retire:]
    assert np.all(expected[years_paid >= switch_year] == theta_j * cut)
    assert np.all(expected[years_paid < switch_year] == theta_j)
    assert np.allclose(pension[:retire], 0.0)
    assert np.allclose(pension[retire:], expected)

    # the same holds through net_taxes, which is what the FOCs call
    z = np.zeros(p.S)
    num_params = len(p.etr_params[0][0])
    etr = np.array(
        [
            [p.etr_params[t + s][s][i] for i in range(num_params)]
            for s in range(p.S)
        ]
    )

    def net_tax(p_):
        return tax.net_taxes(
            np.full(p.S, 0.04),
            w,
            np.full(p.S, 0.5),
            n,
            z,
            1.0,
            z,
            z,
            theta_j,
            t,
            j,
            False,
            "TPI",
            p.e[t, :, j],
            etr,
            p_,
        )

    p_full = _glide_params(j, switch_year, 1.0)
    multiplier = 1 - (net_tax(p) - net_tax(p_full))[retire:] / theta_j
    assert np.allclose(multiplier, p.replacement_rate_adjust[years_paid, j])


@pytest.mark.parametrize(
    "regimes", [None, GRANDFATHERED_67], ids=["no regime", "grandfathered"]
)
def test_household_path_pension_matches_pension_mat(regimes):
    """
    The pension a cohort faces in its own household problem must equal the
    diagonal of the (T, S, J) pension array that TPI saves and aggregates,
    both for a cohort born along the path and for one alive at t = 0,
    whether or not a regime changes the retirement age by cohort.
    """
    j = 1
    p = _glide_params(j, 20, 0.6, regimes)
    S, T = p.S, p.T
    rng = np.random.default_rng(0)
    w_path = 1.0 + 0.1 * rng.random(T + S)
    n_path = 0.2 + 0.3 * rng.random((T + S, S, p.J))
    theta = 0.3 + 0.1 * np.arange(p.J)

    pension_mat = pensions.pension_amount(
        np.full(T, 0.04),
        w_path[:T],
        n_path[:T, :, :],
        1.0,
        theta,
        0,
        None,
        False,
        "TPI",
        p.e,
        1.0,
        p,
    )

    def cohort_pension(t, length):
        return pensions.pension_amount(
            np.full(length, 0.04),
            w_path[t : t + length],
            np.diag(n_path[t : t + S, :, j], S - length),
            1.0,
            theta[j],
            t,
            j,
            False,
            "TPI",
            p.e[t, :, j],
            1.0,
            p,
        )

    # a cohort born in period 7, and one aged 45 in 2025 (35 periods in,
    # 45 left) that the grandfathered regime does and does not cover
    first_retired = []
    for t, length in [(7, S), (0, S - 25), (0, S - 35)]:
        cohort = cohort_pension(t, length)
        expected = np.diagonal(pension_mat[t : t + S, :, j], S - length)
        assert np.any(cohort > 0.0), "vacuous with a zero benefit"
        assert np.allclose(cohort, expected)
        first_retired.append(S - length + np.argmax(cohort > 0.0))
    if regimes is None:
        assert first_retired == [44, 44, 44]
    else:
        # born in 2032 and aged 50 in 2030 retire at 67; aged 60 in 2030
        # keeps 65
        assert first_retired == [46, 46, 44]


@pytest.mark.local
def test_SS_solve_notional_defined_contribution(tmp_path):
    """
    The steady state must solve with the Notional Defined Contribution
    pension system and produce positive aggregate pension outlays (the
    NDC counterpart to test_SS_solve_defined_benefits, Issue #1014).
    """
    from ogcore.execute import runner
    from ogcore import utils

    p = Specifications(baseline=True, num_workers=1)
    p.update_specifications(
        {
            "pension_system": "Notional Defined Contribution",
            "tau_p": 0.1,
            "ndc_growth_rate": "LR GDP",
            "dir_growth_rate": "r",
        }
    )
    p.baseline_dir = p.output_base = str(tmp_path)
    runner(p, time_path=False, client=None)
    ss = utils.safe_read_pickle(str(tmp_path / "SS" / "SS_vars.pkl"))
    Y = np.asarray(ss["Y"]).sum()
    assert ss["agg_pension_outlays"] > 0.0
    assert 0.0 < ss["agg_pension_outlays"] / Y < 1.0


@pytest.mark.local
def test_SS_solve_points_system(tmp_path):
    """
    The steady state must solve with the Points System pension system
    and produce positive aggregate pension outlays (the Points System
    counterpart to test_SS_solve_defined_benefits, Issue #1014).
    """
    from ogcore.execute import runner
    from ogcore import utils

    p = Specifications(baseline=True, num_workers=1)
    p.update_specifications(
        {
            "pension_system": "Points System",
            "vpoint": 0.5,
        }
    )
    p.baseline_dir = p.output_base = str(tmp_path)
    runner(p, time_path=False, client=None)
    ss = utils.safe_read_pickle(str(tmp_path / "SS" / "SS_vars.pkl"))
    Y = np.asarray(ss["Y"]).sum()
    assert ss["agg_pension_outlays"] > 0.0
    assert 0.0 < ss["agg_pension_outlays"] / Y < 1.0


# A reform that moves cohorts aged 54 or younger in 2030 to a later
# retirement age and new DB and NDC parameters; older households keep
# the base system
DB_NDC_REFORM = [
    {
        "year": 2030,
        "max_age_at_start": 54,
        "retirement_age": 67,
        "alpha_db": 0.015,
        "avg_earn_num_years": 45,
        "yr_contrib": 38,
        "tau_p": 0.15,
        "k_ret": 0.3,
        "indR": 0.1,
    }
]


def _full_path_and_cohort_pensions(p, j, T_path, ndc_rates=None):
    """
    Pension benefits for the full (T_path, S, J) time path and, for a
    set of cohorts, from the household's own lifetime path, with a
    constant wage and labor supply so that both read the same history.
    """
    S = p.S
    p.n_preTP = np.full((S, p.J), 0.4)
    n3 = np.full((T_path, S, p.J), 0.4)
    w = np.full(T_path, 1.2)
    theta = np.zeros(p.J)
    full = pensions.pension_amount(
        np.full(T_path, 0.05),
        w,
        n3,
        ndc_rates,
        theta,
        0,
        None,
        False,
        "TPI",
        p.e,
        1e5,
        p,
    )
    cohorts = {}
    # households alive at t = 0 of age a (S - a periods remaining)
    for a in [0, 10, 25, 30, 35, 50, 60, 70, S - 1]:
        per_rmn = S - a
        cohorts[("alive", a)] = pensions.pension_amount(
            np.full(per_rmn, 0.05),
            np.full(per_rmn, 1.2),
            0.4 * np.ones(per_rmn),
            ndc_rates,
            theta[j],
            0,
            j,
            False,
            "TPI",
            p.e[-1, a:, j],
            1e5,
            p,
        )
    # households born in period t0 with full lifetimes
    for t0 in [0, 5, 20]:
        cohorts[("born", t0)] = pensions.pension_amount(
            np.full(S, 0.05),
            np.full(S, 1.2),
            0.4 * np.ones(S),
            ndc_rates,
            theta[j],
            t0,
            j,
            False,
            "TPI",
            p.e[-1, :, j],
            1e5,
            p,
        )
    return full, cohorts


@pytest.mark.parametrize(
    "system,updates",
    [
        (
            "Defined Benefits",
            {"alpha_db": [[0.02]], "yr_contrib": 35, "avg_earn_num_years": 40},
        ),
        (
            "Notional Defined Contribution",
            {
                "tau_p": 0.1,
                "ndc_growth_rate": "LR GDP",
                "dir_growth_rate": "r",
            },
        ),
    ],
    ids=["DB", "NDC"],
)
@pytest.mark.parametrize(
    "regimes", [None, DB_NDC_REFORM], ids=["base", "reform"]
)
def test_db_ndc_household_path_matches_full_path(system, updates, regimes):
    """
    Under the DB and NDC systems the benefit computed on a household's
    own lifetime path (the partial- and full-lifetime branches used in
    the household solves) must equal the diagonal of the (T, S, J)
    array used for the aggregates, both with the base parameters and
    under a grandfathered reform that changes the retirement age and
    the system parameters by cohort. Each cohort's first benefit must
    arrive at its own retirement age.
    """
    p = Specifications()
    revision = dict(updates, pension_system=system)
    if regimes is not None:
        revision["pension_regimes"] = regimes
    p.update_specifications(revision)
    j = 0
    S, T_path = p.S, 120
    full, cohorts = _full_path_and_cohort_pensions(p, j, T_path)
    assert full.shape == (T_path, S, p.J)
    assert np.all(full >= 0.0)
    for (kind, k), cohort in cohorts.items():
        if kind == "alive":
            a, t0 = k, 0
        else:
            a, t0 = 0, k
        length = len(cohort)
        on_path = min(length, T_path - t0)
        expected = np.array(
            [full[t0 + tt, a + tt, j] for tt in range(on_path)]
        )
        assert np.allclose(cohort[:on_path], expected), (kind, k)
        assert np.any(cohort > 0.0), (kind, k)
        first = a + np.argmax(cohort > 0.0)
        # the first age at which the cohort is at or past its own
        # retirement period, read down its diagonal of p.retire
        ages = np.arange(a, S)
        own = np.diagonal(p.retire[t0 : t0 + S, :], offset=a)
        assert first == ages[np.argmax(ages >= own)], (kind, k, first)
    if regimes is None:
        # everyone retires at 65 (period 44)
        assert np.all(p.retire == 44)
        assert np.argmax(cohorts[("alive", 30)] > 0.0) + 30 == 44
    else:
        # households aged 55 and 60 in 2030 (ages 30 and 35 model
        # periods in at t = 0) keep 65; aged 50 in 2030 and all later
        # cohorts move to 67
        assert np.argmax(cohorts[("alive", 35)] > 0.0) + 35 == 44
        assert np.argmax(cohorts[("alive", 30)] > 0.0) + 30 == 44
        assert np.argmax(cohorts[("alive", 25)] > 0.0) + 25 == 46
        assert np.argmax(cohorts[("born", 20)] > 0.0) == 46
        # the reform's parameters are in force for the new cohorts
        t = 2030 - p.start_year
        row = full[t + 30, :, j]
        assert row[46] > 0.0 and row[45] == 0.0


def test_db_regime_changes_benefit_by_cohort():
    """
    With a constant history, a regime that only changes the DB formula
    for cohorts at or below the cutoff age scales their benefits and
    leaves older cohorts' benefits unchanged.
    """
    base = Specifications()
    base.update_specifications(
        {
            "pension_system": "Defined Benefits",
            "alpha_db": [[0.02]],
            "yr_contrib": 40,
            "avg_earn_num_years": 40,
        }
    )
    reform = Specifications()
    reform.update_specifications(
        {
            "pension_system": "Defined Benefits",
            "alpha_db": [[0.02]],
            "yr_contrib": 40,
            "avg_earn_num_years": 40,
            "pension_regimes": [
                {
                    "year": 2030,
                    "max_age_at_start": 54,
                    "alpha_db": 0.01,
                    "yr_contrib": 30,
                }
            ],
        }
    )
    j, T_path = 0, 120
    full_base, _ = _full_path_and_cohort_pensions(base, j, T_path)
    full_reform, _ = _full_path_and_cohort_pensions(reform, j, T_path)
    t = 2030 - base.start_year
    E = base.starting_age
    # retirees aged 65 and over in 2030 were older than 54 and are paid
    # the base benefit in every later year, the covered cohorts get
    # 0.01 * 30 / (0.02 * 40) of it once they retire
    for tt in range(t, T_path):
        row_b, row_r = full_base[tt, :, j], full_reform[tt, :, j]
        cutoff_age = 54 - E + (tt - t)  # oldest covered age in period tt
        covered = np.arange(base.S) <= cutoff_age
        retired = row_b > 0.0
        assert np.allclose(
            row_r[retired & ~covered], row_b[retired & ~covered]
        )
        assert np.allclose(
            row_r[retired & covered], row_b[retired & covered] * 0.375
        )
    assert np.any(full_reform[-1, :, j] > 0.0)


def test_delta_ret_by_cohort():
    """
    delta_ret returns the steady-state coefficient by default and an
    array shaped like the retirement periods it is given, with the
    survivor and payment adjustments applied cell by cell.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_system": "Notional Defined Contribution",
            "tau_p": 0.1,
            "dir_growth_rate": "LR GDP",
        }
    )
    ss = pensions.delta_ret(0.05, 1.0, p)
    assert isinstance(ss, float) and ss > 0.0
    S_ret = np.array([[44, 46], [46, 44]])
    out = pensions.delta_ret(0.05, 1.0, p, S_ret, 0.0, 0.0)
    assert out.shape == (2, 2)
    assert out[0, 0] == out[1, 1] == ss
    assert out[0, 1] == out[1, 0] > ss  # fewer years of payment
    # the adjustments shift the denominator; a repeated call gives the
    # same values (the survival rates are not modified in place)
    adj = pensions.delta_ret(0.05, 1.0, p, S_ret, 0.1, 0.3)
    assert np.allclose(1.0 / adj - 1.0 / out, 0.1 - 0.3)
    assert np.allclose(pensions.delta_ret(0.05, 1.0, p, S_ret, 0.0, 0.0), out)


def test_delta_ret_loop_survival_timing():
    """
    The annuity factor counts the payment at retirement age R with
    certainty and the payment at age R + k with the probability of
    surviving ages R, ..., R + k - 1 (1 - rho[s] is the probability of
    surviving from age s to s + 1). With two payment periods, 20%
    mortality after the first, certain death after the second, and no
    discounting, the factor is 1 + 0.8 (Issue #1268).
    """
    surv_rates = 1.0 - np.array([0.0, 0.0, 0.2, 1.0])
    assert np.isclose(pensions.delta_ret_loop(4, 2, surv_rates, 0.0), 1.8)
    # general case against the closed form
    S, R, g = 10, 6, 0.03
    mort = np.linspace(0.05, 1.0, S)
    expected = sum(
        np.prod(1.0 - mort[R : R + k]) / (1.0 + g) ** k for k in range(S - R)
    )
    assert np.isclose(pensions.delta_ret_loop(S, R, 1.0 - mort, g), expected)


def _time_varying_mortality(p):
    """
    Mortality rates that are lower early in the transition and converge
    to the (unchanged) steady-state rates by period 60.
    """
    scale = np.ones(p.T + p.S)
    scale[:60] = np.linspace(0.5, 1.0, 60)
    rho = p.rho[-1][None, :, :] * scale[:, None, None]
    rho[:, -1, :] = 1.0
    return rho


@pytest.mark.parametrize("method", ["steady state", "period", "cohort"])
def test_delta_ret_ndc_mortality(method):
    """
    ndc_mortality chooses the mortality rates in the annuity factor:
    the steady-state rates, the rates of the period of retirement, or
    the rates the retiring cohort faces as it ages. All three agree in
    the steady state.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_system": "Notional Defined Contribution",
            "tau_p": 0.1,
            "dir_growth_rate": "LR GDP",
            "ndc_mortality": method,
        }
    )
    p.rho = _time_varying_mortality(p)
    lam = np.asarray(p.lambdas).ravel()
    mort = p.rho @ lam
    R, r, S = 44, 0.05, p.S
    g = pensions.g_dir(r, 1.0, p)
    cohort_k = float(pensions.cohort_array("k_ret", p)[-1, -1])
    k = cohort_k
    indR = float(pensions.cohort_array("indR", p)[-1, -1])

    def delta(surv):
        return 1.0 / (pensions.delta_ret_loop(S, R, surv, g) + indR - k)

    ss = delta(1.0 - mort[-1])
    # the steady state is the same under every option
    assert np.isclose(pensions.delta_ret(r, 1.0, p, R), ss)
    assert np.isclose(pensions.delta_ret(r, 1.0, p, R, t_ret=None), ss)
    t_ret = np.array([-50, -10, 0, 20, 45, 300, 500])
    out = pensions.delta_ret(
        r, 1.0, p, np.full(t_ret.shape, R), indR, cohort_k, t_ret
    )
    ages = np.arange(S)
    n_rows = p.T + p.S
    for tR, val in zip(t_ret, out):
        if method == "steady state":
            surv = 1.0 - mort[-1]
        elif method == "period":
            surv = 1.0 - mort[np.clip(tR, 0, n_rows - 1)]
        else:
            rows = np.clip(tR - R + ages, 0, n_rows - 1)
            surv = 1.0 - mort[rows, ages]
        assert np.isclose(val, delta(surv)), (method, tR)
    # cohorts retiring once mortality has converged get the
    # steady-state coefficient
    assert np.isclose(out[-1], ss)
    if method == "steady state":
        assert np.allclose(out, ss)
    else:
        # lower mortality early in the path means a longer expected
        # payout and a smaller coefficient
        assert out[2] < ss
    if method == "cohort":
        # a cohort retiring at period 20 lives through the converging
        # rates, so its survival is lower than the period-20 table
        p_period = Specifications()
        p_period.update_specifications({"ndc_mortality": "period"})
        p_period.rho = p.rho
        p_period.dir_growth_rate = p.dir_growth_rate
        assert out[3] > pensions.delta_ret(
            r, 1.0, p_period, R, indR, cohort_k, 20
        )


@pytest.mark.parametrize("method", ["period", "cohort"])
def test_ndc_household_path_matches_full_path_mortality(method):
    """
    With mortality that changes over the transition path, the NDC
    benefit computed on a household's own lifetime path must still
    equal the diagonal of the (T, S, J) array used for the aggregates,
    so that every branch of NDC_amount assigns the same retirement
    period to the household.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_system": "Notional Defined Contribution",
            "tau_p": 0.1,
            "ndc_growth_rate": "LR GDP",
            "dir_growth_rate": "r",
            "ndc_mortality": method,
            "pension_regimes": DB_NDC_REFORM,
        }
    )
    p.rho = _time_varying_mortality(p)
    j, T_path = 0, 120
    full, cohorts = _full_path_and_cohort_pensions(p, j, T_path)
    # the coefficient varies across cohorts retiring at the same age
    assert not np.isclose(full[0, 50, j], full[T_path - 1, 50, j])
    for (kind, k), cohort in cohorts.items():
        a, t0 = (k, 0) if kind == "alive" else (0, k)
        on_path = min(len(cohort), T_path - t0)
        expected = np.array(
            [full[t0 + tt, a + tt, j] for tt in range(on_path)]
        )
        assert np.allclose(cohort[:on_path], expected), (kind, k)


def _ndc_params(**updates):
    p = Specifications()
    p.update_specifications(
        dict(
            {
                "pension_system": "Notional Defined Contribution",
                "tau_p": 0.1,
            },
            **updates,
        )
    )
    return p


def test_growth_rate_path_units():
    """
    The NDC growth rates are real growth realized from t - 1 to t,
    recovered from stationarized aggregates with productivity growth
    exp(g_y) and population growth g_n[t - 1] (g_n_preTP into period
    0). In the steady state GDP and the wage bill grow at
    exp(g_y)(1 + g_n_ss) - 1 and the average wage at exp(g_y) - 1.
    """
    p = _ndc_params()
    n_per = p.T + p.S
    g_y, g_n_ss = p.g_y, p.g_n_ss
    lr = np.exp(g_y) * (1 + g_n_ss) - 1
    for choice, expected in [
        ("LR GDP", lr),
        ("Curr GDP", lr),
        ("wage bill", lr),
        ("avg wage", np.exp(g_y) - 1),
        ("r", 0.04),
    ]:
        ss = pensions.growth_rate_path(choice, 0.04, 1.0, 1.0, 1.0, p, "SS")
        assert ss.shape == (1,) and np.isclose(ss[0], expected), choice
    rng = np.random.default_rng(0)
    Y = 1 + 0.1 * rng.random(p.T)  # a path that stops at T
    w = 1 + 0.1 * rng.random(n_per)
    L = 1 + 0.1 * rng.random(n_per)
    r = 0.03 + 0.01 * rng.random(n_per)
    g_n_prev = np.append(p.g_n_preTP, p.g_n[: n_per - 1])
    Y_ext = np.append(Y, np.full(p.S, Y[-1]))
    Y_prev = np.append(Y_ext[0], Y_ext[:-1])
    wL = w * L
    wL_prev = np.append(wL[0], wL[:-1])
    expected = {
        "Curr GDP": Y_ext / Y_prev * np.exp(g_y) * (1 + g_n_prev) - 1,
        "wage bill": wL / wL_prev * np.exp(g_y) * (1 + g_n_prev) - 1,
        "avg wage": wL / wL_prev * np.exp(g_y) - 1,
        "r": r,
        "LR GDP": np.array([lr]),
    }
    for choice, exp_path in expected.items():
        path = pensions.growth_rate_path(choice, r, Y, w, L, p, "TPI")
        assert np.allclose(path, exp_path), choice
    # constant stationarized aggregates give the long-run rates
    ones = np.ones(n_per)
    path = pensions.growth_rate_path("Curr GDP", r, ones, w, L, p, "TPI")
    assert np.allclose(path, np.exp(g_y) * (1 + g_n_prev) - 1)


def test_ndc_rates_path_exogenous():
    """
    An 'exogenous' credited or discount rate is the user-specified
    annual path (ndc_growth_rate_exog_annual, dir_growth_rate_exog_annual)
    converted to model-period rates, with years after the last value
    entered keeping it; it does not depend on r, Y, w, or L, and its
    steady-state value is the last value of the path.
    """
    ndc_annual = [0.01, 0.02, 0.03]
    dir_annual = [0.04, 0.035]
    p = _ndc_params(
        ndc_growth_rate="exogenous",
        dir_growth_rate="exogenous",
        ndc_growth_rate_exog_annual=ndc_annual,
        dir_growth_rate_exog_annual=dir_annual,
    )
    n_per = p.T + p.S
    per_years = (p.ending_age - p.starting_age) / p.S

    def to_model(annual):
        annual = np.append(annual, np.full(n_per - len(annual), annual[-1]))
        return (1 + annual) ** per_years - 1

    assert np.allclose(p.ndc_growth_rate_exog, to_model(ndc_annual))
    assert np.allclose(p.dir_growth_rate_exog, to_model(dir_annual))
    rng = np.random.default_rng(1)
    r = 0.03 + 0.01 * rng.random(n_per)
    Y, w, L = (1 + 0.1 * rng.random(n_per) for _ in range(3))
    rates = pensions.ndc_rates_path(r, Y, w, L, p, "TPI")
    assert np.allclose(rates.credit, to_model(ndc_annual))
    assert np.allclose(rates.discount, to_model(dir_annual))
    ss = pensions.ndc_rates_path(0.05, 1.0, 1.0, 1.0, p, "SS")
    assert np.allclose(ss.credit, to_model(ndc_annual)[-1])
    assert np.allclose(ss.discount, to_model(dir_annual)[-1])
    assert np.isclose(pensions.g_ndc(0.05, None, p), ss.credit[0])
    assert np.isclose(pensions.g_dir(0.05, None, p), ss.discount[0])
    with pytest.raises(ValueError):
        pensions.growth_rate_path("exogenous", r, Y, w, L, p, "TPI")


def test_ndc_rates_path_averaging():
    """
    ndc_growth_avg_years averages the credited rate over that many
    years (model periods with S = 80) up to and including each period,
    padding the years before the path with the period-0 rate; the
    discount rate is not averaged.
    """
    p = _ndc_params(
        ndc_growth_rate="r", dir_growth_rate="r", ndc_growth_avg_years=5
    )
    n_per = p.T + p.S
    r = 0.03 + 0.02 * np.sin(np.arange(n_per) / 7.0)
    rates = pensions.ndc_rates_path(r, None, None, None, p, "TPI")
    assert isinstance(rates, pensions.NDCRates)
    assert np.allclose(rates.discount, r)
    padded = np.append(np.full(4, r[0]), r)
    expected = np.array([padded[t : t + 5].mean() for t in range(n_per)])
    assert np.allclose(rates.credit, expected)
    p.ndc_growth_avg_years = 1
    rates = pensions.ndc_rates_path(r, None, None, None, p, "TPI")
    assert np.allclose(rates.credit, r)


def test_NDC_1dim_loop_time_varying_credit():
    """
    A contribution made at age s compounds at the rates credited in
    periods t_birth + s + 1 through t_birth + R, the retirement period.
    """
    S, R, t_birth = 6, 4, 3
    w = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    e = np.array([1.0, 1.2, 1.1, 0.9, 0.8, 0.7])
    n = np.array([0.4, 0.5, 0.45, 0.4, 0.2, 0.1])
    tau_p = np.full(S, 0.2)
    g_y = np.array([0.02])
    credit = 0.01 * np.arange(1, 16)  # rate credited in period t
    delta = np.full(S, 0.3)
    out = pensions.NDC_1dim_loop(
        w,
        e,
        n,
        np.full(S, R),
        S,
        g_y,
        tau_p,
        credit,
        t_birth,
        delta,
        np.zeros(S),
    )
    for u in range(S):
        if u < R:
            assert out[u] == 0.0
            continue
        expected = 0.3 * sum(
            0.2
            * w[s]
            * np.exp(-0.02 * (u - s))
            * e[s]
            * n[s]
            * np.prod(1 + credit[t_birth + s + 1 : t_birth + R + 1])
            for s in range(R)
        )
        assert np.isclose(out[u], expected)


def test_NDC_fair_at_credited_rate():
    """
    With the conversion coefficient set to the inverse of the annuity
    factor at the credited rate g (k_ret = indR = 0, discount rate equal
    to the credited rate), the expected present value at the retirement
    period R of the benefits equals the contributions accumulated at g
    through R. A stock carried into a period earns that period's rate,
    as private savings do, so a contribution at age s is worth
    (1 + g)^(R - s) in period R, when the first benefit is paid.
    """
    S, R, t_birth = 7, 4, 0
    g = 0.03
    w = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
    e = np.array([1.0, 1.2, 1.1, 0.9, 0.8, 0.7, 0.6])
    n = np.array([0.4, 0.5, 0.45, 0.4, 0.2, 0.1, 0.1])
    tau_p = np.full(S, 0.2)
    rho = np.array([0.0, 0.0, 0.0, 0.1, 0.2, 0.4, 1.0])
    surv = np.concatenate(([1.0], np.cumprod(1 - rho[R:-1])))
    discount = (1 + g) ** -np.arange(S - R)
    annuity = np.sum(surv * discount)
    out = pensions.NDC_1dim_loop(
        w,
        e,
        n,
        np.full(S, R),
        S,
        np.array([0.0]),
        tau_p,
        np.full(S + 1, g),
        t_birth,
        np.full(S, 1.0 / annuity),
        np.zeros(S),
    )
    balance_R = np.sum(
        tau_p[:R] * w[:R] * e[:R] * n[:R] * (1 + g) ** (R - np.arange(R))
    )
    assert np.allclose(out[R:], out[R])
    assert np.isclose(np.sum(surv * discount * out[R:]), balance_R)


def test_delta_ret_discount_at_retirement():
    """
    Given a path of discount rates, each household's conversion
    coefficient discounts all payments at the rate of its retirement
    period (clipped to the path).
    """
    p = _ndc_params(dir_growth_rate="r", ndc_mortality="steady state")
    R = 44
    path = np.linspace(0.02, 0.06, 50)
    t_ret = np.array([-3, 0, 10, 49, 80])
    out = pensions.delta_ret(
        0.0, None, p, np.full(5, R), t_ret=t_ret, g_dir_path=path
    )
    for tR, val in zip(t_ret, out):
        g = path[np.clip(tR, 0, 49)]
        assert np.isclose(val, pensions.delta_ret(g, None, p, R)), tR
    # no path: the steady-state rate, here the last element of r
    assert np.isclose(
        pensions.delta_ret(np.array([0.1, 0.05]), None, p, R, t_ret=10),
        pensions.delta_ret(0.05, None, p, R),
    )


@pytest.mark.parametrize("choice", ["Curr GDP", "wage bill", "avg wage"])
def test_NDC_steady_state_growth_options(choice):
    """
    Every growth option works in the steady state (the 'Curr GDP'
    option used to return an array and fail), with or without the
    rates passed explicitly.
    """
    p = _ndc_params(ndc_growth_rate=choice, dir_growth_rate=choice)
    w = 1.2
    n = np.full((p.S, p.J), 0.4)
    e = p.e[-1]
    out = pensions.NDC_amount(w, e, n, 0.05, None, None, None, "SS", p)
    rates = pensions.ndc_rates_path(0.05, 1.0, w, 1.0, p, "SS")
    out2 = pensions.NDC_amount(w, e, n, 0.05, rates, None, None, "SS", p)
    assert np.allclose(out, out2)
    assert np.all(np.isfinite(out)) and np.all(out[-1] > 0)
    retired = np.argmax(out[:, 0] > 0)
    assert np.all(out[:retired] == 0)


@pytest.mark.parametrize(
    "credit_choice,dir_choice", [("Curr GDP", "r"), ("wage bill", "avg wage")]
)
def test_ndc_household_path_matches_full_path_rates(credit_choice, dir_choice):
    """
    With credited and discount rates that change over the transition
    path, the NDC benefit computed on a household's own lifetime path
    equals the diagonal of the (T, S, J) array used for the aggregates,
    and differs from the benefit under constant rates.
    """
    p = _ndc_params(
        ndc_growth_rate=credit_choice,
        dir_growth_rate=dir_choice,
        ndc_growth_avg_years=3,
        pension_regimes=DB_NDC_REFORM,
    )
    n_per = p.T + p.S
    t = np.arange(n_per)
    Y = 1 + 0.2 * np.exp(-t / 30.0) * np.sin(t / 5.0)
    w = 1 + 0.1 * np.cos(t / 9.0)
    L = 1 + 0.05 * np.sin(t / 4.0)
    r = 0.04 + 0.02 * np.exp(-t / 40.0)
    rates = pensions.ndc_rates_path(r, Y, w, L, p, "TPI")
    assert np.ptp(rates.credit) > 0 and np.ptp(rates.discount) > 0
    j, T_path = 0, 120
    full, cohorts = _full_path_and_cohort_pensions(p, j, T_path, rates)
    for (kind, k), cohort in cohorts.items():
        a, t0 = (k, 0) if kind == "alive" else (0, k)
        on_path = min(len(cohort), T_path - t0)
        expected = np.array(
            [full[t0 + tt, a + tt, j] for tt in range(on_path)]
        )
        assert np.allclose(cohort[:on_path], expected), (kind, k)
    const, _ = _full_path_and_cohort_pensions(p, j, T_path, None)
    assert not np.allclose(full[:60], const[:60])


def test_db_cohort_inputs_cache():
    """
    The Defined Benefits parameters along a household's lifetime are
    cached on the parameters object while the household problem solves.
    The cached values must equal the ones read directly, and replacing
    one of the arrays they come from must empty the cache.
    """
    p = Specifications()
    p.S = 7
    p.J = 2
    p.T = 12
    p.retire = 4
    p.avg_earn_num_years = 50
    p.yr_contrib = 55
    p.alpha_db = np.ones((p.T + p.S, p.J)) * 0.2
    p.e = np.tile(
        np.array([1.1, 1.11, 0.9, 0.87, 0.87, 0.7, 0.6]).reshape(1, 7, 1),
        (p.T, 1, 2),
    )
    ny, cy, S_ret = pensions.pension_periods(p)
    alpha_db = pensions.cohort_array("alpha_db", p, by_j=True)
    for t, per_rmn, j in [(0, 3, 1), (2, 7, 0), (5, 7, 1)]:
        cached = pensions._db_cohort_inputs(p, t, per_rmn, j)
        expected = (
            pensions.cohort_path(S_ret, t, per_rmn, p),
            pensions.cohort_path(ny, t, per_rmn, p),
            pensions.cohort_path(cy, t, per_rmn, p),
            pensions.cohort_path(alpha_db, t, per_rmn, p)[:, j],
            pensions.cohort_path(p.e, t, per_rmn, p)[:, j],
        )
        for c, e in zip(cached, expected):
            assert np.array_equal(c, e)
        # a second call returns the cached arrays
        again = pensions._db_cohort_inputs(p, t, per_rmn, j)
        assert all(a is b for a, b in zip(again, cached))
    p.alpha_db = np.ones((p.T + p.S, p.J)) * 0.3
    replaced = pensions._db_cohort_inputs(p, 0, 3, 1)
    assert np.allclose(replaced[3], 0.3)


# ---------------------------------------------------------------------
# Funded defined contribution (FDC) accounts
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def fdc_specs():
    p = Specifications()
    p.update_specifications({"fdc_tau": 0.05})
    return p


def _fdc_e(p):
    return p.e[-1] if np.ndim(p.e) == 3 else p.e


def test_fdc_annuity_factor_loop():
    rho = np.array([0.0, 0.1, 0.2, 1.0])
    r = np.array([0.0, 0.05, 0.05, 0.05])
    a2 = 1.0 + 0.8 / 1.05
    a1 = 1.0 + 0.9 * a2 / 1.05
    assert pensions.fdc_annuity_factor_loop(4, 3, rho, r) == 1.0
    assert np.isclose(pensions.fdc_annuity_factor_loop(4, 2, rho, r), a2)
    assert np.isclose(pensions.fdc_annuity_factor_loop(4, 1, rho, r), a1)


def test_fdc_lifetime_loop_by_hand():
    """
    Contributions earn the return through the retirement period itself,
    the benefit is an annuity-due on the balance at R, and the annuity
    pool is exhausted at the last age.
    """
    S, R, g = 4, 2, 0.02
    d = np.exp(-g)
    y = np.array([1.0, 2.0, 0.5, 0.5])
    tau = np.full(S, 0.1)
    lo, hi = np.zeros(S), np.full(S, np.inf)
    r = np.array([0.03, 0.04, 0.05, 0.06])
    rho = np.array([0.0, 0.0, 0.5, 1.0])
    C, A, P, H, dC, m = pensions.fdc_lifetime_loop(
        y, tau, lo, hi, r, rho, R, g, 0, 0.0, S
    )
    A1 = 1.04 * d * 0.1
    A2 = 1.05 * d * (A1 + 0.2)
    ann2 = 1.0 + 0.5 / 1.06
    P2 = A2 / ann2
    A3 = 1.06 * d * (A2 - P2) / 0.5
    assert np.allclose(C, [0.1, 0.2, 0.0, 0.0])
    assert np.allclose(A, [0.0, A1, A2, A3])
    assert np.allclose(P, [0.0, 0.0, P2, P2 * d])
    assert np.allclose(H, [0.1, A1 + 0.2, A2 - P2, 0.0])
    assert np.allclose(dC, [0.1, 0.1, 0.0, 0.0])
    m1 = 1.05 * d / ann2
    assert np.allclose(m, [m1 * 1.04 * d, m1, 0.0, 0.0])


def test_fdc_lifetime_loop_band():
    S, R = 4, 3
    y = np.array([0.5, 1.5, 3.0, 1.0])
    tau = np.full(S, 0.2)
    lo, hi = np.full(S, 1.0), np.full(S, 2.0)
    r, rho = np.zeros(S), np.array([0.0, 0.0, 0.0, 1.0])
    C, _, _, _, dC, _ = pensions.fdc_lifetime_loop(
        y, tau, lo, hi, r, rho, R, 0.0, 0, 0.0, S
    )
    # below the floor, inside the band, above the cap, retired
    assert np.allclose(C, [0.0, 0.2 * 0.5, 0.2 * 1.0, 0.0])
    assert np.allclose(dC, [0.0, 0.2, 0.0, 0.0])


def test_fdc_lifetime_loop_retired_at_start():
    """A household already retired re-annuitizes its remaining balance."""
    S, R = 4, 1
    rho = np.array([0.0, 0.2, 0.3, 1.0])
    r = np.full(S, 0.04)
    C, A, P, H, _, m = pensions.fdc_lifetime_loop(
        np.ones(S),
        np.full(S, 0.1),
        np.zeros(S),
        np.full(S, np.inf),
        r,
        rho,
        R,
        0.0,
        2,
        1.5,
        S,
    )
    ann2 = pensions.fdc_annuity_factor_loop(S, 2, rho, r)
    assert np.allclose(C, 0.0) and np.allclose(m, 0.0)
    assert np.allclose(A[:2], 0.0) and np.allclose(P[:2], 0.0)
    assert np.isclose(P[2], 1.5 / ann2)
    assert np.isclose(H[-1], 0.0)


def test_fdc_default_is_off():
    p = Specifications()
    assert np.all(p.fdc_tau == 0.0)
    out = pensions.fdc_ss(0.04, 1.0, _fdc_e(p), np.full((p.S, p.J), 0.4), p)
    for name in ("contrib", "balance", "benefit", "holdings", "dcontrib_dn"):
        assert np.all(getattr(out, name) == 0.0)


def test_fdc_ss_annuity_is_fair(fdc_specs):
    """
    The present value of the benefits, on the income group's mortality
    and the return, equals the balance at retirement, and the pool's
    holdings run out at the last age.
    """
    p = fdc_specs
    r = 0.04
    out = pensions.fdc_ss(r, 1.0, _fdc_e(p), np.full((p.S, p.J), 0.4), p)
    R = out.R
    assert R == p.retire[-1, 0]
    assert np.all(out.contrib[:R] > 0) and np.all(out.contrib[R:] == 0)
    assert np.all(out.benefit[:R] == 0) and np.all(out.benefit[R:] > 0)
    for j in range(p.J):
        rho = p.rho[-1, :, j]
        surv = np.concatenate(([1.0], np.cumprod(1 - rho[R:-1])))
        k = np.arange(p.S - R)
        pv = np.sum(
            out.benefit[R:, j] * np.exp(p.g_y * k) * surv / (1 + r) ** k
        )
        assert np.isclose(pv, out.balance[R, j])
    assert np.allclose(out.holdings[-1], 0.0, atol=1e-12)


def test_fdc_accrual_matches_finite_difference(fdc_specs):
    p = fdc_specs
    e = _fdc_e(p)[:, 1]
    n = np.full(p.S, 0.4)
    base = pensions.fdc_lifetime(1.0, e, n, 0.04, None, 1, p)
    s, h = 10, 1e-6
    n_up = n.copy()
    n_up[s] += h
    up = pensions.fdc_lifetime(1.0, e, n_up, 0.04, None, 1, p)
    R = base.R
    fd = (up.benefit[R:] - base.benefit[R:]) / h
    analytic = (
        base.dcontrib_dn[s]
        * base.benefit_per_contrib[s]
        * np.exp(-p.g_y * np.arange(p.S - R))
    )
    assert np.allclose(fd, analytic, rtol=1e-5)


def test_fdc_earn_cap(fdc_specs):
    """
    With pension_earn_cap, FDC contributions are paid on labor income
    between fdc_earn_floor_factor and the shared dc_earn_cap_factor
    (times avg_labor_inc_t1_model_units); a factor entered as a path
    is used as given.
    """
    p = copy.deepcopy(fdc_specs)
    p.update_specifications(
        {
            "pension_earn_cap": True,
            "dc_earn_cap_factor": [0.5, 0.5],
            "fdc_earn_floor_factor": [0.1, 0.1],
            "avg_labor_inc_t1_model_units": 1.0,
        }
    )
    lo, hi = pensions.fdc_earn_bands(p)
    assert lo.shape == hi.shape == (p.T + p.S, p.S)
    assert np.allclose(lo, 0.1) and np.allclose(hi, 0.5)
    e = np.ones(p.S)
    n = np.linspace(0.0, 1.0, p.S)
    out = pensions.fdc_lifetime(1.0, e, n, 0.04, None, 0, p)
    R = out.R
    expected = 0.05 * (np.clip(n[:R], 0.1, 0.5) - 0.1)
    assert np.allclose(out.contrib[:R], expected)
    inside = (n[:R] > 0.1) & (n[:R] < 0.5)
    assert np.allclose(out.dcontrib_dn[:R], np.where(inside, 0.05, 0.0))


def test_fdc_earn_cap_off(fdc_specs):
    """
    Without pension_earn_cap there is no upper cutoff, whatever
    dc_earn_cap_factor is.
    """
    p = copy.deepcopy(fdc_specs)
    p.update_specifications({"dc_earn_cap_factor": [0.5, 0.5]})
    assert not p.pension_earn_cap
    _, hi = pensions.fdc_earn_bands(p)
    assert np.all(np.isinf(hi))
    e = np.ones(p.S)
    n = np.linspace(0.0, 1.0, p.S)
    out = pensions.fdc_lifetime(1.0, e, n, 0.04, None, 0, p)
    assert np.allclose(out.contrib[: out.R], 0.05 * n[: out.R])


def test_fdc_earn_band_indexing_and_cohorts(fdc_specs):
    """
    A single value of either cutoff factor is indexed to remove trend
    growth, like the hybrid cutoffs, and a regime may change the floor
    for younger cohorts only; each household reads its cohort's
    cutoffs in the period it earns the income.
    """
    p = copy.deepcopy(fdc_specs)
    p.update_specifications(
        {
            "pension_earn_cap": True,
            "dc_earn_cap_factor": [1.5],
            "fdc_earn_floor_factor": [0.2],
            "pension_regimes": [
                {
                    "year": p.start_year + 4,
                    "max_age_at_start": 30,
                    "fdc_earn_floor_factor": 0.4,
                }
            ],
        }
    )
    index = np.exp(-p.g_y * np.arange(p.T + p.S))[:, np.newaxis]
    avg = p.avg_labor_inc_t1_model_units
    lo, hi = pensions.fdc_earn_bands(p)
    assert np.allclose(hi, 1.5 * avg * index)
    covered = np.isclose(p.fdc_earn_floor_factor, 0.4 * index)
    assert covered.any() and (~covered).any()
    assert np.allclose(
        lo[~covered], 0.2 * avg * np.broadcast_to(index, lo.shape)[~covered]
    )
    # a cohort born on the path reads its own diagonal
    t_birth = 10
    ages = np.arange(p.S)
    rows = np.clip(t_birth + ages, 0, p.T + p.S - 1)
    e = np.ones(p.S)
    n = np.full(p.S, 0.5)
    out = pensions.fdc_lifetime(1.0, e, n, 0.04, t_birth, 0, p)
    R = out.R
    y = n[:R]
    expected = 0.05 * (
        np.clip(y, lo[rows, ages][:R], hi[rows, ages][:R]) - lo[rows, ages][:R]
    )
    assert np.allclose(out.contrib[:R], expected)


def test_fdc_earn_cap_below_floor_raises():
    with pytest.raises(ValueError, match="fdc_earn_floor_factor"):
        Specifications().update_specifications(
            {
                "fdc_tau": 0.05,
                "pension_earn_cap": True,
                "dc_earn_cap_factor": [0.5],
                "fdc_earn_floor_factor": [1.0],
            }
        )
    # no error without the FDC pillar or without the cap
    for updates in ({"pension_earn_cap": True}, {"fdc_tau": 0.05}):
        Specifications().update_specifications(
            dict(
                updates,
                dc_earn_cap_factor=[0.5],
                fdc_earn_floor_factor=[1.0],
            )
        )


def _db_fdc_params(factor1=0.5, factor2=1.5, **updates):
    """
    Specifications for the hybrid DB-FDC system with constant cutoff
    factors (entered twice so they are not indexed) and the defined
    benefit parameters of the hybrid DB-NDC tests.
    """
    p = Specifications()
    p.update_specifications(
        dict(
            {
                "alpha_db": [[0.02]],
                "yr_contrib": 35,
                "avg_earn_num_years": 40,
                "fdc_tau": 0.05,
                "pension_system": "Hybrid DB-FDC",
                "db_earn_cap_factor": [factor1, factor1],
                "dc_earn_cap_factor": [factor2, factor2],
                "avg_labor_inc_t1_model_units": 0.8,
            },
            **updates,
        )
    )
    p.n_preTP = 0.4 * np.ones((p.S, p.J))
    return p


@pytest.mark.parametrize("ndim", [1, 2], ids=["S", "SxJ"])
def test_DB_FDC_hybrid_amount_SS(ndim):
    """
    The public pension of the hybrid DB-FDC system is the defined
    benefit on labor income capped at the first cutoff: the same as the
    Defined Benefits system with pension_earn_cap and the same cap. The
    funded band pays no public pension.
    """
    p = _db_fdc_params()
    p_db = copy.deepcopy(p)
    p_db.pension_system = "Defined Benefits"
    p_db.pension_earn_cap = True
    w = 1.2
    if ndim == 1:
        j = p.J - 1
        e = p.e[-1, :, j]
        n = 0.4 * np.ones(p.S)
    else:
        j = None
        e = p.e[-1, :, :]
        n = 0.4 * np.ones((p.S, p.J))
    hybrid = pensions.DB_FDC_hybrid_amount(w, e, n, None, j, "SS", p)
    capped = pensions.DB_amount(
        w, e, n, None, j, "SS", p_db, earn_hi=pensions.pension_earn_caps(p)[0]
    )
    uncapped = pensions.DB_amount(w, e, n, None, j, "SS", p_db)
    assert np.any(hybrid > 0.0)
    assert np.allclose(hybrid, capped)
    # the cap binds for the top earners, so the cap matters
    assert np.any(hybrid < uncapped)
    theta = np.zeros(p.J)
    args = (0.05, w, n, 1.0, theta, None, j, False, "SS", e, 1e5)
    assert np.allclose(
        pensions.pension_amount(*args, p),
        pensions.pension_amount(*args, p_db),
    )


def test_fdc_earn_bands_hybrid_db_fdc():
    """
    Under the hybrid DB-FDC system, FDC contributions are paid on labor
    income between the two hybrid cutoffs, whatever
    fdc_earn_floor_factor and pension_earn_cap, as the notional account
    of the hybrid DB-NDC system is credited.
    """
    p = _db_fdc_params(fdc_earn_floor_factor=[0.1, 0.1])
    assert not p.pension_earn_cap
    lo, hi = pensions.fdc_earn_bands(p)
    cut1, cut2 = pensions.pension_earn_caps(p)
    assert np.allclose(lo, cut1) and np.allclose(hi, cut2)
    assert np.allclose(lo, 0.5 * 0.8) and np.allclose(hi, 1.5 * 0.8)
    e = np.ones(p.S)
    n = np.linspace(0.0, 1.5, p.S)
    out = pensions.fdc_lifetime(1.0, e, n, 0.04, None, 0, p)
    R = out.R
    expected = 0.05 * (np.clip(n[:R], 0.4, 1.2) - 0.4)
    assert np.allclose(out.contrib[:R], expected)
    inside = (n[:R] > 0.4) & (n[:R] < 1.2)
    assert np.allclose(out.dcontrib_dn[:R], np.where(inside, 0.05, 0.0))
    # the same accounts as the FDC pillar alongside a capped DB system
    # with its floor at the DB cap
    p_db = _db_fdc_params(
        pension_system="Defined Benefits",
        pension_earn_cap=True,
        fdc_earn_floor_factor=[0.5, 0.5],
    )
    out_db = pensions.fdc_lifetime(1.0, e, n, 0.04, None, 0, p_db)
    assert np.allclose(out.contrib, out_db.contrib)
    assert np.allclose(out.benefit, out_db.benefit)


def test_hybrid_db_fdc_cutoff_checks():
    """
    Under the hybrid DB-FDC system the DB cap may not exceed the DC cap
    for any cohort; fdc_earn_floor_factor is not checked against the DC
    cap, since the system does not use it; and a zero fdc_tau warns.
    """
    with pytest.raises(ValueError, match="at every age"):
        Specifications().update_specifications(
            {
                "pension_system": "Hybrid DB-FDC",
                "fdc_tau": 0.05,
                "pension_regimes": [
                    {
                        "year": 2030,
                        "max_age_at_start": 54,
                        "db_earn_cap_factor": 3.0,
                    }
                ],
            }
        )
    Specifications().update_specifications(
        {
            "pension_system": "Hybrid DB-FDC",
            "fdc_tau": 0.05,
            "pension_earn_cap": True,
            "dc_earn_cap_factor": [1.5],
            "fdc_earn_floor_factor": [2.0],
        }
    )
    with pytest.warns(UserWarning, match="fdc_tau is zero"):
        Specifications().update_specifications(
            {"pension_system": "Hybrid DB-FDC"}
        )


def test_fdc_tau_by_cohort():
    """
    A regime introducing FDC for younger cohorts: older cohorts never
    contribute, younger cohorts contribute from the year it starts.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_regimes": [
                {
                    "year": p.start_year + 4,
                    "max_age_at_start": 40,
                    "fdc_tau": 0.1,
                }
            ]
        }
    )
    ypp = 80 / p.S
    e, n = np.ones(p.S), np.full(p.S, 0.5)
    t_start = int(round(4 / ypp))
    # aged 60 at the start year: never covered
    old = pensions.fdc_lifetime(
        1.0, e, n, 0.04, t_start - int((60 - p.starting_age) / ypp), 0, p
    )
    assert np.all(old.contrib == 0)
    # aged 30 at the start year: covered from then on
    age0 = int((30 - p.starting_age) / ypp)
    young = pensions.fdc_lifetime(1.0, e, n, 0.04, t_start - age0, 0, p)
    assert np.all(young.contrib[:age0] == 0)
    assert np.all(young.contrib[age0 : young.R] > 0)


def test_fdc_lifetime_reads_calendar_return():
    """The return credited at age s is the one in period t_birth + s."""
    p = Specifications()
    p.update_specifications({"fdc_tau": 0.1})
    e, n = np.ones(p.S), np.full(p.S, 0.5)
    r_path = np.linspace(0.02, 0.06, p.T + p.S)
    t_birth = 7
    out = pensions.fdc_lifetime(1.0, e, n, r_path, t_birth, 0, p)
    s = 5
    assert np.isclose(
        out.balance[s + 1],
        (1 + r_path[t_birth + s + 1]) * np.exp(-p.g_y) * out.holdings[s],
    )


def test_fdc_initial_holdings():
    p = Specifications()
    zeros = np.zeros((p.S, p.J))
    for ss in ({}, {"fdc_holdings": zeros, "fdc_R": 40}):
        H, claims, bq = pensions.fdc_initial_holdings(ss, p)
        assert not np.any(H) and not np.any(claims) and not np.any(bq)
    R = 40
    H = np.linspace(0.1, 1.0, p.S)[:, None] * np.ones((1, p.J))
    H0, claims, bq = pensions.fdc_initial_holdings(
        {"fdc_holdings": H, "fdc_R": R}, p
    )
    carried = H * np.exp(-p.g_y)
    assert np.allclose(H0, H)
    assert np.allclose(claims[:R], carried[:R])
    assert np.allclose(bq[:R], carried[:R]) and np.all(bq[R:] == 0)
    surv = 1 - p.rho_preTP
    ok = surv[R:] > 0
    assert np.allclose(claims[R:][ok], (carried[R:] / surv[R:])[ok])


@pytest.mark.parametrize("wedge", [0.0, 0.01], ids=["no wedge", "wedge"])
def test_fdc_tpi_matches_cohort_lifetimes(wedge):
    """
    The time-path accounts are each cohort's own lifetime accounts
    read down its diagonal, for a cohort born on the path and for one
    alive when it begins (whose balance carried into period 0 earns
    the period-0 FDC return).
    """
    p = Specifications()
    p.update_specifications({"fdc_tau": 0.06, "r_fdc_wedge": [wedge]})
    T, S, J = p.T, p.S, p.J
    r_path = np.linspace(0.03, 0.06, T + S)
    w_path = np.linspace(1.0, 1.2, T + S)
    n_mat = np.broadcast_to(
        np.linspace(0.3, 0.5, S)[None, :, None], (T + S, S, J)
    ).copy()
    claims = np.zeros((S, J))
    claims[:, :] = np.linspace(0.0, 0.8, S)[:, None]
    p.fdc_claims_preTP = claims
    path = pensions.fdc_tpi(r_path, w_path, n_mat, p)
    e_long = np.concatenate(
        (p.e, np.broadcast_to(p.e[-1:], (S, S, J))), axis=0
    )
    j = 3
    s = np.arange(S)
    # born in period 4
    tb = 4
    life = pensions.fdc_lifetime(
        w_path, e_long[tb + s, s, j], n_mat[tb + s, s, j], r_path, tb, j, p
    )
    on = tb + s < T
    assert np.allclose(path.contrib[(tb + s)[on], s[on], j], life.contrib[on])
    assert np.allclose(path.benefit[(tb + s)[on], s[on], j], life.benefit[on])
    # aged 50 in period 0 (retired), and aged 10 (working)
    for a0 in (50, 10):
        n_full = n_mat[0, :, j].copy()
        n_full[:a0] = 0.0
        e_full = np.zeros(S)
        e_full[a0:] = e_long[s[a0:] - a0, s[a0:], j]
        n_full[a0:] = n_mat[s[a0:] - a0, s[a0:], j]
        life = pensions.fdc_lifetime(
            w_path,
            e_full,
            n_full,
            r_path,
            -a0,
            j,
            p,
            a0=a0,
            A0=(1 + r_path[0] - wedge) * claims[a0 - 1, j],
        )
        rows = s[a0:] - a0
        assert np.allclose(path.holdings[rows, s[a0:], j], life.holdings[a0:])
        assert np.allclose(path.benefit[rows, s[a0:], j], life.benefit[a0:])


def test_fdc_return_wedge():
    """
    Accounts earn r_fdc = r_p - r_fdc_wedge, and a single value of the
    wedge is held constant (not indexed to remove trend growth).
    """
    p = Specifications()
    p.update_specifications({"fdc_tau": 0.1, "r_fdc_wedge": [0.01]})
    assert np.allclose(p.r_fdc_wedge, 0.01)
    e, n = np.ones(p.S), np.full(p.S, 0.5)
    r_p = 0.04
    out = pensions.fdc_lifetime(1.0, e, n, r_p, None, 0, p)
    s = 5
    assert np.isclose(
        out.balance[s + 1],
        (1 + r_p - 0.01) * np.exp(-p.g_y) * out.holdings[s],
    )
    # the same account as one with no wedge and a return of r_p - wedge
    p0 = Specifications()
    p0.update_specifications({"fdc_tau": 0.1})
    out0 = pensions.fdc_lifetime(1.0, e, n, r_p - 0.01, None, 0, p0)
    for name in ("contrib", "balance", "benefit", "holdings"):
        assert np.allclose(getattr(out, name), getattr(out0, name))


def test_fdc_return_wedge_by_cohort():
    """
    A wedge set through pension_regimes applies only to the cohorts
    the regime covers, in the periods the regime is in effect.
    """
    p = Specifications()
    year = p.start_year + 10
    p.update_specifications(
        {
            "fdc_tau": 0.1,
            "pension_regimes": [
                {"year": year, "max_age_at_start": 30, "r_fdc_wedge": 0.02}
            ],
        }
    )
    ypp = 80 / p.S
    t_start = int(round(10 / ypp))
    e, n = np.ones(p.S), np.full(p.S, 0.5)
    r_path = np.full(p.T + p.S, 0.04)
    # born after the regime year: wedge 0.02 at every age
    young = pensions.fdc_lifetime(1.0, e, n, r_path, t_start + 1, 0, p)
    s = 5
    assert np.isclose(
        young.balance[s + 1],
        (1 + 0.04 - 0.02) * np.exp(-p.g_y) * young.holdings[s],
    )
    # too old for the regime: no wedge
    age0 = int(round((60 - p.starting_age) / ypp))
    old = pensions.fdc_lifetime(
        1.0, e, n, r_path, t_start - age0, 0, p, a0=age0, A0=1.0
    )
    s = age0 + 1
    assert np.isclose(
        old.balance[s + 1],
        (1 + 0.04)
        * np.exp(-p.g_y)
        * old.holdings[s]
        / (
            (1 - pensions.fdc_mort_rates(p, 0)[t_start - age0 + s, s])
            if s >= old.R
            else 1.0
        ),
    )


def test_fdc_bequeathable_tpi():
    """
    On the time path, holdings bequeathed in period t are scaled by
    (1 + r_fdc) / (1 + r_p), with the wedge on the return of the next
    age in period t, so that with get_BQ's (1 + r_p) they earn r_fdc;
    with no wedge they are unchanged.
    """
    p = Specifications()
    year = p.start_year + 10
    p.update_specifications(
        {
            "fdc_tau": 0.1,
            "r_fdc_wedge": [0.01],
            "pension_regimes": [{"year": year, "r_fdc_wedge": 0.02}],
        }
    )
    T, S, J = p.T, p.S, p.J
    bq = np.ones((T, S, J))
    r_p = np.linspace(0.03, 0.05, T)
    out = pensions.fdc_bequeathable_tpi(bq, r_p, p)
    wedge = pensions.fdc_wedge_path(p)
    t, s = 3, 7
    assert np.allclose(
        out[t, s], (1 + r_p[t] - wedge[t, s + 1]) / (1 + r_p[t])
    )
    assert np.allclose(out[:, -1, :], 1.0)
    p0 = Specifications()
    assert np.allclose(pensions.fdc_bequeathable_tpi(bq, r_p, p0), bq)


def test_fdc_tau_by_income_group():
    """
    A regime may give fdc_tau as a list with one rate per lifetime
    income group: fdc_tau is then by period, age, and group, a group
    with a rate of zero pays no contributions and holds no account, and
    the other groups contribute at their own rates.
    """
    p = Specifications()
    rates = [0.1] * (p.J - 1) + [0.0]
    rates[0] = 0.05
    p.update_specifications(
        {"pension_regimes": [{"year": p.start_year, "fdc_tau": rates}]}
    )
    assert p.fdc_tau.shape == (p.T + p.S, p.S, p.J)
    assert np.allclose(p.fdc_tau, np.array(rates))
    e, n = np.ones((p.S, p.J)), np.full((p.S, p.J), 0.5)
    fdc = pensions.fdc_ss(0.04, 1.0, e, n, p)
    assert np.all(fdc.contrib[:, -1] == 0)
    assert np.all(fdc.holdings[:, -1] == 0)
    assert np.all(fdc.benefit[:, -1] == 0)
    assert np.all(fdc.contrib[: fdc.R, 0] > 0)
    # same labor income, so contributions are in proportion to the rates
    assert np.allclose(fdc.contrib[:, 1], 2 * fdc.contrib[:, 0])
    # on the time path, each group's cohorts read their own rate
    acct = pensions.fdc_lifetime(1.0, e[:, 0], n[:, 0], 0.04, 3, 1, p)
    assert np.allclose(acct.contrib, fdc.contrib[:, 1])
    # with no group given, the rate is the lambda-weighted average
    avg = pensions.fdc_lifetime(1.0, e[:, 0], n[:, 0], 0.04, None, None, p)
    rate = np.dot(rates, p.lambdas.ravel())
    assert np.allclose(avg.contrib[: avg.R], rate * 0.5)


def test_fdc_tau_single_value_applies_to_every_group():
    """
    A single fdc_tau (the base value, or a single number in a regime)
    applies to every lifetime income group.
    """
    p = Specifications()
    p.update_specifications({"fdc_tau": 0.08})
    assert p.fdc_tau.shape == (p.T + p.S, p.S, p.J)
    assert np.all(p.fdc_tau == 0.08)
    p.update_specifications(
        {"pension_regimes": [{"year": p.start_year, "fdc_tau": 0.1}]}
    )
    assert np.all(p.fdc_tau == 0.1)


def test_fdc_tau_by_income_group_wrong_length_raises():
    p = Specifications()
    with pytest.raises(ValueError, match="a single number or a list of J"):
        p.update_specifications(
            {
                "pension_regimes": [
                    {"year": p.start_year, "fdc_tau": [0.1, 0.0]}
                ]
            }
        )


def test_fdc_tau_array_forms():
    """
    fdc_tau_array accepts a single number, an array by period and age
    (as in objects saved before the rate varied by income group), and
    an array by period and group.
    """
    p = Specifications()
    shape = (p.T + p.S, p.S, p.J)
    p.fdc_tau = 0.1
    assert pensions.fdc_tau_array(p).shape == shape
    by_age = np.tile(np.linspace(0.0, 0.1, p.S), (p.T + p.S, 1))
    p.fdc_tau = by_age
    out = pensions.fdc_tau_array(p)
    assert out.shape == shape
    assert np.all(out == by_age[:, :, np.newaxis])
    by_group = np.tile(np.linspace(0.0, 0.1, p.J), (p.T + p.S, 1))
    p.fdc_tau = by_group
    out = pensions.fdc_tau_array(p)
    assert out.shape == shape
    assert np.all(out == by_group[:, np.newaxis, :])


def test_tau_p_by_income_group():
    """
    A regime may give tau_p as a list with one rate per lifetime income
    group: tau_p is then by period, age, and group, and each group's
    NDC benefit is built from contributions credited at its own rate,
    in the steady state, for a cohort on the time path, and over the
    full time path.
    """
    p = Specifications()
    rates = np.linspace(0.1, 0.2, p.J)
    rates[-1] = 0.0
    p.update_specifications(
        {
            "pension_system": "Notional Defined Contribution",
            "pension_regimes": [{"year": p.start_year, "tau_p": list(rates)}],
        }
    )
    assert p.tau_p.shape == (p.T + p.S, p.S, p.J)
    assert np.allclose(p.tau_p, rates)
    # the same rate for every group, for comparison
    p1 = Specifications()
    p1.update_specifications(
        {"pension_system": "Notional Defined Contribution", "tau_p": 0.1}
    )
    assert p1.tau_p.shape == (p.T + p.S, p.S, p.J)
    assert np.all(p1.tau_p == 0.1)
    for q in (p, p1):
        q.e = np.ones((q.S, q.J))
        q.n_preTP = np.full((q.S, q.J), 0.5)
    e, n = np.ones((p.S, p.J)), np.full((p.S, p.J), 0.5)
    w, r = np.ones(p.S), 0.04
    # every group has the same labor income, so benefits are in
    # proportion to the contribution rates
    scale = rates / 0.1
    ss = pensions.NDC_amount(w, e, n, r, None, None, None, "SS", p)
    ss1 = pensions.NDC_amount(w, e, n, r, None, None, None, "SS", p1)
    R = p.retire[-1, -1]
    assert np.all(ss1[R:] > 0)
    assert np.allclose(ss, ss1 * scale)
    assert np.all(ss[:, -1] == 0)
    for j in range(p.J):
        # one household in the steady state
        one = pensions.NDC_amount(
            w, e[:, j], n[:, j], r, None, None, j, "SS", p
        )
        assert np.allclose(one, ss[:, j])
        # a cohort born on the time path and one alive when it begins
        for n_j in (n[:, j], n[-10:, j]):
            w_j = np.ones(n_j.size)
            out = pensions.NDC_amount(
                w_j, e[:, j], n_j, r, None, 3, j, "TPI", p
            )
            out1 = pensions.NDC_amount(
                w_j, e[:, j], n_j, r, None, 3, j, "TPI", p1
            )
            assert np.allclose(out, out1 * scale[j])
    # the full time path
    n_path = np.full((p.T, p.S, p.J), 0.5)
    w_path = np.ones(p.T)
    tp = pensions.NDC_amount(w_path, e, n_path, r, None, 0, None, "TPI", p)
    tp1 = pensions.NDC_amount(w_path, e, n_path, r, None, 0, None, "TPI", p1)
    assert np.any(tp1 > 0)
    assert np.allclose(tp, tp1 * scale)
    # the marginal benefit of labor uses the group's rate, or the
    # lambda-weighted average with no group given
    d1 = pensions.deriv_NDC(r, w, e[:, 0], None, p.S, p1)
    for j in range(p.J):
        d = pensions.deriv_NDC(r, w, e[:, j], None, p.S, p, j)
        assert np.allclose(d, d1 * scale[j])
    d_avg = pensions.deriv_NDC(r, w, e[:, 0], None, p.S, p)
    assert np.allclose(d_avg, d1 * np.dot(scale, p.lambdas.ravel()))


def test_tau_p_by_income_group_wrong_length_raises():
    p = Specifications()
    with pytest.raises(ValueError, match="a single number or a list of J"):
        p.update_specifications(
            {"pension_regimes": [{"year": p.start_year, "tau_p": [0.1, 0.0]}]}
        )


def test_tau_p_array_forms():
    """
    tau_p_array accepts a single number, an array by period and age (as
    in objects saved before the rate varied by income group), and an
    array by period and group.
    """
    p = Specifications()
    shape = (p.T + p.S, p.S, p.J)
    p.tau_p = 0.1
    assert pensions.tau_p_array(p).shape == shape
    by_age = np.tile(np.linspace(0.0, 0.1, p.S), (p.T + p.S, 1))
    p.tau_p = by_age
    out = pensions.tau_p_array(p)
    assert out.shape == shape
    assert np.all(out == by_age[:, :, np.newaxis])
    by_group = np.tile(np.linspace(0.0, 0.1, p.J), (p.T + p.S, 1))
    p.tau_p = by_group
    out = pensions.tau_p_array(p)
    assert out.shape == shape
    assert np.all(out == by_group[:, np.newaxis, :])
