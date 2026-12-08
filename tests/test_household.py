import pytest
import numpy as np
import copy
import os
from ogcore import household, utils
from ogcore.parameters import Specifications

CUR_PATH = os.path.abspath(os.path.dirname(__file__))

test_data = [
    (0.1, 1, 10),
    (0.2, 2.5, 55.90169944),
    (
        np.array([0.5, 6.2, 1.5]),
        3.2,
        np.array([9.18958684, 0.002913041, 0.273217159]),
    ),
]


@pytest.mark.parametrize(
    "c,sigma,expected", test_data, ids=["Scalar 0", "Scalar 1", "Vector"]
)
def test_marg_ut_cons(c, sigma, expected):
    # Test marginal utility of consumption calculation
    test_value = household.marg_ut_cons(c, sigma)

    assert np.allclose(test_value, expected)


# Tuples in order: n, p, expected result
p1 = Specifications()
p1.b_ellipse = 0.527
p1.upsilon = 1.497
p1.ltilde = 1.0
p1.chi_n = 3.3

p2 = Specifications()
p2.b_ellipse = 0.527
p2.upsilon = 0.9
p2.ltilde = 1.0
p2.chi_n = 3.3

p3 = Specifications()
p3.b_ellipse = 0.527
p3.upsilon = 0.9
p3.ltilde = 2.3
p3.chi_n = 3.3

p4 = Specifications()
p4.b_ellipse = 2.6
p4.upsilon = 1.497
p4.ltilde = 1.0
p4.chi_n = 3.3

test_data = [
    (0.87, p1, 2.825570309),
    (0.0, p1, 0.0009117852028298067),
    (0.99999, p1, 69.52423604),
    (0.00001, p1, 0.005692782),
    (0.8, p2, 1.471592068),
    (0.8, p3, 0.795937549),
    (0.8, p4, 11.66354267),
    (
        np.array([[0.8, 0.9, 0.3], [0.5, 0.2, 0.99]]),
        p1,
        np.array(
            [
                [2.364110379, 3.126796062, 1.014935377],
                [1.4248841, 0.806333875, 6.987729463],
            ]
        ),
    ),
]


@pytest.mark.parametrize(
    "n,params,expected",
    test_data,
    ids=["1", "2", "3", "4", "5", "6", "7", "8"],
)
def test_marg_ut_labor(n, params, expected):
    # Test marginal utility of labor calculation
    test_value = household.marg_ut_labor(n, params.chi_n, params)

    assert np.allclose(test_value, expected)


p1 = Specifications()
p1.zeta = np.array([[0.1, 0.3], [0.15, 0.4], [0.05, 0.0]])
p1.S = 3
p1.J = 2
p1.T = 3
p1.lambdas = np.array([0.6, 0.4])
p1.omega_SS = np.array([0.25, 0.25, 0.5]).reshape(
    (p1.S, 1)
) * p1.lambdas.reshape((1, p1.J))
p1.omega = np.tile(p1.omega_SS.reshape((1, p1.S, p1.J)), (p1.T, 1, 1))
BQ1 = 2.5
p1.use_zeta = True
expected1 = np.array([[1.66666667, 7.5], [2.5, 10.0], [0.416666667, 0.0]])
p2 = Specifications()
p2.zeta = np.array([[0.1, 0.3], [0.15, 0.4], [0.05, 0.0]])
p2.S = 3
p2.rho = np.array([[0.0, 0.0, 1.0]])
p2.J = 2
p2.T = 3
p2.lambdas = np.array([0.6, 0.4])
p2.omega_SS = np.array([0.25, 0.25, 0.5]).reshape(
    (p2.S, 1)
) * p2.lambdas.reshape((1, p2.J))
p2.omega = np.tile(p2.omega_SS.reshape((1, p2.S, p2.J)), (p2.T, 1, 1))
p2.use_zeta = True
BQ2 = np.array([2.5, 0.8, 3.6])
expected2 = np.array([7.5, 10.0, 0.0])
expected3 = np.array(
    [
        [[1.666666667, 7.5], [2.5, 10.0], [0.416666667, 0.0]],
        [[0.533333333, 2.4], [0.8, 3.2], [0.133333333, 0.0]],
        [[2.4, 10.8], [3.6, 14.4], [0.6, 0.0]],
    ]
)
expected4 = np.array([[7.5, 10.0, 0.0], [2.4, 3.2, 0.0], [10.8, 14.4, 0.0]])
p3 = Specifications()
p3.S = 3
p3.rho = np.array([[0.0, 0.0, 1.0]])
p3.J = 2
p3.T = 3
p3.lambdas = np.array([0.6, 0.4])
p3.omega_SS = np.array([0.25, 0.25, 0.5]).reshape(
    (p3.S, 1)
) * p3.lambdas.reshape((1, p3.J))
p3.omega = np.tile(p3.omega_SS.reshape((1, p3.S, p3.J)), (p3.T, 1, 1))
p3.use_zeta = False
BQ3 = np.array([1.1, 0.8])
BQ4 = np.array([[1.1, 0.8], [3.2, 4.6], [2.5, 0.1]])
expected5 = np.array(
    [[1.833333333, 2.0], [1.833333333, 2.0], [1.833333333, 2.0]]
)
expected6 = np.array([2.0, 2.0, 2.0])
expected7 = np.array(
    [
        [[1.833333333, 2.0], [1.833333333, 2.0], [1.833333333, 2.0]],
        [[5.333333333, 11.5], [5.333333333, 11.5], [5.333333333, 11.5]],
        [[4.166666667, 0.25], [4.166666667, 0.25], [4.166666667, 0.25]],
    ]
)
expected8 = np.array([[2.0, 2.0, 2.0], [11.5, 11.5, 11.5], [0.25, 0.25, 0.25]])
test_data = [
    (BQ1, None, p1, "SS", expected1),
    (BQ1, 1, p1, "SS", expected2),
    (BQ2, None, p2, "TPI", expected3),
    (BQ2, 1, p2, "TPI", expected4),
    (BQ3, None, p3, "SS", expected5),
    (BQ3, 1, p3, "SS", expected6),
    (BQ4, None, p3, "TPI", expected7),
    (BQ4, 1, p3, "TPI", expected8),
]


@pytest.mark.parametrize(
    "BQ,j,p,method,expected",
    test_data,
    ids=[
        "SS, use zeta, all j",
        "SS, use zeta, one j",
        "TPI, use zeta, all j",
        "TPI, use zeta, one j",
        "SS, not use zeta, all j",
        "SS, not use zeta, one j",
        "TPI, not use zeta, all j",
        "TPI, not use zeta, one j",
    ],
)
def test_get_bq(BQ, j, p, method, expected):
    # Test the get_bq function
    test_value = household.get_bq(BQ, j, p, method)
    print("Test value = ", test_value)
    assert np.allclose(test_value, expected)


def test_get_bq_conserves_with_income_varying_demographics():
    """
    Bequests received must equal bequests left when group population
    shares differ from lambdas, as they do with demographic gradients
    across lifetime income groups (mortality varying by j).
    """
    p = Specifications()
    p.S = 3
    p.J = 2
    p.T = 3
    p.lambdas = np.array([0.6, 0.4])
    p.use_zeta = False
    # non-separable omega: group 0 has relatively fewer old survivors
    p.omega_SS = np.array([[0.18, 0.08], [0.15, 0.10], [0.22, 0.27]])
    assert not np.allclose(p.omega_SS.sum(axis=0), p.lambdas)
    p.omega = np.tile(p.omega_SS.reshape((1, p.S, p.J)), (p.T, 1, 1))
    BQ = np.array([1.7, 3.1])
    # SS, all j
    bq = household.get_bq(BQ, None, p, "SS")
    received = (bq * p.omega_SS).sum()
    assert np.allclose(received, BQ.sum())
    # SS, each j
    for j in range(p.J):
        bq_j = household.get_bq(BQ, j, p, "SS")
        assert np.allclose((bq_j * p.omega_SS[:, j]).sum(), BQ[j])
    # TPI, all j
    BQ_path = np.tile(BQ.reshape((1, p.J)), (p.T, 1))
    bq_path = household.get_bq(BQ_path, None, p, "TPI")
    received_path = (bq_path * p.omega[: p.T]).sum(axis=(1, 2))
    assert np.allclose(received_path, BQ_path.sum(axis=1))


p1 = Specifications()
p1.eta = np.tile(
    np.array([[0.1, 0.3], [0.15, 0.4], [0.05, 0.0]]).reshape(1, p2.S, p2.J),
    (p2.T, 1, 1),
)
p1.S = 3
p1.J = 2
p1.T = 3
p1.lambdas = np.array([0.6, 0.4])
p1.omega_SS = np.array([0.25, 0.25, 0.5]).reshape(
    (p1.S, 1)
) * p1.lambdas.reshape((1, p1.J))
p1.omega = np.tile(p1.omega_SS.reshape((1, p1.S, p1.J)), (p1.T, 1, 1))
TR1 = 2.5
expected1 = np.array([[1.66666667, 7.5], [2.5, 10.0], [0.416666667, 0.0]])
p2 = Specifications()
p2.S = 3
p2.rho = np.array([[0.0, 0.0, 1.0]])
p2.J = 2
p2.T = 3
p2.eta = np.tile(
    np.array([[0.1, 0.3], [0.15, 0.4], [0.05, 0.0]]).reshape(1, p2.S, p2.J),
    (p2.T, 1, 1),
)
p2.lambdas = np.array([0.6, 0.4])
p2.omega_SS = np.array([0.25, 0.25, 0.5]).reshape(
    (p2.S, 1)
) * p2.lambdas.reshape((1, p2.J))
p2.omega = np.tile(p2.omega_SS.reshape((1, p2.S, p2.J)), (p2.T, 1, 1))
TR2 = np.array([2.5, 0.8, 3.6])
expected2 = np.array([7.5, 10.0, 0.0])
expected3 = np.array(
    [
        [[1.666666667, 7.5], [2.5, 10.0], [0.416666667, 0.0]],
        [[0.533333333, 2.4], [0.8, 3.2], [0.133333333, 0.0]],
        [[2.4, 10.8], [3.6, 14.4], [0.6, 0.0]],
    ]
)
expected4 = np.array([[7.5, 10.0, 0.0], [2.4, 3.2, 0.0], [10.8, 14.4, 0.0]])
test_data = [
    (TR1, None, p1, "SS", expected1),
    (TR1, 1, p1, "SS", expected2),
    (TR2, None, p2, "TPI", expected3),
    (TR2, 1, p2, "TPI", expected4),
]


@pytest.mark.parametrize(
    "TR,j,p,method,expected",
    test_data,
    ids=["SS, all j", "SS, one j", "TPI, all j", "TPI, one j"],
)
def test_get_tr(TR, j, p, method, expected):
    # Test the get_tr function
    test_value = household.get_tr(TR, j, p, method)
    print("Test value = ", test_value)
    assert np.allclose(test_value, expected)


# Set up test for get_rm
(
    RM1,
    RM2,
    RM3,
    RM4,
    expected_rm1,
    expected_rm2,
    expected_rm3,
    expected_rm4,
) = utils.safe_read_pickle(
    os.path.join(CUR_PATH, "test_io_data", "RMrm_test_tuple.pkl")
)
j1 = 0
p_rm_1 = Specifications()
p_rm_2 = copy.deepcopy(p_rm_1)
p_rm_2.alpha_RM_1 = 0.05
p_rm_2.alpha_RM_T = 0.05
p_rm_2.g_RM = ((np.exp(p_rm_2.g_y) * (1 + p_rm_2.g_n_ss)) - 1) * np.ones(
    p_rm_2.T + p_rm_2.S
)
j2 = 3
j3 = 4
j4 = 6
p_rm_4 = copy.deepcopy(p_rm_2)
p_rm_4.g_RM = (
    (np.exp(p_rm_4.g_y) * (1 + p_rm_4.g_n_ss)) - 1 + 0.005
) * np.ones(p_rm_4.T + p_rm_4.S)
test_data_rm = [
    (RM1, j1, p_rm_1, "SS", expected_rm1),
    (RM2, j2, p_rm_2, "SS", expected_rm2),
    (RM3, j3, p_rm_2, "TPI", expected_rm3),
    (RM4, j4, p_rm_4, "TPI", expected_rm4),
]


@pytest.mark.parametrize(
    "RM,j,p,method,expected",
    test_data_rm,
    ids=["SS, zero", "SS, rm>0", "TPI, model growth", "TPI, bigger growth"],
)
def test_get_rm(RM, j, p, method, expected):
    # Test the get_rm function
    rm = household.get_rm(RM, j, p, method)
    print("Test value = ", rm)
    assert np.allclose(rm, expected)


p1 = Specifications()
p1.e = 0.99
p1.lambdas = np.array([0.25])
p1.g_y = 0.03
r1 = 0.05
w1 = 1.2
b1 = 0.5
b_splus1_1 = 0.55
n1 = 0.8
BQ1 = 0.1
rm1 = 0.0
tau_c1 = 0.05
bq1 = BQ1 / p1.lambdas
net_tax1 = 0.02
j1 = None

p2 = Specifications()
p2.e = np.array([0.99, 1.5, 0.2])
p2.lambdas = np.array([0.25])
p2.g_y = 0.03
p2.T = 3
p2.J = 1
r2 = np.array([0.05, 0.04, 0.09])
w2 = np.array([1.2, 0.8, 2.5])
b2 = np.array([0.5, 0.99, 9])
b_splus1_2 = np.array([0.55, 0.2, 4])
n2 = np.array([0.8, 3.2, 0.2])
tau_c2 = np.array([0.08, 0.32, 0.02])
BQ2 = np.array([0.1, 2.4, 0.2])
bq2 = BQ2 / p2.lambdas
rm2 = np.zeros_like(bq2)
net_tax2 = np.array([0.02, 0.5, 1.4])
j2 = None

p3 = Specifications()
p3.e = np.array([[1.0, 2.1], [0.4, 0.5], [1.6, 0.9]])
p3.lambdas = np.array([0.4, 0.6])
p3.g_y = 0.01
p3.S = 3
p3.rho = np.array([[0.0, 0.0, 1.0]])
p3.J = 2
r3 = 0.11
w3 = 0.75
b3 = np.array([[0.56, 0.7], [0.4, 0.95], [2.06, 1.7]])
b_splus1_3 = np.array([[0.4, 0.6], [0.33, 1.95], [1.6, 2.7]])
n3 = np.array([[0.9, 0.5], [0.8, 1.1], [0, 0.77]])
BQ3 = np.array([1.3, 0.3])
bq3 = BQ3 / p3.lambdas.reshape(p3.J)
rm3 = np.zeros_like(bq3)
tau_c3 = np.array([[0.09, 0.05], [0.08, 0.11], [0.0, 0.077]])
net_tax3 = np.array([[0.1, 1.1], [0.4, 0.44], [0.6, 1.7]])
j3 = None

p4 = Specifications()
p4.T = 4
p4.S = 3
p4.J = 2
p4.I = 5
p4.e = np.array([[1.0, 2.1], [0.4, 0.5], [1.6, 0.9]])
p4.lambdas = np.array([0.7, 0.3])
p4.g_y = 0.05
r4 = np.tile(
    np.reshape(np.array([0.11, 0.02, 0.08, 0.05]), (4, 1, 1)), (1, 3, 2)
)
w4 = np.tile(np.reshape(np.array([0.75, 1.3, 0.9, 0.7]), (4, 1, 1)), (1, 3, 2))
b4 = np.array(
    [
        np.array([[0.5, 0.55], [0.6, 0.9], [0.9, 0.4]]),
        np.array([[7.1, 8.0], [1.0, 2.1], [9.1, 0.1]]),
        np.array([[0.4, 0.2], [0.34, 0.56], [0.3, 0.6]]),
        np.array([[0.1, 0.2], [0.4, 0.5], [0.555, 0.76]]),
    ]
)
b_splus1_4 = np.array(
    [
        np.array([[0.4, 0.2], [1.4, 1.5], [0.5, 0.6]]),
        np.array([[7.1, 8.0], [0.4, 0.9], [9.1, 10]]),
        np.array([[0.15, 0.52], [0.44, 0.85], [0.5, 0.6]]),
        np.array([[4.1, 2.0], [0.65, 0.65], [0.25, 0.56]]),
    ]
)
n4 = np.array(
    [
        np.array([[0.8, 0.9], [0.4, 0.5], [0.55, 0.66]]),
        np.array([[0.7, 0.8], [0.2, 0.1], [0, 0.4]]),
        np.array([[0.1, 0.2], [1.4, 1.5], [0.5, 0.6]]),
        np.array([[0.4, 0.6], [0.99, 0.44], [0.35, 0.65]]),
    ]
)
BQ4 = np.tile(
    np.reshape(
        np.array([[0.1, 1.1], [0.4, 1.0], [0.6, 1.7], [0.9, 2.0]]), (4, 1, 2)
    ),
    (1, 3, 1),
)
bq4 = BQ4 / p4.lambdas.reshape(1, 1, 2)
rm4 = np.zeros_like(bq4)
tau_c2D = np.array(
    [
        [0.04, 0.06, 0.055, 0.066, 0.10],
        [0.04, 0.06, 0.055, 0.066, 0.10],
        [0.04, 0.06, 0.055, 0.066, 0.10],
        [0.04, 0.06, 0.055, 0.066, 0.10],
    ]
)
c_min4 = np.array([0.001, 0.002, 0.003, 0.0, 0.004])
p4.c_min = c_min4
min_c_expend = ((1 + tau_c2D) * c_min4.reshape(1, p4.I)).sum(axis=1)
p4.tau_c = tau_c2D
net_tax4 = np.array(
    [
        np.array([[0.01, 0.02], [0.4, 0.5], [0.05, 0.06]]),
        np.array([[0.17, 0.18], [0.08, 0.02], [0.9, 0.10]]),
        np.array([[1.0, 2.0], [0.04, 0.25], [0.15, 0.16]]),
        np.array([[0.11, 0.021], [0.044, 0.025], [0.022, 0.032]]),
    ]
)
j4 = None

test_data = [
    (
        (r1, w1, b1, b_splus1_1, n1, bq1, rm1, net_tax1, p1, "SS"),
        1.288650006,
    ),
    (
        (r2, w2, b2, b_splus1_2, n2, bq2, rm2, net_tax2, p2, "SS"),
        np.array([1.288650006, 13.76350909, 5.188181864]),
    ),
    (
        (r3, w3, b3, b_splus1_3, n3, bq3, rm3, net_tax3, p3, "SS"),
        np.array(
            [
                [4.042579933, 0.3584699],
                [3.200683445, -0.442597826],
                [3.320519733, -1.520385451],
            ]
        ),
    ),
    (
        (r4, w4, b4, b_splus1_4, n4, bq4, rm4, net_tax4, p4, "TPI"),
        np.array(
            [
                np.array(
                    [
                        [0.867348704, 5.464412447],
                        [-0.942922392, 2.776260022],
                        [1.226221595, 3.865404009],
                    ]
                ),
                np.array(
                    [
                        [1.089403787, 5.087164562],
                        [1.194920133, 4.574189347],
                        [-0.613138406, -6.70937763],
                    ]
                ),
                np.array(
                    [
                        [0.221452193, 3.714005697],
                        [1.225783575, 5.802886235],
                        [1.225507309, 6.009904009],
                    ]
                ),
                np.array(
                    [
                        [-2.749497209, 5.635124474],
                        [1.255588073, 6.637340454],
                        [1.975646512, 7.253454853],
                    ]
                ),
            ]
        )
        - np.reshape(min_c_expend, (4, 1, 1)),
    ),
]


@pytest.mark.parametrize(
    "model_args,expected",
    test_data,
    ids=["scalar", "vector", "matrix", "3D array"],
)
def test_get_cons(model_args, expected):
    # Test consumption calculation
    r, w, b, b_splus1, n, bq, rm, net_tax, p, method = model_args
    p_tilde = np.ones_like(w)
    p_i = np.ones((p.T, p.I))
    if method == "SS":
        tau_c = p.tau_c[-1, :]
    else:
        tau_c = p.tau_c
    test_value = household.get_cons(
        r,
        w,
        p_tilde,
        p_i,
        b,
        b_splus1,
        n,
        bq,
        rm,
        net_tax,
        p.e,
        tau_c,
        p,
        method,
    )

    assert np.allclose(test_value, expected)


"""
-------------------------------------------------------------------------------
test_FOC_savings() function
-------------------------------------------------------------------------------
"""
# Define variables for test of SS version
p1 = Specifications()
p1.e = np.array([1.0, 0.9, 1.4]).reshape(3, 1)
p1.sigma = 2.0
p1.J = 1
p1.beta = np.ones(p1.J) * 0.96
p1.g_y = 0.03
p1.chi_b = np.array([1.5])
p1.tau_bq = np.array([0.0])
p1.rho = np.array([[0.1, 0.2, 1.0]])
p1.lambdas = np.array([1.0])
p1.S = 3
p1.T = 3
p1.labor_income_tax_noncompliance_rate = np.zeros((p1.T + p1.S, p1.J))
p1.capital_income_tax_noncompliance_rate = np.zeros((p1.T + p1.S, p1.J))
p1.income_tax_filer = np.ones((p1.T, p1.J))
p1.wealth_tax_filer = np.ones((p1.T, p1.J))
p1.analytical_mtrs = False
etr_params = np.array(
    [
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.33, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.25, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.20, 0],
            ]
        ),
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.9, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0],
            ]
        ),
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.15, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.45, 0],
            ]
        ),
    ]
)
mtry_params = np.array(
    [
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.3, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.45, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.28, 0],
            ]
        ),
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.11, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.49, 0],
            ]
        ),
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.05, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.32, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.70, 0],
            ]
        ),
    ]
)
p1.h_wealth = np.array([0.1])
p1.m_wealth = np.array([1.0])
p1.p_wealth = np.array([0.0])
p1.tau_payroll = np.ones((1, p1.J)) * 0.15
p1.retire = np.full((p1.T + p1.S, p1.S), 2)

test_params_ss = p1
r = 0.05
w = 1.2
b = np.array([0.0, 0.8, 0.5])
b_splus1 = np.array([0.8, 0.5, 0.1])
n = np.array([0.9, 0.8, 0.5])
bq = 0.1
rm = 0.0
factor = 120000
tr = 0.22
ubi_ss = np.zeros(p1.S)
theta = np.array([0.1])
method = "SS"
j = None
test_vars_ss = (
    r,
    w,
    b,
    b_splus1,
    n,
    bq,
    rm,
    factor,
    tr,
    ubi_ss,
    theta,
    etr_params[-1, :, :],
    mtry_params[-1, :, :],
    None,
    j,
    method,
)
test_vars_ss0 = (
    r,
    w,
    b,
    b_splus1,
    n,
    bq,
    rm,
    factor,
    tr,
    ubi_ss,
    theta,
    etr_params[-1, :, :],
    mtry_params[-1, :, :],
    None,
    0,
    method,
)
expected_ss = np.array([9.9403099, -1.00478079, -140.55458776])

# Define variables/params for test of TPI version
method_tpi = "TPI"
test_params_tpi = copy.deepcopy(p1)
test_params_tpi.tau_payroll = np.ones((3, p1.J)) * 0.15
test_params_tpi.tau_bq = np.array([0.0, 0.0, 0.0])
test_params_tpi.retire = np.full(
    (test_params_tpi.T + test_params_tpi.S, test_params_tpi.S), 2
)
test_params_tpi.h_wealth = np.array([0.1, 0.1, 0.1])
test_params_tpi.m_wealth = np.array([1.0, 1.0, 1.0])
test_params_tpi.p_wealth = np.array([0.0, 0.0, 0.0])
j = 0
r_vec = np.array([0.05, 0.03, 0.04])
w_vec = np.array([1.2, 0.9, 0.8])
b_path = np.tile(np.reshape(np.array([0.0, 0.8, 0.5]), (1, 3)), (3, 1))
b_splus1_path = np.tile(np.reshape(np.array([0.8, 0.5, 0.1]), (1, 3)), (3, 1))
n_path = np.tile(np.reshape(np.array([0.9, 0.8, 0.5]), (1, 3)), (3, 1))
bq_vec = np.array([0.1, 0.05, 0.15])
rm_vec = np.zeros_like(bq_vec)
tr_vec = np.array([0.22, 0.15, 0.0])
etr_params_tpi = np.empty((p1.S, etr_params.shape[2]))
mtry_params_tpi = np.empty((p1.S, mtry_params.shape[2]))
for i in range(etr_params.shape[2]):
    etr_params_tpi[:, i] = np.diag(np.transpose(etr_params[:, : p1.S, i]))
    mtry_params_tpi[:, i] = np.diag(np.transpose(mtry_params[:, : p1.S, i]))
test_vars_tpi = (
    r_vec,
    w_vec,
    np.diag(b_path),
    np.diag(b_splus1_path),
    np.diag(n_path),
    bq_vec,
    rm_vec,
    factor,
    tr_vec,
    ubi_ss,
    theta,
    etr_params_tpi,
    mtry_params_tpi,
    0,
    j,
    method_tpi,
)
expected_tpi = np.array([300.97703103, 2.71986664, -139.91872277])

# create parameter objects with non-zero tax noncompliance
test_params_ss_noncomply = copy.deepcopy(test_params_ss)
test_params_ss_noncomply.labor_income_tax_noncompliance_rate = (
    np.ones((test_params_ss.T, test_params_ss.J)) * 0.05
)
test_params_ss_noncomply.capital_income_tax_noncompliance_rate = (
    np.ones((test_params_ss.T, test_params_ss.J)) * 0.05
)
test_params_tpi_noncomply = copy.deepcopy(test_params_tpi)
test_params_tpi_noncomply.labor_income_tax_noncompliance_rate = (
    np.ones((test_params_tpi.T, test_params_tpi.J)) * 0.05
)
test_params_tpi_noncomply.capital_income_tax_noncompliance_rate = (
    np.ones((test_params_tpi.T, test_params_tpi.J)) * 0.05
)

expected_ss_noncomply = np.array([9.57729582, -0.99595713, -140.57731873])
expected_tpi_noncomply = np.array([173.72734003, 2.16357338, -139.95857116])


# Define variables for test of SS and TPI with non-zero wealth tax
test_params_ss_tau_w = copy.deepcopy(p1)
test_params_ss_tau_w.h_wealth = np.array([0.305509])
test_params_ss_tau_w.m_wealth = np.array([2.16051])
test_params_ss_tau_w.p_wealth = np.array([0.025])
expected_ss_tau_w = np.array([9.94107316, -1.00174574, -140.5535989])

test_params_tpi_tau_w = copy.deepcopy(test_params_tpi)
test_params_tpi_tau_w.h_wealth = np.array([0.305509, 0.305509, 0.305509])
test_params_tpi_tau_w.m_wealth = np.array([2.16051, 2.16051, 2.16051])
test_params_tpi_tau_w.p_wealth = np.array([0.025, 0.025, 0.025])
expected_tpi_tau_w = np.array([300.95971044, 2.76460318, -139.91614123])

test_data = [
    (test_vars_ss, test_params_ss, expected_ss),
    (test_vars_tpi, test_params_tpi, expected_tpi),
    (test_vars_ss, test_params_ss_tau_w, expected_ss_tau_w),
    (test_vars_tpi, test_params_tpi_tau_w, expected_tpi_tau_w),
    (test_vars_ss0, test_params_ss, expected_ss),
    (test_vars_ss0, test_params_ss_noncomply, expected_ss_noncomply),
    (test_vars_ss, test_params_ss_noncomply, expected_ss_noncomply),
    (test_vars_tpi, test_params_tpi_noncomply, expected_tpi_noncomply),
]


@pytest.mark.parametrize(
    "model_vars,in_params,expected",
    test_data,
    ids=[
        "SS",
        "TPI",
        "SS - wealth tax",
        "TPI - wealth tax",
        "SS - j =0",
        "SS, j=0, noncomply",
        "SS, j=None, noncomply",
        "TPI, j=0, noncomply",
    ],
)
def test_FOC_savings(model_vars, in_params, expected):
    # Test FOC condition for household's choice of savings
    (
        r,
        w,
        b,
        b_splus1,
        n,
        BQ,
        rm,
        factor,
        tr,
        ubi,
        theta,
        etr_params,
        mtry_params,
        t,
        j,
        method,
    ) = model_vars
    params = copy.deepcopy(in_params)
    # replacement rate adjust parameter : scale by J used here
    if j is None:
        params.replacement_rate_adjust = params.replacement_rate_adjust[
            :, : len(theta)
        ]
    # reshape e matrix to be 3D
    params.e = np.tile(
        params.e.reshape(1, params.S, params.J), (params.T, 1, 1)
    )
    if method == "TPI":
        p_tilde = np.ones_like(w)
        p_i = np.ones((params.T, params.I))
    else:
        p_tilde = np.array([1.0])
        p_i = np.array([1.0])
    if j is not None:
        test_value = household.FOC_savings(
            r,
            w,
            p_tilde,
            p_i,
            b,
            b_splus1,
            n,
            BQ,
            rm,
            factor,
            tr,
            ubi,
            theta,
            params.rho[-1, :],
            etr_params,
            mtry_params,
            t,
            j,
            params,
            method,
        )
    else:
        test_value = household.FOC_savings(
            r,
            w,
            p_tilde,
            p_i,
            b,
            b_splus1,
            n,
            BQ,
            rm,
            factor,
            tr,
            ubi,
            theta,
            params.rho[-1, :],
            etr_params,
            mtry_params,
            t,
            j,
            params,
            method,
        )
    print(test_value)
    assert np.allclose(test_value, expected)


"""
-------------------------------------------------------------------------------
test_FOC_labor() function
-------------------------------------------------------------------------------
"""
# Define variables for test of SS version
p1 = Specifications()
p1.rho = np.array([0.1, 0.2, 1.0])
p1.e = np.array([1.0, 0.9, 1.4]).reshape(3, 1)
p1.sigma = 1.5
p1.g_y = 0.04
p1.b_ellipse = 0.527
p1.upsilon = 1.45
p1.chi_n = 0.75
p1.ltilde = 1.2
p1.tau_bq = np.array([0.0])
p1.lambdas = np.array([1.0])
p1.J = 1
p1.S = 3
p1.T = 3
p1.labor_income_tax_noncompliance_rate = np.zeros((p1.T + p1.S, p1.J))
p1.capital_income_tax_noncompliance_rate = np.zeros((p1.T + p1.S, p1.J))
p1.income_tax_filer = np.ones((p1.T, p1.J))
p1.wealth_tax_filer = np.ones((p1.T, p1.J))
p1.analytical_mtrs = False
etr_params = np.array(
    [
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.33, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.25, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.20, 0],
            ]
        ),
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.9, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0],
            ]
        ),
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.15, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.45, 0],
            ]
        ),
    ]
)
mtrx_params = np.array(
    [
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.22, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.44, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.18, 0],
            ]
        ),
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.9, 0],
            ]
        ),
        np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.15, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.22, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.77, 0],
            ]
        ),
    ]
)
p1.h_wealth = np.array([0.1])
p1.m_wealth = np.array([1.0])
p1.p_wealth = np.array([0.0])
p1.tau_payroll = np.ones((1, p1.J)) * 0.15
p1.retire = np.full((p1.T + p1.S, p1.S), 2)
theta = np.array([0.1])
j = 0
method = "SS"
r = 0.05
w = 1.2
b = np.array([0.0, 0.8, 0.5])
b_splus1 = np.array([0.8, 0.5, 0.1])
n = np.array([0.9, 0.8, 0.5])
bq = 0.1
rm = 0.0
factor = 120000
tr = 0.22
ubi_ss = np.zeros(p1.S)
test_params_ss = p1
test_vars_ss = (
    r,
    w,
    b,
    b_splus1,
    n,
    bq,
    rm,
    factor,
    tr,
    ubi_ss,
    theta,
    etr_params[-1, :, :],
    mtrx_params[-1, :, :],
    None,
    j,
    method,
)
expected_ss = np.array([4.77647028, 0.14075522, -0.14196852])

# Define variables/params for test of TPI version
method_tpi = "TPI"
test_params_tpi = copy.deepcopy(p1)
j = 0
test_params_tpi.retire = np.full(
    (test_params_tpi.T + test_params_tpi.S, test_params_tpi.S), 2
)
test_params_tpi.h_wealth = np.array([0.1, 0.1, 0.1])
test_params_tpi.m_wealth = np.array([1.0, 1.0, 1.0])
test_params_tpi.p_wealth = np.array([0.0, 0.0, 0.0])
test_params_tpi.tau_payroll = np.ones((3, p1.J)) * 0.15
test_params_tpi.tau_bq = np.array([0.0, 0.0, 0.0])
r_vec = np.array([0.05, 0.03, 0.04])
w_vec = np.array([1.2, 0.9, 0.8])
b_path = np.tile(np.reshape(np.array([0.0, 0.8, 0.5]), (1, 3)), (3, 1))
b_splus1_path = np.tile(np.reshape(np.array([0.8, 0.5, 0.1]), (1, 3)), (3, 1))
n_path = np.tile(np.reshape(np.array([0.9, 0.8, 0.5]), (1, 3)), (3, 1))
bq_vec = np.tile(np.array([0.1, 0.05, 0.15]).reshape(3, 1), (1, 3))
rm_vec = np.zeros_like(bq_vec)
tr_vec = np.tile(np.array([0.22, 0.15, 0.0]).reshape(3, 1), (1, 3))
etr_params_tpi = np.empty((p1.S, etr_params.shape[2]))
mtrx_params_tpi = np.empty((p1.S, mtrx_params.shape[2]))
etr_params_tpi = etr_params
mtrx_params_tpi = mtrx_params
test_vars_tpi = (
    r_vec,
    w_vec,
    b_path,
    b_splus1_path,
    n_path,
    bq_vec,
    rm_vec,
    factor,
    tr_vec,
    ubi_ss,
    theta,
    etr_params_tpi,
    mtrx_params_tpi,
    0,
    j,
    method_tpi,
)
expected_tpi = np.array(
    [
        [6.93989849e01, 7.03703184e-03, 4.32040026e-01],
        [5.07350175e01, 1.93091572e00, -3.18176601e-01],
        [2.51596643e05, 2.15801427e-01, -1.33902455e-01],
    ]
)

# Define variables/params for test of TPI version
method_tpi = "TPI"
test_params_tau_pay = copy.deepcopy(p1)
test_params_tau_pay.retire = np.full(
    (test_params_tau_pay.T + test_params_tau_pay.S, test_params_tau_pay.S), 2
)
test_params_tau_pay.h_wealth = np.array([0.1, 0.1, 0.1])
test_params_tau_pay.m_wealth = np.array([1.0, 1.0, 1.0])
test_params_tau_pay.p_wealth = np.array([0.0, 0.0, 0.0])
test_params_tau_pay.tau_payroll = np.tile(
    np.array([0.11, 0.05, 0.33]).reshape(3, 1), (1, p1.J)
)
test_params_tau_pay.tau_bq = np.array([0.0, 0.0, 0.0])
expected_tau_pay = np.array(
    [
        [2.83370314e01, 2.49648863e-02, 4.47443095e-01],
        [1.47067455e01, 1.73279932e00, -1.80823501e-01],
        [3.50954120e05, 1.39637342e-01, -4.15072835e-01],
    ]
)

# Define variables/params for test with tau_payroll that varies by J.
# The j=0 column matches test_params_tau_pay and the other columns are
# set to a very different rate, so the FOC error for j=0 (the group
# tested) is unchanged only if the j-specific payroll tax rate is used.
test_params_tau_pay_J = copy.deepcopy(test_params_tau_pay)
test_params_tau_pay_J.tau_payroll = np.ones((3, 3)) * 0.99
test_params_tau_pay_J.tau_payroll[:, 0] = np.array([0.11, 0.05, 0.33])

# create parameter objects with non-zero tax noncompliance
test_params_ss_noncomply = copy.deepcopy(test_params_ss)
test_params_ss_noncomply.labor_income_tax_noncompliance_rate = (
    np.ones((test_params_ss.T, test_params_ss.J)) * 0.05
)
test_params_ss_noncomply.capital_income_tax_noncompliance_rate = (
    np.ones((test_params_ss.T, test_params_ss.J)) * 0.05
)
test_params_tpi_noncomply = copy.deepcopy(test_params_tpi)
test_params_tpi_noncomply.labor_income_tax_noncompliance_rate = (
    np.ones((test_params_tpi.T, test_params_tpi.J)) * 0.05
)
test_params_tpi_noncomply.capital_income_tax_noncompliance_rate = (
    np.ones((test_params_tpi.T, test_params_tpi.J)) * 0.05
)

expected_ss_noncomply = np.array([4.69251429, 0.14527838, -0.09559029])
expected_tpi_noncomply = np.array(
    [
        [4.41773424e01, 2.08215139e-02, 4.34837339e-01],
        [5.10759447e01, 1.71845336e00, -2.53093346e-01],
        [2.48092106e05, 2.21159842e-01, -8.36295540e-02],
    ]
)

test_data = [
    (test_vars_ss, test_params_ss, expected_ss),
    (test_vars_tpi, test_params_tpi, expected_tpi),
    (test_vars_tpi, test_params_tau_pay, expected_tau_pay),
    (test_vars_tpi, test_params_tau_pay_J, expected_tau_pay),
    (test_vars_ss, test_params_ss_noncomply, expected_ss_noncomply),
    (test_vars_tpi, test_params_tpi_noncomply, expected_tpi_noncomply),
]


@pytest.mark.parametrize(
    "model_vars,params,expected",
    test_data,
    ids=[
        "SS",
        "TPI",
        "vary tau_payroll",
        "vary tau_payroll by J",
        "SS, noncomply",
        "TPI, noncomply",
    ],
)
def test_FOC_labor(model_vars, params, expected):
    # Test FOC condition for household's choice of labor supply
    (
        r,
        w,
        b,
        b_splus1,
        n,
        bq,
        rm,
        factor,
        tr,
        ubi,
        theta,
        etr_params,
        mtrx_params,
        t,
        j,
        method,
    ) = model_vars
    # reshape e matrix for 3D
    params.e = np.tile(
        params.e.reshape(1, params.S, params.J), (params.T, 1, 1)
    )
    if method == "TPI":
        p_tilde = np.ones_like(w)
        p_i = np.ones((params.T, params.I))
    else:
        p_tilde = np.array([1.0])
        p_i = np.array([1.0])
    test_value = household.FOC_labor(
        r,
        w,
        p_tilde,
        p_i,
        b,
        b_splus1,
        n,
        bq,
        rm,
        factor,
        tr,
        ubi,
        theta,
        params.chi_n,
        etr_params,
        mtrx_params,
        t,
        j,
        params,
        method,
    )

    assert np.allclose(test_value, expected)


def test_get_y():
    """
    Test of household.get_y() function.
    """
    # get_y is called in the SS with (S, J) household arrays, so test with
    # 2-D inputs (here J=1, a single column) and confirm the (S, J) shape is
    # preserved. A stray np.squeeze on the earnings profile previously
    # collapsed this to (S,), producing an (S, S) outer product for J=1
    # (issue #1143).
    r_p = np.array([0.05, 0.04, 0.09]).reshape(3, 1)
    w = np.array([1.2, 0.8, 2.5]).reshape(3, 1)
    b_s = np.array([0.5, 0.99, 9]).reshape(3, 1)
    n = np.array([0.8, 3.2, 0.2]).reshape(3, 1)
    expected_y = np.array([0.9754, 3.8796, 0.91]).reshape(3, 1)
    p = Specifications()
    # p.update_specifications({'S': 4, 'J': 1})
    p.S = 3
    p.rho = np.array([[0.0, 0.0, 1.0]])
    p.e = np.array([0.99, 1.5, 0.2])
    p.e = np.tile(p.e.reshape(1, p.S, 1), (p.T, 1, 1))

    test_y = household.get_y(r_p, w, b_s, n, p, "SS")
    # TODO: test with "TPI"

    assert test_y.shape == (3, 1)
    assert np.allclose(test_y, expected_y)


bssmat0 = np.array([[0.1, 0.2], [0.3, 0.4]])
nssmat0 = np.array([[0.1, 0.2], [0.3, 0.4]])
cssmat0 = np.array([[0.1, 0.2], [0.3, 0.4]])

bssmat1 = np.array([[-0.1, -0.2], [-0.3, -0.4]])
nssmat1 = np.array([[-0.1, -0.2], [3.3, 4.4]])
cssmat1 = np.array([[-0.1, -0.2], [-0.3, -0.4]])
test_data = [
    (bssmat0, nssmat0, cssmat0, 1.0),
    (bssmat1, nssmat1, cssmat1, 1.0),
]


@pytest.mark.parametrize(
    "bssmat,nssmat,cssmat,ltilde", test_data, ids=["passing", "failing"]
)
def test_constraint_checker_SS(bssmat, nssmat, cssmat, ltilde):
    household.constraint_checker_SS(bssmat, nssmat, cssmat, ltilde)
    assert True


@pytest.mark.parametrize(
    "bssmat,nssmat,cssmat,ltilde", test_data, ids=["passing", "failing"]
)
def test_constraint_checker_TPI(bssmat, nssmat, cssmat, ltilde):
    household.constraint_checker_TPI(bssmat, nssmat, cssmat, 10, ltilde)
    assert True


c_s = np.array([2.0, 3.0, 5.0, 7.0]).reshape(4, 1)
p_i = np.array([1.1, 0.8, 1.0])
p_tilde = np.array([2.3])
tau_c = np.array([0.2, 0.3, 0.5])
alpha_c = np.array([0.5, 0.3, 0.2])
c_min = np.array([0.01, 0.02, 0.0])
expected_ci = np.array(
    [
        [
            1.742424242 + 0.01,
            2.613636364 + 0.01,
            4.356060606 + 0.01,
            6.098484848 + 0.01,
        ],
        [
            1.326923077 + 0.02,
            1.990384615 + 0.02,
            3.317307692 + 0.02,
            4.644230769 + 0.02,
        ],
        [
            0.613333333 + 0.0,
            0.92 + 0.0,
            1.533333333 + 0.0,
            2.146666667 + 0.0,
        ],
    ]
).reshape(3, 4, 1)

c_s_tpi = np.tile(c_s.reshape(1, 4, 1), (3, 1, 1))
p_i_tpi = np.tile(p_i.reshape(1, 3), (3, 1))
p_tilde_tpi = np.array([2.3, 2.3, 2.3])
tau_c_tpi = np.tile(tau_c.reshape(1, 3), (3, 1))
expected_ci_tpi = np.tile(expected_ci.reshape(1, 4, 3), (3, 1, 1))


@pytest.mark.parametrize(
    "c_s,p_i,p_tilde,tau_c,alpha_c,c_min,method,expected",
    [
        (c_s, p_i, p_tilde, tau_c, alpha_c, c_min, "SS", expected_ci),
        (
            c_s_tpi,
            p_i_tpi,
            p_tilde_tpi,
            tau_c_tpi,
            alpha_c,
            c_min,
            "TPI",
            expected_ci_tpi,
        ),
    ],
    ids=["SS", "TPI"],
)
def test_get_ci(c_s, p_i, p_tilde, tau_c, alpha_c, c_min, method, expected):
    """
    Test of the get_ci function
    """
    test_ci = household.get_ci(
        c_s, p_i, p_tilde, tau_c, alpha_c, c_min, method=method
    )

    assert np.allclose(test_ci, expected_ci)


# ---------------------------------------------------------------------
# Funded defined contribution (FDC) pillar
# ---------------------------------------------------------------------


def _fdc_on_specs(tau=0.05):
    p = Specifications()
    p.update_specifications({"fdc_tau": tau, "pension_FOC_linkage": True})
    return p


def test_get_fdc_off_by_default():
    p = Specifications()
    assert not household.fdc_active(p)
    n = np.full((p.S, p.J), 0.4)
    assert household.get_fdc(0.04, 1.0, n, p.e[-1], None, p, "SS") is None
    assert household.fdc_net_flow(None) == 0.0


def test_get_fdc_time_path_one_group_at_a_time():
    p = _fdc_on_specs()
    n = np.full((p.S, p.J), 0.4)
    with pytest.raises(NotImplementedError, match="one income group"):
        household.get_fdc(0.04, 1.0, n, p.e[0], None, p, "TPI", 0)


def test_get_fdc_time_path_matches_lifetime():
    """
    On the time path, a cohort born in period t solves with the
    accounts that fdc_lifetime gives on the calendar paths, and a
    cohort alive when the path begins starts from its claims, credited
    with the period-0 return.
    """
    from ogcore import pensions

    p = _fdc_on_specs()
    j = 2
    r_path = np.linspace(0.03, 0.06, p.T + p.S)
    w_path = np.linspace(1.0, 1.2, p.T + p.S)
    n = np.linspace(0.3, 0.5, p.S)
    e = p.e[0, :, j]
    # a cohort born in period 5
    t = 5
    tpi = household.get_fdc(
        r_path[t : t + p.S], w_path[t : t + p.S], n, e, j, p, "TPI", t
    )
    full = pensions.fdc_lifetime(w_path, e, n, r_path, t, j, p)
    for a, b in zip(tpi[:-1], full[:-1]):
        assert np.allclose(a, b)
    # a cohort aged a0 when the path begins
    a0 = 30
    claims = np.zeros((p.S, p.J))
    claims[a0 - 1, j] = 0.7
    p.fdc_claims_preTP = claims
    L = p.S - a0
    part = household.get_fdc(
        r_path[:L], w_path[:L], n[a0:], e[a0:], j, p, "TPI", 0
    )
    assert part.balance.shape == (L,)
    assert np.isclose(part.balance[0], (1 + r_path[0]) * 0.7)
    n_full = n.copy()
    n_full[:a0] = 0.0
    ref = pensions.fdc_lifetime(
        w_path, e, n_full, r_path, -a0, j, p, a0=a0, A0=(1 + r_path[0]) * 0.7
    )
    for a, b in zip(part[:-1], ref[:-1]):
        assert np.allclose(a, b[a0:])


def test_get_fdc_group_matches_all_groups():
    p = _fdc_on_specs()
    n = np.full((p.S, p.J), 0.4)
    e = p.e[-1]
    all_j = household.get_fdc(0.04, 1.0, n, e, None, p, "SS")
    j = p.J - 1
    one_j = household.get_fdc(0.04, 1.0, n[:, j], e[:, j], j, p, "SS")
    assert np.allclose(all_j.contrib[:, j], one_j.contrib)
    assert np.allclose(all_j.benefit[:, j], one_j.benefit)
    assert np.allclose(
        household.fdc_net_flow(one_j), one_j.contrib - one_j.benefit
    )


@pytest.mark.parametrize("two_dim", [False, True], ids=["S", "S x J"])
def test_fdc_labor_wedge_on_euler_path(two_dim):
    """
    Along a consumption path that satisfies the savings Euler equation
    with no bequest motive, a contribution before retirement is worth
    what private saving is worth (both are lost at death), so the
    wedge is the value of the annuity's mortality credits:
    MU_s dC_s (sum_k (1 + r)^-k / annuity factor - 1).
    """
    from ogcore import pensions
    from types import SimpleNamespace

    S, R, r, g, sigma, beta = 8, 5, 0.04, 0.02, 1.5, 0.96
    p = SimpleNamespace(S=S, sigma=sigma, g_y=g)
    rho = np.array([0.01, 0.02, 0.02, 0.03, 0.05, 0.1, 0.2, 1.0])
    mu = np.ones(S)
    for s in range(S - 1):
        mu[s + 1] = mu[s] / (
            beta * (1 - rho[s]) * np.exp(-sigma * g) * (1 + r)
        )
    cons = mu ** (-1 / sigma)
    r_age = np.full(S, r)
    C, A, P, H, dC, m = pensions.fdc_lifetime_loop(
        np.linspace(0.5, 1.0, S),
        np.full(S, 0.1),
        np.zeros(S),
        np.full(S, np.inf),
        r_age,
        rho,
        R,
        g,
        0,
        0.0,
        S,
    )
    fdc = pensions.FDCLifetime(C, A, P, H, dC, m, R)
    ann = pensions.fdc_annuity_factor_loop(S, R, rho, r_age)
    certain = np.sum((1 + r) ** -np.arange(S - R))
    expected = np.where(np.arange(S) < R, mu * dC * (certain / ann - 1.0), 0.0)
    if two_dim:
        cons2 = np.column_stack((cons, cons))
        fdc2 = pensions.FDCLifetime(
            *[np.column_stack((x, x)) for x in fdc[:-1]], R
        )
        rho2 = np.column_stack((rho, rho))
        wedge = household.fdc_labor_wedge(
            cons2, 1.0, fdc2, rho2, np.array([beta, beta]), p
        )
        assert np.allclose(wedge, np.column_stack((expected, expected)))
    else:
        wedge = household.fdc_labor_wedge(cons, 1.0, fdc, rho, beta, p)
        assert np.allclose(wedge, expected)
    assert np.all(expected[:R] > 0)


def test_FOC_labor_includes_fdc():
    """
    With the pillar on, the labor FOC error equals the error computed
    with the FDC net flow added to taxes, plus the FDC wedge.
    """
    from ogcore import tax

    p = _fdc_on_specs(0.1)
    j = 0
    r, w, factor = 0.04, 1.0, 100000.0
    b = np.linspace(0.0, 0.5, p.S)
    b_splus1 = np.append(b[1:], 0.1)
    n = np.full(p.S, 0.4)
    zeros = np.zeros(p.S)
    args = (
        r,
        w,
        1.0,
        np.ones(p.I),
        b,
        b_splus1,
        n,
        zeros,
        zeros,
        factor,
        zeros,
        zeros,
        zeros,
        p.chi_n[-1],
        p.etr_params[-1],
        p.mtrx_params[-1],
        None,
        j,
        p,
        "SS",
    )
    err_on = household.FOC_labor(*args)
    e = np.squeeze(p.e[-1, :, j])
    fdc = household.get_fdc(r, w, n, e, j, p, "SS")
    taxes = tax.net_taxes(
        r,
        w,
        b,
        n,
        zeros,
        factor,
        zeros,
        zeros,
        zeros,
        None,
        j,
        False,
        "SS",
        e,
        p.etr_params[-1],
        p,
    )
    cons = household.get_cons(
        r,
        w,
        1.0,
        np.ones(p.I),
        b,
        b_splus1,
        n,
        zeros,
        zeros,
        taxes + household.fdc_net_flow(fdc),
        e,
        p.tau_c[-1, :],
        p,
    )
    p_off = copy.deepcopy(p)
    p_off.fdc_tau = np.zeros_like(p.fdc_tau)
    # the FOC without FDC, evaluated at the consumption with FDC, by
    # passing the net FDC flow through the remittances (rm enters the
    # budget with the opposite sign)
    args_off = list(args)
    args_off[8] = -household.fdc_net_flow(fdc)
    args_off[18] = p_off
    err_off = household.FOC_labor(*args_off)
    wedge = household.fdc_labor_wedge(
        cons, 1.0, fdc, p.rho[-1, :, j], p.beta[j], p
    )
    assert np.allclose(err_on, err_off + wedge)
    assert np.any(wedge != 0)


def test_fdc_labor_wedge_partial_lifetime():
    """
    For a cohort alive when the time path begins, the wedge on its
    remaining ages equals the full-life wedge at those ages: the
    discounting from s to u does not depend on where the arrays start.
    """
    from ogcore import pensions
    from types import SimpleNamespace

    S, R = 10, 6
    p = SimpleNamespace(S=S, sigma=2.0, g_y=0.02)
    rho = np.linspace(0.01, 0.3, S)
    rho[-1] = 1.0
    r = np.full(S, 0.05)
    C, A, P, H, dC, m = pensions.fdc_lifetime_loop(
        np.linspace(0.5, 1.0, S),
        np.full(S, 0.1),
        np.zeros(S),
        np.full(S, np.inf),
        r,
        rho,
        R,
        0.02,
        0,
        0.0,
        S,
    )
    fdc = pensions.FDCLifetime(C, A, P, H, dC, m, R)
    cons = np.linspace(0.6, 0.9, S)
    full = household.fdc_labor_wedge(cons, 1.0, fdc, rho, 0.97, p)
    for a0 in (2, 7):
        part = pensions.FDCLifetime(*[x[a0:] for x in fdc[:-1]], R)
        wedge = household.fdc_labor_wedge(
            cons[a0:], 1.0, part, rho[a0:], 0.97, p
        )
        assert np.allclose(wedge, full[a0:])


@pytest.mark.parametrize("linkage", [True, False], ids=["linked", "unlinked"])
def test_fdc_labor_wedge_linkage(linkage):
    """
    With pension_FOC_linkage false, the wedge is only the contribution
    cost, -MU_s dC_s; the value of the annuity the contribution buys
    is left out. With it true, that value is added.
    """
    from ogcore import pensions
    from types import SimpleNamespace

    S, R = 10, 6
    p = SimpleNamespace(S=S, sigma=2.0, g_y=0.02, pension_FOC_linkage=linkage)
    rho = np.linspace(0.01, 0.3, S)
    rho[-1] = 1.0
    C, A, P, H, dC, m = pensions.fdc_lifetime_loop(
        np.linspace(0.5, 1.0, S),
        np.full(S, 0.1),
        np.zeros(S),
        np.full(S, np.inf),
        np.full(S, 0.05),
        rho,
        R,
        0.02,
        0,
        0.0,
        S,
    )
    fdc = pensions.FDCLifetime(C, A, P, H, dC, m, R)
    cons = np.linspace(0.6, 0.9, S)
    wedge = household.fdc_labor_wedge(cons, 1.0, fdc, rho, 0.97, p)
    cost = -household.marg_ut_cons(cons, p.sigma) * dC
    if linkage:
        assert np.all(wedge[:R] > cost[:R])
    else:
        assert np.allclose(wedge, cost)


def _payroll_cap_specs():
    p = Specifications()
    p.update_specifications(
        {
            "tau_payroll": [[0.15]],
            "avg_labor_inc_t1_model_units": 0.5,
            "payroll_earn_cap_factor": [0.8, 0.6],
        }
    )
    return p


@pytest.mark.parametrize("method", ["SS", "TPI"])
def test_FOC_labor_payroll_earn_cap(method):
    """
    With a cap on the labor income subject to the payroll tax, the
    labor FOC uses the effective payroll tax rate, tau_payroll times
    min(1, cap / labor income), and consumption is net of the capped
    payroll tax.
    """
    from ogcore import tax

    p = _payroll_cap_specs()
    j = p.J - 1
    S = p.S
    factor = 100000.0
    b = np.linspace(0.0, 0.5, S)
    b_splus1 = np.append(b[1:], 0.1)
    n = np.linspace(0.02, 0.6, S)
    zeros = np.zeros(S)
    if method == "SS":
        t = None
        r, w = 0.04, 1.0
        e = np.squeeze(p.e[-1, :, j])
        chi_n = p.chi_n[-1]
        etr_params, mtrx_params = p.etr_params[-1], p.mtrx_params[-1]
        tau_c = p.tau_c[-1, :]
        cap = p.payroll_earn_cap[-1]
        noncompliance = p.labor_income_tax_noncompliance_rate[-1, j]
        filer = p.income_tax_filer[-1, j]
    else:
        t = 0
        r = np.full(S, 0.04)
        w = np.linspace(1.0, 1.1, S)
        e = np.diag(household._get_e_long(p)[t : t + S, :, j])
        chi_n = np.diag(p.chi_n[t : t + S, :])
        etr_params = np.array([p.etr_params[t + s][s] for s in range(S)])
        mtrx_params = np.array([p.mtrx_params[t + s][s] for s in range(S)])
        tau_c = p.tau_c[t : t + S, :]
        cap = p.payroll_earn_cap[t : t + S]
        noncompliance = p.labor_income_tax_noncompliance_rate[t : t + S, j]
        filer = p.income_tax_filer[t : t + S, j]
    p_tilde = 1.0 if method == "SS" else np.ones(S)
    p_i = np.ones(p.I) if method == "SS" else np.ones((S, p.I))
    args = (
        r,
        w,
        p_tilde,
        p_i,
        b,
        b_splus1,
        n,
        zeros,
        zeros,
        factor,
        zeros,
        zeros,
        zeros,
        chi_n,
        etr_params,
        mtrx_params,
        t,
        j,
        p,
        method,
    )
    err = household.FOC_labor(*args)
    y = w * e * n
    assert np.any(y > cap) and np.any(y < cap)
    taxes = tax.net_taxes(
        r,
        w,
        b,
        n,
        zeros,
        factor,
        zeros,
        zeros,
        zeros,
        t,
        j,
        False,
        method,
        e,
        etr_params,
        p,
    )
    cons = household.get_cons(
        r,
        w,
        p_tilde,
        p_i,
        b,
        b_splus1,
        n,
        zeros,
        zeros,
        taxes,
        e,
        tau_c,
        p,
        method,
    )
    mtr = tax.MTR_income(
        r,
        w,
        b,
        n,
        factor,
        False,
        e,
        etr_params,
        mtrx_params,
        noncompliance,
        filer,
        p,
    )
    tau_eff = 0.15 * np.minimum(1.0, cap / y)
    expected = household.marg_ut_cons(cons, p.sigma) * w * e * (
        1 - tau_eff - mtr
    ) - household.marg_ut_labor(n, chi_n, p)
    assert np.allclose(err, expected)
    # the payroll tax paid is the statutory rate on capped labor income
    p_off = copy.deepcopy(p)
    p_off.payroll_earn_cap = np.full(p.T + p.S, np.inf)
    taxes_off = tax.net_taxes(
        r,
        w,
        b,
        n,
        zeros,
        factor,
        zeros,
        zeros,
        zeros,
        t,
        j,
        False,
        method,
        e,
        etr_params,
        p_off,
    )
    assert np.allclose(taxes_off - taxes, 0.15 * np.maximum(y - cap, 0.0))


def test_FOC_labor_payroll_earn_cap_continuous():
    """
    The labor FOC error is continuous in labor supply at the cap on
    the labor income subject to the payroll tax, where the marginal
    payroll tax rate falls from tau_payroll to zero.
    """
    p = _payroll_cap_specs()
    j = p.J - 1
    S = p.S
    r, w, factor = 0.04, 1.0, 100000.0
    e = np.squeeze(p.e[-1, :, j])
    b = np.linspace(0.0, 0.5, S)
    b_splus1 = np.append(b[1:], 0.1)
    zeros = np.zeros(S)
    # labor supply that puts every age at the cap
    n_cap = p.payroll_earn_cap[-1] / (w * e)

    def foc(n):
        return household.FOC_labor(
            r,
            w,
            1.0,
            np.ones(p.I),
            b,
            b_splus1,
            n,
            zeros,
            zeros,
            factor,
            zeros,
            zeros,
            zeros,
            p.chi_n[-1],
            p.etr_params[-1],
            p.mtrx_params[-1],
            None,
            j,
            p,
            "SS",
        )

    eps = 1e-7
    below, above = foc(n_cap * (1 - eps)), foc(n_cap * (1 + eps))
    # a jump in the marginal rate of tau_payroll would move the error
    # by tau_payroll * w * e * u'(c)
    jump = (
        0.15
        * w
        * e
        * np.abs(below + household.marg_ut_labor(n_cap, p.chi_n[-1], p))
        / 0.85
    )
    assert np.all(np.abs(above - below) < 1e-4 * jump.max())
