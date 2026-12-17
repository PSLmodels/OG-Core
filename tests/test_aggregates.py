import pytest
import numpy as np
import copy
from ogcore import aggregates as aggr
from ogcore.parameters import Specifications

p = Specifications()
rho_vec = np.zeros((1, 40))
rho_vec[0, -1] = 1.0
new_param_values = {
    "T": 160,
    "S": 40,
    "J": 2,
    "chi_n": np.ones(2),
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1.0]],
    "wealth_tax_filer": [[1.0]],
    "replacement_rate_adjust": [[1.0]],
    "eta": (np.ones((40, 2)) / (40 * 2)),
    "lambdas": [0.6, 0.4],
    "omega": (np.ones((160, 40)) / 40).reshape(160, 40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_SS": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_S_preTP": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "imm_rates": np.zeros((160, 40, 2)).tolist(),
    "imm_rates_preTP": np.zeros((40, 2)).tolist(),
    "rho": np.tile(rho_vec.reshape(1, 40, 1), (160, 1, 2)).tolist(),
    "rho_preTP": np.tile(rho_vec.reshape(40, 1), (1, 2)).tolist(),
    "e": np.ones((40, 2)).tolist(),
}
# update parameters instance with new values for test
p.update_specifications(new_param_values)
n = np.random.rand(p.T * p.S * p.J).reshape(p.T, p.S, p.J)
L_loop = np.ones(p.T * p.S * p.J).reshape(p.T, p.S, p.J)
for t in range(p.T):
    for i in range(p.S):
        for k in range(p.J):
            L_loop[t, i, k] *= (
                p.omega[t, i, k].item()
                * n[t, i, k].item()
                * p.e[t, i, k].item()
            )
expected1 = L_loop[-1, :, :].sum()
expected2 = L_loop.sum(1).sum(1)
test_data = [(n[-1, :, :], p, "SS", expected1), (n, p, "TPI", expected2)]


@pytest.mark.parametrize("n,p,method,expected", test_data, ids=["SS", "TPI"])
def test_get_L(n, p, method, expected):
    """
    Test aggregate labor function.
    """
    L = aggr.get_L(n, p, method)
    assert np.allclose(L, expected)


# Aggregate hours worked is the same population-weighted sum as get_L but
# without the effective-labor-units (p.e) weighting.
N_loop = np.ones(p.T * p.S * p.J).reshape(p.T, p.S, p.J)
for t in range(p.T):
    for i in range(p.S):
        for k in range(p.J):
            N_loop[t, i, k] *= p.omega[t, i, k].item() * n[t, i, k].item()
expected_N_SS = N_loop[-1, :, :].sum()
expected_N_TPI = N_loop.sum(1).sum(1)
test_data_N = [
    (n[-1, :, :], p, "SS", expected_N_SS),
    (n, p, "TPI", expected_N_TPI),
]


@pytest.mark.parametrize("n,p,method,expected", test_data_N, ids=["SS", "TPI"])
def test_get_N(n, p, method, expected):
    """
    Test aggregate hours-worked function.
    """
    N = aggr.get_N(n, p, method)
    assert np.allclose(N, expected)


def test_get_L_J1_regression():
    """
    Regression test for issue #1143: aggregate labor for J=1 must use a
    proper (S, J) shape for ``p.e[-1, :, :]``. A stray ``np.squeeze`` in
    ``get_L`` collapsed the J axis to a 1-D array, which then broadcast
    against the (S, J) weight into an (S, S) outer product, scaling
    aggregate labor by S. This test checks the get_L result against a
    plain index-by-index loop so any future shape-collapse regression
    fails loudly.
    """
    rho_vec_j1 = np.zeros((1, 40))
    rho_vec_j1[0, -1] = 1.0
    p_j1 = Specifications()
    p_j1.update_specifications(
        {
            "T": 160,
            "S": 40,
            "J": 1,
            "chi_n": np.ones(1),
            "lambdas": [1.0],
            "e": np.ones((40, 1)),
            "labor_income_tax_noncompliance_rate": [[0.0]],
            "capital_income_tax_noncompliance_rate": [[0.0]],
            "income_tax_filer": [[1.0]],
            "wealth_tax_filer": [[1.0]],
            "replacement_rate_adjust": [[1.0]],
            "eta": np.ones((40, 1)) / 40,
            "omega": (np.ones((160, 40)) / 40).reshape(160, 40, 1).tolist(),
            "omega_SS": (np.ones(40) / 40).reshape(40, 1).tolist(),
            "omega_S_preTP": (np.ones(40) / 40).reshape(40, 1).tolist(),
            "imm_rates": np.zeros((160, 40, 1)).tolist(),
            "imm_rates_preTP": np.zeros((40, 1)).tolist(),
            "rho": np.tile(rho_vec_j1.reshape(1, 40, 1), (160, 1, 1)).tolist(),
            "rho_preTP": np.tile(rho_vec_j1.reshape(40, 1), (1, 1)).tolist(),
        }
    )
    n = np.random.default_rng(0).random((p_j1.S, p_j1.J))
    # Reference: explicit double-sum over ages and types.
    expected = 0.0
    for s in range(p_j1.S):
        for j in range(p_j1.J):
            expected += p_j1.omega_SS[s, j] * float(p_j1.e[-1, s, j]) * n[s, j]
    assert np.allclose(aggr.get_L(n, p_j1, "SS"), expected)


p = Specifications()
rho_vec = np.zeros((1, 40))
rho_vec[0, -1] = 1.0
new_param_values = {
    "T": 160,
    "S": 40,
    "J": 2,
    "chi_n": np.ones(2),
    "e": np.ones((40, 2)),
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1.0]],
    "wealth_tax_filer": [[1.0]],
    "replacement_rate_adjust": [[1.0]],
    "eta": (np.ones((40, 2)) / (40 * 2)),
    "lambdas": [0.6, 0.4],
    "omega": (np.ones((160, 40)) / 40).reshape(160, 40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_SS": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_S_preTP": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "imm_rates": np.zeros((160, 40, 2)).tolist(),
    "imm_rates_preTP": np.zeros((40, 2)).tolist(),
    "rho": np.tile(rho_vec.reshape(1, 40, 1), (160, 1, 2)).tolist(),
    "rho_preTP": np.tile(rho_vec.reshape(40, 1), (1, 2)).tolist(),
}
# update parameters instance with new values for test
p.update_specifications(new_param_values)
b_splus1 = 10 * np.random.rand(p.T * p.S * p.J).reshape(p.T, p.S, p.J)
K_p1 = 0.9 + np.random.rand(p.T)
K = 0.9 + np.random.rand(p.T)
omega_extended = np.append(p.omega_SS[1:, :], [[0.0, 0.0]], axis=0)
imm_extended = np.append(p.imm_rates[-1, 1:, :], [[0.0, 0.0]], axis=0)
print("Shapes:", omega_extended.shape, p.omega_SS.shape, p.omega.shape)
part2 = ((b_splus1[-1, :, :] * omega_extended * imm_extended).sum()) / (
    1 + p.g_n_ss
)
aggI_SS = (1 + p.g_n_ss) * np.exp(p.g_y) * (K_p1[-1] - part2) - (
    1.0 - p.delta
) * K[-1]
omega_shift = np.append(p.omega[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1)
imm_shift = np.append(
    p.imm_rates[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
)
part2 = ((b_splus1 * imm_shift * omega_shift).sum(1).sum(1)) / (
    1 + np.squeeze(np.hstack((p.g_n[: p.T - 1], p.g_n_ss)))
)
aggI_TPI = (1 + np.squeeze(np.hstack((p.g_n[: p.T - 1], p.g_n_ss)))) * np.exp(
    p.g_y
) * (K_p1 - part2) - (1.0 - p.delta) * K
test_data = [
    (b_splus1[-1, :, :], K_p1[-1], K[-1], p, "SS", aggI_SS),
    (b_splus1, K_p1, K, p, "TPI", aggI_TPI),
]
aggI_total_SS = (1 + p.g_n_ss) * np.exp(p.g_y) * (K[-1]) - (1.0 - p.delta) * K[
    -1
]
aggI_total_TPI = ((1 + p.g_n[: p.T]) * np.exp(p.g_y) * K_p1) - (
    1.0 - p.delta
) * K
test_data = [
    (b_splus1[-1, :, :], K_p1[-1], K[-1], p, "SS", aggI_SS),
    (b_splus1, K_p1, K, p, "TPI", aggI_TPI),
    (None, K[-1], K[-1], p, "total_ss", aggI_total_SS),
    (None, K_p1, K, p, "total_tpi", aggI_total_TPI),
]


@pytest.mark.parametrize(
    "b_splus1,K_p1,K,p,method,expected",
    test_data,
    ids=["SS", "TPI", "total_ss", "total_tpi"],
)
def test_get_I(b_splus1, K_p1, K, p, method, expected):
    """
    Text aggregate investment function.
    """
    aggI = aggr.get_I(b_splus1, K_p1, K, p, method)
    assert np.allclose(aggI, expected)


p = Specifications()
rho_vec = np.zeros((1, 40))
rho_vec[0, -1] = 1.0
new_param_values = {
    "T": 160,
    "S": 40,
    "J": 2,
    "chi_n": np.ones(2),
    "e": np.ones((40, 2)),
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1.0]],
    "wealth_tax_filer": [[1.0]],
    "replacement_rate_adjust": [[1.0]],
    "eta": (np.ones((40, 2)) / (40 * 2)),
    "lambdas": [0.6, 0.4],
    "omega": (np.ones((160, 40)) / 40).reshape(160, 40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_SS": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_S_preTP": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "imm_rates": np.zeros((160, 40, 2)).tolist(),
    "imm_rates_preTP": np.zeros((40, 2)).tolist(),
    "rho": np.tile(rho_vec.reshape(1, 40, 1), (160, 1, 2)).tolist(),
    "rho_preTP": np.tile(rho_vec.reshape(40, 1), (1, 2)).tolist(),
    "g_n_preTP": 0.01,
}
# update parameters instance with new values for test
p.update_specifications(new_param_values)
p.omega_S_preTP = p.omega[0, :]
b = -0.1 + (7 * np.random.rand(p.T * p.S * p.J).reshape(p.T, p.S, p.J))
omega_extended = np.append(
    p.omega[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
)
imm_extended = np.append(
    p.imm_rates[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
)
B_test = (b * p.omega[: p.T, :, :]) + (b * omega_extended * imm_extended)
expected1 = B_test[-1, :, :].sum() / (1.0 + p.g_n_ss)
expected2 = B_test.sum(1).sum(1) / (
    1.0 + np.hstack((p.g_n[: p.T - 1], p.g_n_ss))
)
expected3 = B_test[0, :, :].sum() / (1.0 + p.g_n_preTP)
test_data = [
    (b[-1, :, :], p, "SS", False, expected1),
    (b, p, "TPI", False, expected2),
    (b[0, :, :], p, "SS", True, expected3),
]


@pytest.mark.parametrize(
    "b,p,method,PreTP,expected", test_data, ids=["SS", "TPI", "Pre-TP"]
)
def test_get_B(b, p, method, PreTP, expected):
    """
    Test aggregate savings function.
    """
    B = aggr.get_B(b, p, method, PreTP)
    assert np.allclose(B, expected)


p = Specifications()
rho_vec = np.zeros((1, 40))
rho_vec[0, -1] = 1.0
new_param_values = {
    "T": 160,
    "S": 40,
    "J": 2,
    "chi_n": np.ones(2),
    "e": np.ones((40, 2)),
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1.0]],
    "wealth_tax_filer": [[1.0]],
    "replacement_rate_adjust": [[1.0]],
    "eta": (np.ones((40, 2)) / (40 * 2)),
    "lambdas": [0.6, 0.4],
    "omega": (np.ones((160, 40)) / 40).reshape(160, 40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_SS": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_S_preTP": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "imm_rates": np.zeros((160, 40, 2)).tolist(),
    "imm_rates_preTP": np.zeros((40, 2)).tolist(),
    "rho": np.tile(rho_vec.reshape(1, 40, 1), (160, 1, 2)).tolist(),
    "rho_preTP": np.tile(rho_vec.reshape(40, 1), (1, 2)).tolist(),
    "g_n_preTP": 0.01,
}
# update parameters instance with new values for test
p.update_specifications(new_param_values)
p.omega_S_preTP = p.omega[0, :]
# set values for some variables
r = 0.5 + 0.5 * np.random.rand(p.T)
b_splus1 = 0.06 + 7 * np.random.rand(p.T, p.S, p.J)
pop = np.append(
    p.omega_S_preTP.reshape(1, p.S, p.J), p.omega[: p.T - 1, :, :], axis=0
)
BQ_presum = b_splus1 * p.rho[0, :, :] * pop
growth_adj = (1.0 + r) / (1.0 + np.append(p.g_n_preTP, p.g_n[: p.T - 1]))
growth_adj_preTP = (1.0 + r[0]) / (1.0 + p.g_n_preTP)

expected1 = BQ_presum[-1, :, :].sum(0) * growth_adj[-1]
expected2 = BQ_presum[-1, :, 1].sum(0) * growth_adj[-1]
expected3 = BQ_presum.sum(1) * np.tile(
    np.reshape(growth_adj, (p.T, 1)), (1, p.J)
)
expected4 = BQ_presum[:, :, 1].sum(1) * growth_adj
expected5 = BQ_presum[0, :, :].sum(0) * growth_adj_preTP
expected6 = BQ_presum[0, :, 1].sum(0) * growth_adj_preTP

p2 = copy.deepcopy(p)
p2.use_zeta = True
expected7 = BQ_presum[-1, :, 1].sum() * growth_adj[-1]
expected8 = BQ_presum[:, :, 1].sum(1) * growth_adj
expected9 = (
    BQ_presum.sum(1) * np.tile(np.reshape(growth_adj, (p.T, 1)), (1, p.J))
).sum(1)
test_data = [
    (r[-1], b_splus1[-1, :, :], None, p, "SS", False, expected1),
    (r[-1], b_splus1[-1, :, 1], 1, p, "SS", False, expected2),
    (r, b_splus1, None, p, "TPI", False, expected3),
    (r, b_splus1[:, :, 1], 1, p, "TPI", False, expected4),
    (r[0], b_splus1[0, :, :], None, p, "SS", True, expected5),
    (r[0], b_splus1[0, :, 1], 1, p, "SS", True, expected6),
    (r[-1], b_splus1[-1, :, 1], 1, p2, "SS", False, expected7),
    (r, b_splus1[:, :, 1], 1, p2, "TPI", False, expected8),
    (r, b_splus1, None, p2, "TPI", False, expected9),
]


@pytest.mark.parametrize(
    "r,b_splus1,j,p,method,PreTP,expected",
    test_data,
    ids=[
        "SS, all j",
        "SS, one j",
        "TPI, all j",
        "TPI, one j",
        "Pre-TP, all j",
        "Pre-TP, one j",
        "Use zeta, SS, one j",
        "Use zeta, TPI, one j",
        "Use zeta, TPI, all j",
    ],
)
def test_get_BQ(r, b_splus1, j, p, method, PreTP, expected):
    """
    Test of aggregate bequest function.
    """
    BQ = aggr.get_BQ(r, b_splus1, j, p, method, PreTP)
    assert np.allclose(BQ, expected)


# Set up test for get_RM
Y_RM_1 = 0.625
p_RM_1 = Specifications(baseline=True)
p_RM_1.alpha_RM_1 = 0.05
p_RM_1.alpha_RM_T = 0.05
p_RM_1.g_RM = ((np.exp(p_RM_1.g_y) * (1 + p_RM_1.g_n_ss)) - 1) * np.ones(
    p_RM_1.T + p_RM_1.S
)
Y_RM_2 = Y_RM_1 * np.ones(p_RM_1.T + p_RM_1.S)
p_RM_3 = copy.deepcopy(p_RM_1)
p_RM_3.g_RM = (
    (np.exp(p_RM_1.g_y) * (1 + p_RM_1.g_n_ss)) - 1 + 0.005
) * np.ones(p_RM_1.T + p_RM_1.S)
expected_RM_1 = 0.03125
expected_RM_2 = np.array(
    [
        0.03125,
        0.03107792,
        0.03091237,
        0.03075153,
        0.0305999,
        0.03045509,
        0.03031471,
        0.03018496,
        0.03007849,
        0.02998137,
        0.02989228,
        0.02981457,
        0.02974598,
        0.02967802,
        0.02961485,
        0.0295564,
        0.02950259,
        0.02945346,
        0.02940861,
        0.02936794,
        0.0293313,
        0.02930701,
        0.02929526,
        0.02929475,
        0.02930538,
        0.02932674,
        0.02936019,
        0.02940232,
        0.02945246,
        0.02950992,
        0.02957364,
        0.02964255,
        0.02971554,
        0.02979144,
        0.02986916,
        0.02994745,
        0.03002574,
        0.03010308,
        0.03017881,
        0.03025273,
        0.03032412,
        0.03039269,
        0.03045844,
        0.03052127,
        0.03058095,
        0.03063723,
        0.03069058,
        0.03074124,
        0.03078938,
        0.03083523,
        0.03087825,
        0.03091818,
        0.03095533,
        0.0309901,
        0.03102291,
        0.03105326,
        0.03108156,
        0.03110763,
        0.03113148,
        0.03115336,
        0.03117259,
        0.03118943,
        0.03120391,
        0.03121603,
        0.03122628,
        0.03123451,
        0.03124089,
        0.03124577,
        0.03124937,
        0.03125197,
        0.03125341,
        0.03125376,
        0.03125323,
        0.03125219,
        0.03125085,
        0.03124934,
        0.0312479,
        0.03124663,
        0.03124557,
        0.03124484,
        0.03124424,
        0.03124372,
        0.03124352,
        0.03124368,
        0.03124409,
        0.03124472,
        0.03124558,
        0.03124652,
        0.03124735,
        0.03124826,
        0.03124923,
        0.03125015,
        0.031251,
        0.03125182,
        0.0312525,
        0.031253,
        0.03125329,
        0.03125338,
        0.03125329,
        0.03125304,
        0.03125267,
        0.0312522,
        0.03125167,
        0.03125112,
        0.03125056,
        0.03125004,
        0.03124956,
        0.03124915,
        0.03124881,
        0.03124856,
        0.0312484,
        0.03124833,
        0.03124834,
        0.03124842,
        0.03124857,
        0.03124877,
        0.03124901,
        0.03124927,
        0.03124954,
        0.0312498,
        0.03125005,
        0.03125003,
        0.03125002,
        0.03125001,
        0.03125001,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
    ]
)
expected_RM_3 = np.array(
    [
        0.03125,
        0.03122852,
        0.03121269,
        0.03120076,
        0.03119738,
        0.0312002,
        0.03120689,
        0.0312239,
        0.03126453,
        0.0313146,
        0.03137285,
        0.03144293,
        0.03152261,
        0.03160301,
        0.03168856,
        0.03177927,
        0.03187514,
        0.03197627,
        0.0320823,
        0.03219318,
        0.03230883,
        0.03242431,
        0.03253865,
        0.03264945,
        0.03275579,
        0.03285663,
        0.03295314,
        0.03304137,
        0.03312065,
        0.0331905,
        0.03325025,
        0.03329941,
        0.03333762,
        0.03336462,
        0.03338037,
        0.03338477,
        0.03337854,
        0.03336207,
        0.03333609,
        0.03330184,
        0.03325994,
        0.03321149,
        0.0331578,
        0.03310002,
        0.03303904,
        0.03297562,
        0.0329112,
        0.03284683,
        0.03278338,
        0.03272166,
        0.03266152,
        0.03260304,
        0.03254675,
        0.03249326,
        0.03244301,
        0.03239548,
        0.03235101,
        0.03230928,
        0.03227011,
        0.03223354,
        0.03219864,
        0.0321654,
        0.0321336,
        0.03210296,
        0.03207372,
        0.03204546,
        0.03201809,
        0.03199175,
        0.03196643,
        0.03194218,
        0.03191868,
        0.03189579,
        0.03187356,
        0.03185224,
        0.03183187,
        0.03181251,
        0.03179425,
        0.03177713,
        0.03176108,
        0.03174616,
        0.03173208,
        0.03171875,
        0.03170634,
        0.03169485,
        0.03168412,
        0.0316741,
        0.03166473,
        0.03165586,
        0.03164726,
        0.03163908,
        0.03163129,
        0.03162377,
        0.03161646,
        0.03160939,
        0.03160244,
        0.03159554,
        0.03158866,
        0.0315818,
        0.03157497,
        0.03156817,
        0.03156143,
        0.03155477,
        0.03154823,
        0.03154182,
        0.03153557,
        0.03152949,
        0.03152362,
        0.03151794,
        0.03151248,
        0.03150724,
        0.03150221,
        0.03149739,
        0.03149277,
        0.03148833,
        0.03148406,
        0.03147995,
        0.03147598,
        0.03147212,
        0.03146837,
        0.0314647,
        0.0314611,
        0.0314573,
        0.0314536,
        0.03144998,
        0.03144644,
        0.03144297,
        0.03143957,
        0.03143624,
        0.03143298,
        0.03142978,
        0.03142664,
        0.03142357,
        0.03142055,
        0.03141759,
        0.03141468,
        0.03141183,
        0.03140903,
        0.03140628,
        0.03140358,
        0.03140093,
        0.03139832,
        0.03139576,
        0.03139325,
        0.03139078,
        0.03138835,
        0.03138596,
        0.03138361,
        0.0313813,
        0.03137902,
        0.03137679,
        0.03137459,
        0.03137242,
        0.03137029,
        0.03136819,
        0.03136613,
        0.0313641,
        0.0313621,
        0.03136013,
        0.03135818,
        0.03135627,
        0.03135439,
        0.03135253,
        0.0313507,
        0.0313489,
        0.03134712,
        0.03134537,
        0.03134365,
        0.03134195,
        0.03134027,
        0.03133861,
        0.03133698,
        0.03133537,
        0.03133379,
        0.03133222,
        0.03133067,
        0.03132915,
        0.03132765,
        0.03132616,
        0.0313247,
        0.03132325,
        0.03132182,
        0.03132041,
        0.03131902,
        0.03131765,
        0.03131629,
        0.03131495,
        0.03131363,
        0.03131232,
        0.03131103,
        0.03130975,
        0.03130849,
        0.03130725,
        0.03130602,
        0.0313048,
        0.0313036,
        0.03130242,
        0.03130124,
        0.03130008,
        0.03129894,
        0.03129781,
        0.03129669,
        0.03129558,
        0.03129448,
        0.0312934,
        0.03129233,
        0.03129127,
        0.03129022,
        0.03128919,
        0.03128816,
        0.03128715,
        0.03128615,
        0.03128515,
        0.03128417,
        0.0312832,
        0.03128224,
        0.03128129,
        0.03128035,
        0.03127942,
        0.0312785,
        0.03127759,
        0.03127668,
        0.03127579,
        0.0312749,
        0.03127403,
        0.03127316,
        0.0312723,
        0.03127145,
        0.03127061,
        0.03126978,
        0.03126895,
        0.03126814,
        0.03126733,
        0.03126653,
        0.03126573,
        0.03126495,
        0.03126417,
        0.03126339,
        0.03126263,
        0.03126187,
        0.03126112,
        0.03126038,
        0.03125964,
        0.03125891,
        0.03125819,
        0.03125747,
        0.03125676,
        0.03125606,
        0.03125536,
        0.03125467,
        0.03125399,
        0.03125331,
        0.03125263,
        0.03125197,
        0.03125131,
        0.03125065,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
        0.03125,
    ]
)


def expected_RM_path(Y, p):
    RM = np.zeros_like(Y)
    RM[0] = p.alpha_RM_1 * Y[0]
    for t in range(1, p.tG1):
        RM[t] = ((1 + p.g_RM[t]) / (np.exp(p.g_y) * (1 + p.g_n[t - 1]))) * RM[
            t - 1
        ]
    rho_vec = np.linspace(0, 1, p.tG2 - p.tG1)
    for t in range(p.tG1, p.tG2 - 1):
        RM[t] = (
            rho_vec[t - p.tG1] * p.alpha_RM_T * Y[t]
            + (1 - rho_vec[t - p.tG1])
            * ((1 + p.g_RM[t]) / (np.exp(p.g_y) * (1 + p.g_n[t - 1])))
            * RM[t - 1]
        )
    RM[p.tG2 - 1 :] = p.alpha_RM_T * Y[p.tG2 - 1 :]
    return RM


expected_RM_2 = expected_RM_path(Y_RM_2, p_RM_1)
expected_RM_3 = expected_RM_path(Y_RM_2, p_RM_3)
test_data_RM = [
    (Y_RM_1, p_RM_1, "SS", expected_RM_1),
    (Y_RM_2, p_RM_1, "TPI", expected_RM_2),
    (Y_RM_2, p_RM_3, "TPI", expected_RM_3),
]


@pytest.mark.parametrize(
    "Y,p,method,expected",
    test_data_RM,
    ids=[
        "SS, alpha_RM_T=0.05",
        "TPI, model growth",
        "TPI, bigger growth",
    ],
)
def test_get_RM(Y, p, method, expected):
    """
    Test of aggregate remittances function.
    """
    RM = aggr.get_RM(Y, p, method)
    assert np.allclose(RM, expected)


p = Specifications()
rho_vec = np.zeros((1, 40))
rho_vec[0, -1] = 1.0
new_param_values = {
    "T": 160,
    "S": 40,
    "J": 2,
    "chi_n": np.ones(2),
    "e": np.ones((40, 2)),
    "M": 3,
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1.0]],
    "wealth_tax_filer": [[1.0]],
    "replacement_rate_adjust": [[1.0]],
    "eta": (np.ones((40, 2)) / (40 * 2)),
    "lambdas": [0.6, 0.4],
    "omega": (np.ones((160, 40)) / 40).reshape(160, 40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_SS": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_S_preTP": (np.ones(40) / 40).reshape(40, 1)
    * np.array([0.6, 0.4]).tolist(),
    "imm_rates": np.zeros((160, 40, 2)).tolist(),
    "imm_rates_preTP": np.zeros((40, 2)).tolist(),
    "rho": np.tile(rho_vec.reshape(1, 40, 1), (160, 1, 2)).tolist(),
    "rho_preTP": np.tile(rho_vec.reshape(40, 1), (1, 2)).tolist(),
}
# update parameters instance with new values for test
p.update_specifications(new_param_values)
# make up some consumption values for testing
c = 0.1 + 0.5 * np.random.rand(p.T * p.M * p.S * p.J).reshape(
    p.T, p.M, p.S, p.J
)
aggC_presum = c * np.tile(
    np.reshape(p.omega[: p.T, :, :], (p.T, 1, p.S, p.J)), (1, p.M, 1, 1)
)
expected1 = aggC_presum[-1, -1, :, :].sum(-1).sum(-1)
expected2 = aggC_presum[:, -1, :, :].sum(-1).sum(-1)
test_data = [
    (c[-1, -1, :, :], p, "SS", expected1),
    (c[:, -1, :, :], p, "TPI", expected2),
]


@pytest.mark.parametrize("c,p,method,expected", test_data, ids=["SS", "TPI"])
def test_get_C(c, p, method, expected):
    """
    Test aggregate consumption function.
    """
    C = aggr.get_C(c, p, method)
    assert np.allclose(C, expected)


"""
-------------------------------------------------------------------------------
CI test of revenue() function
-------------------------------------------------------------------------------
"""
p = Specifications()
num_tax_params = 12
rho_vec = np.zeros((1, 20))
rho_vec[0, -1] = 1.0
new_param_values = {
    "T": 30,
    "S": 20,
    "J": 2,
    "chi_n": np.ones(2),
    "e": np.ones((20, 2)),
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1.0]],
    "wealth_tax_filer": [[1.0]],
    "replacement_rate_adjust": [[1.0]],
    "eta": (np.ones((20, 2)) / (20 * 2)),
    "lambdas": [0.6, 0.4],
    "tau_bq": [0.17],
    "tau_payroll": [[0.5]],
    "h_wealth": [0.1],
    "p_wealth": [0.2],
    "m_wealth": [1.0],
    "cit_rate": [[0.2]],
    "delta_tau_annual": [
        [float(1 - ((1 - 0.0975) ** (20 / (p.ending_age - p.starting_age))))]
    ],
    "omega": (np.ones((30, 20)) / 20).reshape(30, 20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_SS": (np.ones(20) / 20).reshape(20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_S_preTP": (np.ones(20) / 20).reshape(20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "imm_rates": np.zeros((30, 20, 2)).tolist(),
    "imm_rates_preTP": np.zeros((20, 2)).tolist(),
    "rho": np.tile(rho_vec.reshape(1, 20, 1), (30, 1, 2)).tolist(),
    "rho_preTP": np.tile(rho_vec.reshape(20, 1), (1, 2)).tolist(),
}
p.update_specifications(new_param_values)
# make up some consumption values for testing
# Assign values to variables for tests
random_state = np.random.RandomState(10)
r = 0.067 + (0.086 - 0.067) * random_state.rand(p.T)
w = 0.866 + (0.927 - 0.866) * random_state.rand(p.T)
b = 6.94 * random_state.rand(p.T * p.S * p.J).reshape(p.T, p.S, p.J)
c = np.ones((p.T, p.S, p.J)) * 2.2
n = 0.191 + (0.503 - 0.191) * random_state.rand(p.T * p.S * p.J).reshape(
    p.T, p.S, p.J
)
BQ = 0.032 + (0.055 - 0.032) * random_state.rand(p.T * p.S * p.J).reshape(
    p.T, p.S, p.J
)
bq = BQ / p.lambdas.reshape(1, 1, p.J)
Y = 0.561 + (0.602 - 0.561) * random_state.rand(p.T).reshape(p.T, 1)
L = 0.416 + (0.423 - 0.416) * random_state.rand(p.T).reshape(p.T, 1)
K = 0.957 + (1.163 - 0.957) * random_state.rand(p.T).reshape(p.T, 1)
ubi = np.zeros((p.T, p.S, p.J))
factor = 140000.0
# update parameters instance with new values for test
p.e = 0.263 + (2.024 - 0.263) * random_state.rand(p.S * p.J).reshape(p.S, p.J)
p.e = np.tile(p.e.reshape(1, p.S, p.J), (p.T, 1, 1))
p.omega = (
    0.039
    * random_state.rand(p.T * p.S).reshape(p.T, p.S, 1)
    * np.squeeze(p.lambdas)
)
p.omega = p.omega / p.omega.sum(axis=1).sum(axis=1).reshape(p.T, 1, 1)
p.omega_SS = p.omega[-1, :, :]
etr_params = 0.22 * random_state.rand(
    p.T * p.S * p.J * num_tax_params
).reshape(p.T, p.S, p.J, num_tax_params)
theta = 0.101 + (0.156 - 0.101) * random_state.rand(p.J)

p3 = Specifications()
rho_vec = np.zeros((1, 20))
rho_vec[0, -1] = 1.0
new_param_values3 = {
    "T": 30,
    "S": 20,
    "J": 2,
    "chi_n": np.ones(2),
    "e": np.ones((20, 2)),
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1.0]],
    "wealth_tax_filer": [[1.0]],
    "eta": (np.ones((20, 2)) / (20 * 2)),
    "lambdas": [0.6, 0.4],
    "tau_bq": [0.17],
    "tau_payroll": [[0.5]],
    "h_wealth": [0.1],
    "p_wealth": [0.2],
    "m_wealth": [1.0],
    "cit_rate": [[0.2]],
    "inv_tax_credit": [[0.02]],
    "replacement_rate_adjust": [
        [1.5, 1.5],
        [1.5, 1.5],
        [1.5, 1.5],
        [1.6, 1.6],
        [1.0, 1.0],
    ],
    "delta_tau_annual": [
        [float(1 - ((1 - 0.0975) ** (20 / (p3.ending_age - p3.starting_age))))]
    ],
    "omega": (np.ones((30, 20)) / 20).reshape(30, 20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_SS": (np.ones(20) / 20).reshape(20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_S_preTP": (np.ones(20) / 20).reshape(20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "imm_rates": np.zeros((30, 20, 2)).tolist(),
    "imm_rates_preTP": np.zeros((20, 2)).tolist(),
    "rho": np.tile(rho_vec.reshape(1, 20, 1), (30, 1, 2)).tolist(),
    "rho_preTP": np.tile(rho_vec.reshape(20, 1), (1, 2)).tolist(),
}
p3.update_specifications(new_param_values3)
p3.e = p.e
p3.omega = p.omega
p3.omega_SS = p.omega_SS
Inv3 = p3.delta * K
inv_tax_cred_rev3 = np.squeeze(p3.inv_tax_credit[: p3.T] * Inv3)

p_u = Specifications()
rho_vec = np.zeros((1, 20))
rho_vec[0, -1] = 1.0
new_param_values_ubi = {
    "T": 30,
    "S": 20,
    "J": 2,
    "chi_n": np.ones(2),
    "e": np.ones((20, 2)),
    "labor_income_tax_noncompliance_rate": [[0.0]],
    "capital_income_tax_noncompliance_rate": [[0.0]],
    "income_tax_filer": [[1.0]],
    "wealth_tax_filer": [[1.0]],
    "replacement_rate_adjust": [[1.0]],
    "eta": (np.ones((20, 2)) / (20 * 2)),
    "lambdas": [0.6, 0.4],
    "tau_bq": [0.17],
    "tau_payroll": [[0.5]],
    "h_wealth": [0.1],
    "p_wealth": [0.2],
    "m_wealth": [1.0],
    "cit_rate": [[0.2]],
    "delta_tau_annual": [
        [
            float(
                1
                - ((1 - 0.0975) ** (20 / (p_u.ending_age - p_u.starting_age)))
            )
        ]
    ],
    "ubi_nom_017": 1000,
    "ubi_nom_1864": 1500,
    "ubi_nom_65p": 500,
    "omega": (np.ones((30, 20)) / 20).reshape(30, 20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_SS": (np.ones(20) / 20).reshape(20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "omega_S_preTP": (np.ones(20) / 20).reshape(20, 1)
    * np.array([0.6, 0.4]).tolist(),
    "imm_rates": np.zeros((30, 20, 2)).tolist(),
    "imm_rates_preTP": np.zeros((20, 2)).tolist(),
    "rho": np.tile(rho_vec.reshape(1, 20, 1), (30, 1, 2)).tolist(),
    "rho_preTP": np.tile(rho_vec.reshape(20, 1), (1, 2)).tolist(),
}
p_u.update_specifications(new_param_values_ubi)
# make up some consumption values for testing
# Assign values to variables for tests
random_state = np.random.RandomState(10)
r_u = 0.067 + (0.086 - 0.067) * random_state.rand(p_u.T)
w_u = 0.866 + (0.927 - 0.866) * random_state.rand(p_u.T)
b_u = 6.94 * random_state.rand(p_u.T * p_u.S * p_u.J).reshape(
    p_u.T, p_u.S, p_u.J
)
c_u = np.ones((p_u.T, p_u.S, p_u.J)) * 2.2
n_u = 0.191 + (0.503 - 0.191) * random_state.rand(
    p_u.T * p_u.S * p_u.J
).reshape(p_u.T, p_u.S, p_u.J)
BQ_u = 0.032 + (0.055 - 0.032) * random_state.rand(
    p_u.T * p_u.S * p_u.J
).reshape(p_u.T, p_u.S, p_u.J)
bq_u = BQ_u / p_u.lambdas.reshape(1, 1, p_u.J)
Y_u = 0.561 + (0.602 - 0.561) * random_state.rand(p_u.T).reshape(p_u.T, 1)
L_u = 0.416 + (0.423 - 0.416) * random_state.rand(p_u.T).reshape(p_u.T, 1)
K_u = 0.957 + (1.163 - 0.957) * random_state.rand(p_u.T).reshape(p_u.T, 1)
factor_u = 140000.0
ubi_u = p_u.ubi_nom_array / factor_u
# update parameters instance with new values for test
p_u.e = 0.263 + (2.024 - 0.263) * random_state.rand(p.S * p.J).reshape(
    p.S, p.J
)
p_u.e = np.tile(p_u.e.reshape(1, p_u.S, p_u.J), (p_u.T, 1, 1))
p_u.omega = (
    0.039
    * random_state.rand(p_u.T * p_u.S).reshape(p_u.T, p_u.S, 1)
    * np.squeeze(p_u.lambdas)
)
p_u.omega = p_u.omega / p_u.omega.sum(axis=1).sum(axis=1).reshape(p_u.T, 1, 1)
p_u.omega_SS = p_u.omega[-1, :, :]
etr_params_u = 0.22 * random_state.rand(
    p_u.T * p_u.S * p_u.J * num_tax_params
).reshape(p_u.T, p_u.S, p_u.J, num_tax_params)
theta_u = 0.101 + (0.156 - 0.101) * random_state.rand(p_u.J)
# vector of output prices
p_m = np.ones((p.T, p.M))

expected1 = 0.5688319028341413
expected2 = np.array(
    [
        0.58978896,
        0.5318829,
        0.58291302,
        0.56616446,
        0.60152253,
        0.63685373,
        0.60718972,
        0.56236328,
        0.56929121,
        0.60536959,
        0.58763365,
        0.59627562,
        0.55409009,
        0.56782614,
        0.56400569,
        0.6636463,
        0.59160813,
        0.64735391,
        0.72066489,
        0.64096484,
        0.61899218,
        0.58806093,
        0.54783766,
        0.5393597,
        0.55685316,
        0.65395071,
        0.58946501,
        0.64129696,
        0.58759922,
        0.5580478,
    ]
)
expected3 = (
    np.array(
        [
            0.58978896,
            0.5318829,
            0.58291302,
            0.56616446,
            0.60152253,
            0.63685373,
            0.60718972,
            0.56236328,
            0.56929121,
            0.60536959,
            0.58763365,
            0.59627562,
            0.55409009,
            0.56782614,
            0.56400569,
            0.6636463,
            0.59160813,
            0.64735391,
            0.72066489,
            0.64096484,
            0.61899218,
            0.58806093,
            0.54783766,
            0.5393597,
            0.55685316,
            0.65395071,
            0.58946501,
            0.64129696,
            0.58759922,
            0.5580478,
        ]
    )
    - inv_tax_cred_rev3
)
expected4 = 0.5688319028341413
expected5 = np.array(
    [
        0.58978896,
        0.5318829,
        0.58291302,
        0.56616446,
        0.60152253,
        0.63685373,
        0.60718972,
        0.56236328,
        0.56929121,
        0.60536959,
        0.58763365,
        0.59627562,
        0.55409009,
        0.56782614,
        0.56400569,
        0.6636463,
        0.59160813,
        0.64735391,
        0.72066489,
        0.64096484,
        0.61899218,
        0.58806093,
        0.54783766,
        0.5393597,
        0.55685316,
        0.65395071,
        0.58946501,
        0.64129696,
        0.58759922,
        0.5580478,
    ]
)
test_data = [
    (
        r[0],
        w[0],
        b[0, :, :],
        n[0, :, :],
        bq[0, :, :],
        c[0, :, :],
        Y[0],
        L[0],
        K[0],
        p_m[-1, :],
        factor,
        ubi[0, :, :],
        theta,
        etr_params[-1, :, :, :],
        p.e[-1, :, :],
        p,
        None,
        "SS",
        expected1,
    ),
    (
        r,
        w,
        b,
        n,
        bq,
        c,
        Y,
        L,
        K,
        p_m,
        factor,
        ubi,
        theta,
        etr_params,
        p.e,
        p,
        None,
        "TPI",
        expected2,
    ),
    (
        r,
        w,
        b,
        n,
        bq,
        c,
        Y,
        L,
        K,
        p_m,
        factor,
        ubi,
        theta,
        etr_params,
        p.e,
        p3,
        None,
        "TPI",
        expected3,
    ),
    (
        r_u[0],
        w_u[0],
        b_u[0, :, :],
        n_u[0, :, :],
        bq_u[0, :, :],
        c_u[0, :, :],
        Y_u[0],
        L_u[0],
        K_u[0],
        p_m[-1, :],
        factor_u,
        ubi_u[0, :, :],
        theta_u,
        etr_params_u[-1, :, :, :],
        p.e[0, :, :],
        p_u,
        None,
        "SS",
        expected4,
    ),
    (
        r_u,
        w_u,
        b_u,
        n_u,
        bq_u,
        c_u,
        Y_u,
        L_u,
        K_u,
        p_m,
        factor_u,
        ubi_u,
        theta_u,
        etr_params_u,
        p.e,
        p_u,
        None,
        "TPI",
        expected5,
    ),
]


@pytest.mark.parametrize(
    "r,w,b,n,bq,c,Y,L,K,p_m,factor,ubi,theta,etr_params,e,p,m,method,expected",
    test_data,
    ids=["SS", "TPI", "TPI, replace rate adjust", "SS UBI>0", "TPI UBI>0"],
)
def test_revenue(
    r,
    w,
    b,
    n,
    bq,
    c,
    Y,
    L,
    K,
    p_m,
    factor,
    ubi,
    theta,
    etr_params,
    e,
    p,
    m,
    method,
    expected,
):
    """
    Test aggregate revenue function.
    """
    revenue, _, _, _, _, _, _, _, _, _ = aggr.revenue(
        r,
        w,
        b,
        n,
        bq,
        c,
        Y,
        L,
        K,
        p_m,
        factor,
        ubi,
        theta,
        etr_params,
        e,
        p,
        m,
        method,
    )
    print("Rev: ", revenue)
    print("Exp: ", expected)
    assert np.allclose(revenue, expected)


def test_get_payroll_tax_revenue():
    """
    Test of the aggregates.get_payroll_tax_revenue function.

    Checks both ways of representing payroll taxes: embedded in the
    income and payroll tax functions (tau_payroll == 0, the default) and
    modeled explicitly via the tau_payroll parameter.
    """
    p = Specifications()
    p.T = 3
    p.S = 2
    p.J = 2
    iit_payroll_ss = 10.0
    iit_payroll_tpi = np.array([10.0, 11.0, 12.0])
    w_ss = 1.2
    w_tpi = np.array([1.0, 1.1, 1.2])
    # household labor supply, effective labor, and population weights
    # (S x J for SS and T x S x J for TPI)
    n_ss = np.array([[0.5, 0.4], [0.3, 0.2]])
    e_ss = np.array([[1.0, 2.0], [1.5, 2.5]])
    omega_ss = np.array([[0.3, 0.2], [0.3, 0.2]])
    n_tpi = np.tile(n_ss.reshape(1, 2, 2), (p.T + 1, 1, 1))
    n_tpi[1, :, :] *= 2.0
    e_tpi = np.tile(e_ss.reshape(1, 2, 2), (p.T + 1, 1, 1))
    omega_tpi = np.tile(omega_ss.reshape(1, 2, 2), (p.T + 1, 1, 1))

    # Payroll taxes embedded in the tax functions (tau_payroll == 0)
    p.tau_payroll = np.zeros((p.T, p.J))
    p.frac_tax_payroll = np.array([0.5, 0.5, 0.5])
    pr_ss = aggr.get_payroll_tax_revenue(
        w_ss, n_ss, e_ss, omega_ss, iit_payroll_ss, p, "SS"
    )
    assert np.allclose(pr_ss, 0.5 * iit_payroll_ss)
    pr_tpi = aggr.get_payroll_tax_revenue(
        w_tpi, n_tpi, e_tpi, omega_tpi, iit_payroll_tpi, p, "TPI"
    )
    assert np.allclose(pr_tpi, 0.5 * iit_payroll_tpi)

    # Payroll taxes modeled explicitly via tau_payroll, with the rate
    # varying over time and across lifetime income groups
    p.tau_payroll = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
    pr_ss = aggr.get_payroll_tax_revenue(
        w_ss, n_ss, e_ss, omega_ss, iit_payroll_ss, p, "SS"
    )
    # hand computation: sum_{s,j} omega_{s,j} tau_j w e_{s,j} n_{s,j}
    # using the last period rates, tau = [0.3, 0.6]
    expected_ss = w_ss * (
        0.3 * 0.3 * 1.0 * 0.5
        + 0.3 * 0.3 * 1.5 * 0.3
        + 0.6 * 0.2 * 2.0 * 0.4
        + 0.6 * 0.2 * 2.5 * 0.2
    )
    assert np.allclose(pr_ss, expected_ss)
    pr_tpi = aggr.get_payroll_tax_revenue(
        w_tpi, n_tpi, e_tpi, omega_tpi, iit_payroll_tpi, p, "TPI"
    )
    expected_tpi = np.zeros(p.T)
    for t in range(p.T):
        for s in range(p.S):
            for j in range(p.J):
                expected_tpi[t] += (
                    omega_tpi[t, s, j]
                    * p.tau_payroll[t, j]
                    * w_tpi[t]
                    * e_tpi[t, s, j]
                    * n_tpi[t, s, j]
                )
    assert pr_tpi.shape == (p.T,)
    assert np.allclose(pr_tpi, expected_tpi)

    # the rate may also vary by age (set by birth cohort through
    # pension_regimes): T x S x J
    by_J = p.tau_payroll
    p.tau_payroll = by_J[:, np.newaxis, :] * np.array([1.0, 0.5]).reshape(
        1, 2, 1
    )
    pr_tpi = aggr.get_payroll_tax_revenue(
        w_tpi, n_tpi, e_tpi, omega_tpi, iit_payroll_tpi, p, "TPI"
    )
    expected_tpi = (
        p.tau_payroll
        * w_tpi.reshape(p.T, 1, 1)
        * e_tpi[: p.T]
        * n_tpi[: p.T]
        * omega_tpi[: p.T]
    ).sum(axis=(1, 2))
    assert np.allclose(pr_tpi, expected_tpi)
    # an array by age with the same rate at every age gives the result
    # of the array by period and group
    p.tau_payroll = np.repeat(by_J[:, np.newaxis, :], p.S, axis=1)
    pr_ss_3d = aggr.get_payroll_tax_revenue(
        w_ss, n_ss, e_ss, omega_ss, iit_payroll_ss, p, "SS"
    )
    assert np.allclose(pr_ss_3d, expected_ss)


test_data = [
    (
        0.04,
        0.02,
        np.array([1.0]),
        np.array([2.0]),
        0.0,
        4.0,
        np.array([0.0]),
        "SS",
        0.026666667,
    ),
    (
        np.array([0.05, 0.03, 0.03]),
        np.array([0.02, 0.01, 0.01]),
        np.array([1.0, 1.0, 1.0]),
        np.array([3.0, 4.0, 4.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([7.0, 6.0, 6.0]),
        np.array([0.0, 0.0, 0.0]),
        "TPI",
        np.array([0.029, 0.018, 0.018]),
    ),
    (
        0.04,
        0.02,
        np.array([1.0]),
        np.array([2.0]),
        0.0,
        0.0,
        np.array([0.0]),
        "SS",
        0.04,
    ),
    (
        np.array([0.05, 0.03, 0.03]),
        np.array([0.02, 0.01, 0.01]),
        np.array([1.0, 1.0, 1.0]),
        np.array([3.0, 4.0, 4.0]),
        np.array([1.0, 2.0, 2.0]),
        np.array([7.0, 6.0, 6.0]),
        np.array([0.04, 0.2, 0.2]),
        "TPI",
        np.array([0.0328572, 0.056572, 0.056572]),
    ),
    (
        0.04,
        0.02,
        np.array([1.0, 1.0]),
        np.array([2.0, 2.0]),
        0.0,
        0.0,
        np.array([0.0]),
        "SS",
        np.array([0.04, 0.04]),
    ),
    (
        np.array([0.05, 0.03, 0.03]),
        np.array([0.02, 0.01, 0.01]),
        np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        np.array([[3.0, 3.0, 3.0], [4.0, 4.0, 4.0], [4.0, 4.0, 4.0]]),
        np.array([1.0, 2.0, 2.0]),
        np.array([7.0, 6.0, 6.0]),
        np.array([[0.04, 0.04, 0.04], [0.2, 0.2, 0.2], [0.2, 0.2, 0.2]]),
        "TPI",
        np.array([0.04410725, 0.08762, 0.08762]),
    ),
]


@pytest.mark.parametrize(
    "r,r_gov,p_m,K_vec,K_g,D,MPKg_vec,method,expected",
    test_data,
    ids=[
        "SS, M=1",
        "TPI, M=1",
        "no debt",
        "TPI,MPKg>0",
        "SS, M>1",
        "TPI, M>1",
    ],
)
def test_get_r_p(r, r_gov, p_m, K_vec, K_g, D, MPKg_vec, method, expected):
    """
    Test function to compute interest rate on household portfolio.
    """
    p = Specifications()
    if method == "TPI" and p_m.ndim > 1:
        M = p_m.shape[-1]
    elif method == "SS":
        M = len(p_m)
    else:
        M = 1
    p.update_specifications({"T": 3, "M": M})

    r_p_test = aggr.get_r_p(r, r_gov, p_m, K_vec, K_g, D, MPKg_vec, p, method)

    assert np.allclose(r_p_test, expected)


test_data_rc = [
    (
        np.array([48, 55, 2, 99, 8]),  # Y
        np.array([33, 44, 0.4, 55, 6]),  # C
        np.array([4, 5, 0.01, 22, 0]),  # G
        np.array([20, 5, 0.6, 10, 1]),  # I_d
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),  # I_g
        np.array([0.1, 0, 0.016, -1.67, -0.477]),  # net_capital_flows
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),  # RM1
        np.array([0.0, 0.0, 0.0, 0.0, 0.03]),  # Foreign aid
        np.array([-9.1, 1, 0.974, 13.67, 1.477 + 0.03]),  # expected1
    ),
    (
        np.array([48, 55, 2, 99, 8]),  # Y
        np.array([33, 44, 0.4, 55, 6]),  # C
        np.array([4, 5, 0.01, 22, 0]),  # G
        np.array([20, 5, 0.6, 10, 1]),  # I_d
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),  # I_g
        np.array([0.1, 0, 0.016, -1.67, -0.477]),  # net_capital_flows
        np.array([0.0, 0.0, 0.0, 0.0, 0.03]),  # RM2
        np.array([0.0, 0.0, 0.0, 0.0, 0.03]),  # Foreign aid
        np.array([-9.1, 1, 0.974, 13.67, 1.507 + 0.03]),  # expected2
    ),
]


@pytest.mark.parametrize(
    "Y,C,G,I_d,I_g,net_capital_flows,RM,FA,expected",
    test_data_rc,
    ids=["RM=0, M=5", "RM>0, M=5"],
)
def test_resource_constraint(
    Y, C, G, I_d, I_g, net_capital_flows, RM, FA, expected
):
    """
    Test resource constraint equation.
    """
    test_RC = aggr.resource_constraint(
        Y, C, G, I_d, I_g, net_capital_flows, RM, FA
    )

    assert np.allclose(test_RC, expected)


def test_get_capital_outflows():
    """
    Test of the get_captial_outflows function.
    """
    p = Specifications()
    p.delta = 0.05
    K_f = np.array([0, 0, 0.2, 3, 0.05])
    new_borrowing_f = np.array([0, 0.1, 0.3, 4, 0.5])
    debt_service_f = np.array([0.1, 0.1, 0.3, 2, 0.02])
    r = np.array([0.03, 0.04, 0.03, 0.06, 0.01])
    expected = np.array([0.1, 0, 0.016, -1.67, -0.477])

    test_flow = aggr.get_capital_outflows(
        r, K_f, new_borrowing_f, debt_service_f, p
    )

    assert np.allclose(test_flow, expected)


def test_get_K_splits():
    """
    Test of the get_K_splits function.
    """
    B = 2.2
    K_demand_open = 0.5
    D_d = 1.1
    zeta_K = 0.2

    expected_K_d = 1.1
    expected_K_f = 0.2 * (0.5 - (2.2 - 1.1))
    expected_K = expected_K_d + expected_K_f

    test_K, test_K_d, test_K_f = aggr.get_K_splits(
        B, K_demand_open, D_d, zeta_K
    )

    np.allclose(test_K, expected_K)
    np.allclose(test_K_d, expected_K_d)
    np.allclose(test_K_f, expected_K_f)


def test_get_K_splits_negative_K_d():
    """
    Test of the get_K_splits function for case where K_d < 0.
    """
    B = 2.2
    K_demand_open = 0.5
    D_d = 2.3
    zeta_K = 0.2

    expected_K_d = 0.05
    expected_K_f = 0.2 * (0.5 - (2.2 - 2.3))
    expected_K = expected_K_d + expected_K_f

    test_K, test_K_d, test_K_f = aggr.get_K_splits(
        B, K_demand_open, D_d, zeta_K
    )

    np.allclose(test_K, expected_K)
    np.allclose(test_K_d, expected_K_d)
    np.allclose(test_K_f, expected_K_f)


alpha_c = np.array([0.5, 0.3, 0.2])
tau_c = np.array([0.09, 0.07, 0.15])
p_m_ss = np.array([1.2, 1.3, 2.5])
p_m_tpi = np.tile(p_m_ss.reshape(1, 3), (3, 1))
expected_ss = 4.367191169
expected_tpi = np.array([4.367191169, 4.367191169, 4.367191169])


@pytest.mark.parametrize(
    "p_m,tau_c,alpha_c,method,expected",
    [
        (p_m_ss, tau_c, alpha_c, "SS", expected_ss),
        (p_m_tpi, tau_c, alpha_c, "TPI", expected_tpi),
    ],
    ids=[
        "SS",
        "TPI",
    ],
)
def test_get_ptilde(p_m, tau_c, alpha_c, method, expected):
    """
    Test of the get_ptilde function.
    """

    test_vals = aggr.get_ptilde(p_m, tau_c, alpha_c, method)

    assert np.allclose(test_vals, expected)


def test_get_F_off():
    assert aggr.get_F(None, Specifications(), "SS") == 0.0


@pytest.mark.parametrize("wedge", [0.0, 0.01], ids=["no wedge", "wedge"])
def test_get_F_fund_identity(wedge):
    """
    The fund's owed balances earn r_p; less the bequests of members who
    die before retirement (credited r_fdc) and the spread kept for the
    FDC fund reserve, they pay for the start-of-period balances of the
    members alive (and the immigrants who arrive), each in the period's
    detrended units.
    """
    from ogcore import pensions

    p_f = Specifications()
    p_f.update_specifications({"fdc_tau": 0.08, "r_fdc_wedge": [wedge]})
    r_p, w = 0.05, 1.1
    n = np.linspace(0.3, 0.5, p_f.S)[:, None] * np.ones((1, p_f.J))
    fdc = pensions.fdc_ss(r_p, w, p_f.e[-1], n, p_f)
    F = aggr.get_F(fdc, p_f, "SS")
    spread = aggr.get_fdc_spread(fdc, p_f, "SS")
    BQ_f = np.sum(
        aggr.get_BQ(
            r_p,
            pensions.fdc_bequeathable(fdc, r_p, p_f),
            None,
            p_f,
            "SS",
            False,
        )
    )
    balances = (p_f.omega_SS * fdc.balance).sum()
    assert F > 0 and BQ_f > 0
    assert np.isclose(spread, wedge * F, rtol=1e-10)
    assert np.isclose((1 + r_p) * F - spread - BQ_f, balances, rtol=1e-7)
    with pytest.raises(ValueError):
        aggr.get_F(fdc, p_f, "total_ss")


@pytest.mark.parametrize("wedge", [0.0, 0.01], ids=["no wedge", "wedge"])
def test_get_F_time_path_fund_identity(wedge):
    """
    Along the time path, the fund's assets, with the period's return
    and less the bequests of members who die before retirement
    (credited r_fdc) and the spread kept for the FDC fund reserve, pay
    for the start-of-period balances of the members alive in each
    period, starting from the holdings of the households alive at t=0.
    """
    from ogcore import pensions

    p_f = Specifications()
    p_f.update_specifications({"fdc_tau": 0.08, "r_fdc_wedge": [wedge]})
    T, S, J = p_f.T, p_f.S, p_f.J
    H_ss = np.linspace(0.05, 1.0, S)[:, None] * np.ones((1, J))
    R = int(p_f.retire[-1, 0])
    H_ss[R:] = np.linspace(1.0, 0.0, S - R)[:, None]
    H0, claims0, bq0 = pensions.fdc_initial_holdings(
        {"fdc_holdings": H_ss, "fdc_R": R}, p_f
    )
    p_f.fdc_claims_preTP = claims0
    omega_ext = np.append(p_f.omega_S_preTP[1:], np.zeros((1, J)), axis=0)
    imm_ext = np.append(p_f.imm_rates_preTP[1:], np.zeros((1, J)), axis=0)
    terms0 = (
        H0 * np.exp(-p_f.g_y) * p_f.omega_S_preTP
        + claims0 * omega_ext * imm_ext
    ) / (1 + p_f.g_n_preTP)
    wedge0 = np.append(pensions.fdc_wedge_path(p_f)[0, 1:], 0.0)
    r_p = np.linspace(0.04, 0.06, T + S)
    w = np.linspace(1.0, 1.1, T + S)
    n_mat = np.full((T + S, S, J), 0.4)
    path = pensions.fdc_tpi(r_p, w, n_mat, p_f)
    F = np.zeros(T)
    F[0] = terms0.sum()
    F[1:] = aggr.get_F(path, p_f, "TPI")[: T - 1]
    spread = np.zeros(T)
    spread[0] = (wedge0[:, None] * terms0).sum()
    spread[1:] = aggr.get_fdc_spread(path, p_f, "TPI")[: T - 1]
    assert np.allclose(spread, wedge * F, rtol=1e-10)
    bq_shift = pensions.fdc_bequeathable_tpi(
        np.append(bq0[None], path.bequeathable[: T - 1], axis=0),
        r_p[:T],
        p_f,
    )
    BQ_f = aggr.get_BQ(r_p[:T], bq_shift, None, p_f, "TPI", False)
    BQ_f = BQ_f.sum(1) if np.ndim(BQ_f) > 1 else BQ_f
    balances = (
        p_f.omega[:T] * (path.holdings - path.contrib + path.benefit)
    ).sum((1, 2))
    assert np.allclose((1 + r_p[:T]) * F - spread - BQ_f, balances, rtol=1e-6)


def test_get_fdc_spread_off():
    assert aggr.get_fdc_spread(None, Specifications(), "SS") == 0.0


@pytest.mark.parametrize(
    "spread", [0.02, 0.0, -0.02], ids=["positive", "zero", "negative"]
)
def test_get_fdc_fund_reserves(spread):
    """
    In the steady state the FDC fund holds no reserve: the spread is
    paid to the government each period, or, if negative, covered by a
    transfer from the government, whatever the ceiling.
    """
    for ratio in (0.5, 0.0):
        p_z = Specifications()
        p_z.update_specifications({"fdc_fund_reserve_max_GDPratio": ratio})
        Z, revenue, transfer = aggr.get_fdc_fund_reserves(
            0.05, spread, 2.0, p_z, "SS"
        )
        assert Z == 0.0
        assert revenue == max(spread, 0.0)
        assert transfer == max(-spread, 0.0)
    with pytest.raises(ValueError):
        aggr.get_fdc_fund_reserves(0.05, spread, 2.0, p_z, "total_ss")


@pytest.mark.parametrize(
    "r_p,spread,ratio,Z0",
    [
        (0.05, 0.02, 0.5, 0.0),
        (0.05, 0.02, 0.05, 0.0),
        (0.05, -0.02, 0.5, 0.0),
        (0.05, 0.0, 0.5, 0.3),
        (0.05, 0.02, 0.0, 0.0),
    ],
    ids=[
        "below ceiling",
        "at ceiling",
        "deficit",
        "initial reserve",
        "zero ceiling",
    ],
)
def test_get_fdc_fund_reserves_time_path(r_p, spread, ratio, Z0):
    """
    On the time path the reserve follows its flow identity in every
    period from its initial value. Before tG1 it has no floor (a
    negative spread runs a deficit), never exceeds the ceiling, and pays
    only what exceeds the ceiling; at the end of period tG1 - 1 the
    whole balance is paid to the government (or the deficit covered by
    it); from tG1 on it is zero and the spread goes to the government
    each period, as in the steady state.
    """
    p_z = Specifications()
    p_z.update_specifications({"fdc_fund_reserve_max_GDPratio": ratio})
    T, tG1 = p_z.T, p_z.tG1
    Y = np.full(T, 2.0)
    Z, revenue, transfer = aggr.get_fdc_fund_reserves(
        np.full(T, r_p), np.full(T, spread), Y, p_z, "TPI", Z0=Z0
    )
    assert Z.shape == revenue.shape == transfer.shape == (T,)
    assert Z[0] == Z0
    growth = (1.0 + np.hstack((p_z.g_n[: T - 1], p_z.g_n_ss))) * np.exp(
        p_z.g_y
    )
    Z_next = np.append(Z[1:], 0.0)
    assert np.allclose(
        growth * Z_next, (1 + r_p) * Z + spread - revenue + transfer
    )
    assert np.all(revenue >= 0.0) and np.all(transfer >= 0.0)
    assert np.all((revenue == 0.0) | (transfer == 0.0))
    # before tG1: below the ceiling, no transfers from the government
    assert np.all(Z[1:tG1] <= ratio * Y[1:tG1] + 1e-12)
    assert np.all(transfer[: tG1 - 1] == 0.0)
    if spread < 0.0:
        assert np.all(Z[1:tG1] < 0.0)
    # at tG1 - 1 the balance is paid out; from tG1 on the reserve is
    # zero and the spread is paid to (or covered by) the government
    free = (1 + r_p) * Z[tG1 - 1] + spread
    assert np.isclose(revenue[tG1 - 1] - transfer[tG1 - 1], free)
    assert np.all(Z[tG1:] == 0.0)
    assert np.allclose(revenue[tG1:] - transfer[tG1:], spread)
    _, revenue_ss, transfer_ss = aggr.get_fdc_fund_reserves(
        r_p, spread, 2.0, p_z, "SS"
    )
    assert np.isclose(revenue[-1], revenue_ss)
    assert np.isclose(transfer[-1], transfer_ss)


def test_get_fdc_payroll_transfer():
    """
    With fdc_from_payroll, the government pays the population-weighted
    contributions to the FDC fund, in the steady state and on the time
    path; otherwise it pays nothing.
    """
    from ogcore import pensions

    p_f = Specifications()
    p_f.update_specifications({"fdc_tau": 0.08})
    n = np.full((p_f.S, p_f.J), 0.4)
    fdc = pensions.fdc_ss(0.04, 1.2, p_f.e[-1], n, p_f)
    T = p_f.T
    n_mat = np.full((T + p_f.S, p_f.S, p_f.J), 0.4)
    path = pensions.fdc_tpi(
        np.full(T + p_f.S, 0.04), np.full(T + p_f.S, 1.2), n_mat, p_f
    )
    assert aggr.get_fdc_payroll_transfer(fdc, p_f, "SS") == 0.0
    assert aggr.get_fdc_payroll_transfer(path, p_f, "TPI") == 0.0
    p_f.fdc_from_payroll = True
    assert aggr.get_fdc_payroll_transfer(None, p_f, "SS") == 0.0
    X = aggr.get_fdc_payroll_transfer(fdc, p_f, "SS")
    assert X > 0
    assert np.isclose(X, (p_f.omega_SS * fdc.contrib).sum())
    X_path = aggr.get_fdc_payroll_transfer(path, p_f, "TPI")
    assert X_path.shape == (T,)
    assert np.allclose(X_path, (p_f.omega[:T] * path.contrib).sum((1, 2)))
    assert np.isclose(X_path[-1], X, rtol=1e-6)
    with pytest.raises(ValueError):
        aggr.get_fdc_payroll_transfer(fdc, p_f, "total_ss")


def test_get_io_prices():
    """
    Composite prices are the input-output weighted industry prices; the
    government goods are priced relative to industry M, so they are
    exactly one when industry M supplies all of them, even at prices
    where p_M is not one.
    """
    p = Specifications()
    p.update_specifications(
        {
            "M": 2,
            "I": 2,
            "alpha_c": [0.5, 0.5],
            "gamma": [0.3, 0.35],
            "epsilon": [1.0, 1.0],
            "Z": [[1.0, 1.0]],
            "gamma_g": [0.0, 0.0],
            "cit_rate": [[0.21, 0.21]],
            "io_matrix": [[0.5, 0.5], [0.2, 0.8], [0.7, 0.3], [0.0, 1.0]],
        }
    )
    p_m = np.array([1.5, 1.2])
    p_i, p_g, p_Ig = aggr.get_io_prices(p_m, p, "SS")
    assert np.allclose(p_i, [1.35, 1.26])
    assert np.isclose(p_g, 0.7 * 1.25 + 0.3)
    assert p_Ig == 1.0
    p_m_path = np.array([[1.5, 1.2], [2.0, 1.0], [0.9, 0.9]])
    p_i, p_g, p_Ig = aggr.get_io_prices(p_m_path, p, "TPI")
    assert p_i.shape == (3, 2)
    assert np.allclose(p_i[1], [1.5, 1.2])
    assert np.allclose(p_g, [0.7 * 1.25 + 0.3, 0.7 * 2.0 + 0.3, 1.0])
    assert np.array_equal(p_Ig, np.ones(3))
    with pytest.raises(ValueError):
        aggr.get_io_prices(p_m, p, "XX")


def test_numeraire_price():
    """
    With several industries supplying capital, the capital good is the
    numeraire: its price is the capital row's weighted industry price.
    Otherwise industry M is the numeraire.
    """
    p = Specifications()
    p.update_specifications(
        {
            "M": 2,
            "I": 1,
            "alpha_c": [1.0],
            "gamma": [0.3, 0.35],
            "epsilon": [1.0, 1.0],
            "Z": [[1.0, 1.0]],
            "gamma_g": [0.0, 0.0],
            "cit_rate": [[0.21, 0.21]],
            "io_matrix": [[0.5, 0.5], [0.0, 1.0], [0.0, 1.0], [0.3, 0.7]],
        }
    )
    p_m = np.array([1.5, 1.2])
    assert np.isclose(
        aggr.numeraire_price(p_m, p, "SS"), 0.3 * 1.5 + 0.7 * 1.2
    )
    path = np.array([[1.5, 1.2], [2.0, 1.0]])
    assert np.allclose(aggr.numeraire_price(path, p, "TPI"), [1.29, 1.3])
    # with industry M supplying all capital, industry M is the numeraire,
    # as without the capital row
    p_M_only = copy.deepcopy(p)
    p_M_only.update_specifications(
        {"io_matrix": [[0.5, 0.5], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]}
    )
    assert np.isclose(aggr.numeraire_price(p_m, p_M_only, "SS"), 1.2)
    assert np.allclose(
        aggr.numeraire_price(path, p_M_only, "TPI"), path[:, -1]
    )


def test_trade_by_industry_aggregates():
    """
    Imports are the import content of each final-demand category;
    exports by industry are the fixed exports plus balancing exports in
    the composition export_shares, and are worth total exports.
    """
    p = Specifications()
    p.update_specifications(
        {
            "M": 2,
            "I": 2,
            "io_matrix": [[1.0, 0.0], [0.0, 1.0]],
            "alpha_c": [0.5, 0.5],
            "c_min": [0.0, 0.0],
            "epsilon": [1.0, 1.0],
            "gamma": [0.3, 0.3],
            "gamma_g": [0.0, 0.0],
            "cit_rate": [[0.2, 0.2]],
            "import_shares": [0.1, 0.2, 0.3, 0.4],
            "export_shares": [0.25, 0.75],
            "fixed_exports": [[0.1, 0.0]],
        }
    )
    assert np.isclose(
        aggr.get_imports(1.0, 2.0, 3.0, 4.0, p),
        0.1 + 0.4 + 0.9 + 1.6,
    )
    # import shares by good: the consumption demand by industry splits
    # into its domestic and imported parts, good by good
    p.update_specifications({"import_shares": [0.1, 0.5, 0.2, 0.3, 0.4]})
    C = np.array([2.0, 1.0])
    assert np.allclose(aggr.get_C_m(C, p, "imported"), [0.2, 0.5])
    assert np.allclose(aggr.get_C_m(C, p, "domestic"), [1.8, 0.5])
    assert np.allclose(
        aggr.get_C_m(np.tile(C, (3, 1)), p, "all"), np.tile([2.0, 1.0], (3, 1))
    )
    assert np.isclose(
        aggr.get_imports(9.0, 2.0, 3.0, 4.0, p, C_imports=0.7),
        0.7 + 0.4 + 0.9 + 1.6,
    )
    p_m = np.array([1.2, 0.9])
    X = 2.0
    X_m = aggr.get_exports_by_industry(X, p_m, p, "SS")
    assert np.isclose((p_m * X_m).sum(), X)
    X_bal = aggr.get_balancing_exports(X, p_m, p, "SS")
    assert np.isclose(X_bal, X - 1.2 * 0.1)
    assert np.allclose(
        X_m - [0.1, 0.0],
        X_bal / (0.25 * 1.2 + 0.75 * 0.9) * np.array([0.25, 0.75]),
    )
    # the time path: prices and values by period
    p_m_t = np.tile(p_m, (p.T, 1))
    X_m_t = aggr.get_exports_by_industry(np.ones(p.T) * X, p_m_t, p, "TPI")
    assert X_m_t.shape == (p.T, 2)
    assert np.allclose((p_m_t * X_m_t).sum(-1), X)
