"""
Tests of the transition path with the stochastic-income household
solver (household_solver = 'egm'). The household block along the time
path is checked against the steady state (at steady-state prices, from
the steady-state distribution, it stays there) and against OG-Core's
pension and initial-condition formulas; with one shock state, the
transition path matches OG-Core's default solver.

The tests use OG-Core's test calibration (S = 40, J = 2, T = 120) with
HSV income taxes; converged transition paths are marked local.
"""

import copy
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pytest
from distributed import Client, LocalCluster
from ogcore import SS, TPI, household_stoch, output_plots, output_tables
from ogcore import pensions, tax, utils
from ogcore import aggregates as aggr
from stoch_test_utils import egm_specs, hsv_calibration

# prices and aggregates at which households are solved outside general
# equilibrium
R, W, FACTOR = 0.05, 1.0, 100000.0
BQ = np.array([0.02, 0.03])
TR = 0.03
# variables whose reform effects (percent changes) are compared, as in
# examples/run_ogcore_example.py, and the tolerance in percentage points
MACRO_VARS = ["Y", "C", "K", "L", "r", "w"]
PP_TOL = 0.01


def constant_paths(p, sol, r=None):
    """
    Per-household paths at the prices and aggregates of the steady-state
    household solution sol (and the interest rate path r if given).
    """
    TS = p.T + p.S
    r = np.full(TS, R) if r is None else r
    n_eff = household_stoch.mean_effective_labor(
        sol.dist, sol.n_policy, sol.z_grid
    )
    return household_stoch.household_inputs_tpi(
        p,
        r,
        np.full(TS, W),
        np.ones((TS, p.M)),
        np.tile(BQ, (TS, 1)),
        np.full(TS, float(aggr.get_RM(1.0, p, "SS"))),
        np.full(TS, TR),
        FACTOR,
        p.ubi_nom_array / FACTOR,
        sol.theta,
        np.tile(n_eff, (TS, 1, 1)),
    )


def conditional(dist):
    """Distribution within each (age, type) cell."""
    return dist / dist.sum(axis=(2, 3), keepdims=True)


@pytest.fixture(scope="module")
def stationary():
    """
    The test calibration with constant demographics, three shock states
    and a wealth tax, and its steady-state household solution at fixed
    prices.
    """
    p = hsv_calibration()
    p.update_specifications(
        {"constant_demographics": True, "p_wealth": [0.02]}
    )
    p = egm_specs(p, nz=3, sigma=0.2)
    sol = household_stoch.solve_all_households_ss(
        R, W, np.ones(p.M), BQ, TR, FACTOR, p, Y=1.0
    )
    return p, sol


def test_household_block_stays_at_steady_state(stationary):
    """
    At steady-state prices and policy, from the steady-state
    distribution, the household block along the time path gives the
    steady state's means, tax liabilities and rates, Euler errors and
    inequality in every period.
    """
    p, sol = stationary
    tp = household_stoch.solve_households_tpi(
        p,
        constant_paths(p, sol),
        conditional(sol.dist),
        sol.b_grid,
        final=True,
    )
    shape = (p.T, p.S, p.J)
    expected = {
        "b_s": sol.cell_means(sol.b_s()),
        "b_sp1": sol.cell_means(sol.b_policy),
        "n": sol.cell_means(sol.n_policy),
        "n_eff": household_stoch.mean_effective_labor(
            sol.dist, sol.n_policy, sol.z_grid
        ),
        "c": sol.cell_means(sol.c_policy),
        **household_stoch.tax_cell_means(sol, R, W, FACTOR, p),
    }
    assert (expected["w_tax_liab"] > 0).any()
    for k, v in expected.items():
        np.testing.assert_allclose(
            getattr(tp, k),
            np.broadcast_to(v, shape),
            rtol=1e-9,
            atol=1e-12,
            err_msg=k,
        )
    rates = household_stoch.tax_rate_cell_means(sol, R, W, FACTOR, p)
    for k, v in rates.items():
        np.testing.assert_allclose(
            tp.rates[k], np.broadcast_to(v, shape), atol=1e-12, err_msg=k
        )
    euler = household_stoch.euler_errors(sol)["max_with_mass_by_cell"]
    np.testing.assert_allclose(
        tp.euler_savings[:, :-1], np.broadcast_to(euler, (p.T,) + euler.shape)
    )
    assert (tp.euler_savings[:, -1] == 0).all()
    assert not tp.failed.any() and not tp.above_grid.any()
    ineq = household_stoch.inequality_tpi(tp)
    ineq_ss = household_stoch.inequality_ss(sol, R, W, p)
    for k in household_stoch.TPI_LOG_MOMENTS:
        np.testing.assert_allclose(
            ineq[k]["var_of_logs"], ineq_ss[k]["var_of_logs"], rtol=1e-9
        )
    for k, v in ineq["b_s"].items():
        np.testing.assert_allclose(v, v[0], rtol=1e-9, err_msg=k)
    assert 0 < ineq["b_s"]["gini"][0] < 1
    # top wealth shares lie on the Lorenz curve of wealth over the asset
    # nodes: the node at the cutoff counts only in part
    order = np.argsort(tp.b_grid.ravel())
    mass = tp.moments["wealth_mass"][0].ravel()[order]
    wealth = tp.b_grid.ravel()[order] * mass
    population = np.concatenate(([0.0], np.cumsum(mass))) / mass.sum()
    lorenz = np.concatenate(([0.0], np.cumsum(wealth))) / wealth.sum()
    for k, share in (("top_10_share", 0.1), ("top_1_share", 0.01)):
        np.testing.assert_allclose(
            ineq["b_s"][k][0],
            1 - np.interp(1 - share, population, lorenz),
            rtol=1e-10,
            err_msg=k,
        )
    # the whole node at the cutoff would give 27.58% and 4.05%
    np.testing.assert_allclose(
        [ineq["b_s"]["top_10_share"][0], ineq["b_s"]["top_1_share"][0]],
        [0.26599, 0.03611],
        atol=2e-4,
    )


def test_cohort_inputs_follow_diagonal():
    """
    A cohort's inputs are the paths and policy along its diagonal: age s
    in period t0 + s, for the ages it lives on the time path.
    """
    p = egm_specs(hsv_calibration())
    TS, S, J = p.T + p.S, p.S, p.J
    t_idx = np.arange(TS)[:, None, None]
    s_idx = np.arange(S)[None, :, None]
    j_idx = np.arange(J)[None, None, :]
    # every (period, age, type) has its own value
    by_cell = (t_idx + 1000.0 * s_idx + 1e6 * j_idx) * np.ones((TS, S, J))
    paths = {k: by_cell + i for i, k in enumerate(["bq", "rm", "tr", "ubi"])}
    paths["pension"] = by_cell + 7
    paths.update(
        {
            "r": 0.04 + 1e-4 * np.arange(TS),
            "w": 1.0 + 1e-3 * np.arange(TS),
            "p_tilde": 1.0 + 1e-5 * np.arange(TS),
            "c_min_exp": 1e-6 * np.arange(TS),
            "factor": FACTOR,
        }
    )
    rng = np.random.default_rng(0)
    for name in (
        "tau_payroll",
        "income_tax_filer",
        "wealth_tax_filer",
        "labor_income_tax_noncompliance_rate",
        "capital_income_tax_noncompliance_rate",
    ):
        setattr(p, name, rng.uniform(0, 0.2, (TS, J)))
    p.etr_params = rng.uniform(0, 1, (TS, S, 2))
    p.chi_n = rng.uniform(1, 2, (TS, S))
    p.e = rng.uniform(0.5, 2, (p.T, S, J))
    p._e_long_cache = None
    p.rho = rng.uniform(0, 0.1, (TS, S, J))
    p.h_wealth = rng.uniform(0, 1, TS)
    p.tau_bq = rng.uniform(0, 0.1, TS)
    e_long = np.concatenate([p.e, np.tile(p.e[-1:], (S, 1, 1))])
    for t0 in (-(S - 1), -5, 0, 7, p.T - 1):
        inp, ages, times = household_stoch.lifecycle_inputs_tpi(p, paths, t0)
        np.testing.assert_array_equal(ages, np.arange(max(0, -t0), S))
        np.testing.assert_array_equal(times, t0 + ages)
        for k in ("r", "w", "p_tilde", "c_min_exp"):
            np.testing.assert_array_equal(getattr(inp, k), paths[k][times])
        for k in ("bq", "rm", "tr", "ubi", "pension"):
            np.testing.assert_array_equal(
                getattr(inp, k), paths[k][times, ages]
            )
        np.testing.assert_array_equal(inp.e, e_long[times, ages])
        np.testing.assert_array_equal(inp.rho, p.rho[times, ages])
        np.testing.assert_array_equal(inp.chi_n, p.chi_n[times, ages])
        np.testing.assert_array_equal(
            inp.etr_params, p.etr_params[times, ages]
        )
        np.testing.assert_array_equal(inp.h_wealth, p.h_wealth[times])
        np.testing.assert_array_equal(inp.tau_payroll, p.tau_payroll[times])
        # a payroll tax rate set by birth cohort also varies by age
        by_type = p.tau_payroll
        p.tau_payroll = rng.uniform(0, 0.2, (TS, S, J))
        by_cohort = household_stoch.lifecycle_inputs_tpi(p, paths, t0)[0]
        np.testing.assert_array_equal(
            by_cohort.tau_payroll, p.tau_payroll[times, ages]
        )
        for j in range(J):
            np.testing.assert_array_equal(
                by_cohort.tau_payroll[:, j],
                tax.payroll_tax_rate(p, times[0], j, "TPI", ages.size, 1),
            )
        p.tau_payroll = by_type
        np.testing.assert_array_equal(
            inp.labor_nc, p.labor_income_tax_noncompliance_rate[times]
        )
        np.testing.assert_array_equal(
            inp.bq_tax, p.tau_bq[times][:, None] * paths["bq"][times, ages]
        )


# Earnings cutoffs of the pension systems, as shares of
# avg_labor_inc_t1_model_units (1 by default), inside the range of labor
# income so that they bind for some households and not for others: about
# 0.2 to 0.55 in the tests of benefits at given labor (EARN_CAPS), and
# 0.44 to 0.49 at working ages in the equilibria of the test calibration
# with these pension systems (EQ_EARN_CAPS). Two values give a path that
# is constant over time (a single value is indexed to trend growth).
EARN_CAPS = {
    "db_earn_cap_factor": [0.35, 0.35],
    "dc_earn_cap_factor": [0.45, 0.45],
}
EQ_EARN_CAPS = {
    "db_earn_cap_factor": [0.455, 0.455],
    "dc_earn_cap_factor": [0.47, 0.47],
}
# pension systems whose benefits depend on earnings bands: the two capped
# systems and the hybrid system, which always applies its cutoffs
BANDED_SYSTEMS = [
    ("Defined Benefits", True),
    ("Notional Defined Contribution", True),
    ("Hybrid DB-NDC", False),
]


def pension_specs(p, pension_system, earn_cap=False):
    """
    p with a pension system and its benefit parameters (zero by default),
    and the earnings cutoffs ``EARN_CAPS``. Call before changing other
    attributes of p by hand: the update recomputes derived parameters.
    """
    p.update_specifications(
        {
            "pension_system": pension_system,
            "pension_earn_cap": earn_cap,
            "tau_p": 0.1,
            **EARN_CAPS,
        }
    )
    p.alpha_db = np.full((p.T + p.S, p.J), 0.01)
    return p


@pytest.mark.parametrize(
    "pension_system,earn_cap",
    [("US-Style Social Security", False), ("Defined Benefits", False)]
    + BANDED_SYSTEMS,
)
def test_pension_tpi_matches_ogcore(pension_system, earn_cap):
    """
    The pension benefits households take as given are OG-Core's along
    the time path (``pensions.pension_amount`` over all periods), with
    replacement rates and their adjustment changing over time and, for
    defined benefits, labor before the path from n_preTP. That holds
    with the cap on the labor income that earns a benefit and for the
    hybrid system, whose cutoffs bind for some households and not for
    others. (Effective labor units e are constant over time here:
    OG-Core's household problem takes them along each cohort's diagonal,
    as pension_tpi does, but its aggregate defined benefits use the
    steady-state profile.)
    """
    p = pension_specs(hsv_calibration(), pension_system, earn_cap)
    TS = p.T + p.S
    rng = np.random.default_rng(1)
    r = rng.uniform(0.04, 0.06, TS)
    w = rng.uniform(0.9, 1.1, TS)
    n = rng.uniform(0.2, 0.5, (TS, p.S, p.J))
    theta = np.array([0.3, 0.4])
    p.replacement_rate_adjust = np.ones((TS, p.J))
    p.replacement_rate_adjust[10:30] = 1.2
    p.alpha_db[20:40] = 0.015
    p.n_preTP = 0.9 * n[0]
    if (pension_system, earn_cap) in BANDED_SYSTEMS:
        # cutoffs that differ by period and by age (cohort), so that each
        # must be read at the period and age the income is earned
        p.db_earn_cap_factor = rng.uniform(0.3, 0.4, (TS, p.S))
        p.dc_earn_cap_factor = rng.uniform(0.42, 0.5, (TS, p.S))

    def outlays(p):
        return pensions.pension_amount(
            r[: p.T],
            w[: p.T],
            n[: p.T],
            1,
            theta,
            0,
            None,
            False,
            "TPI",
            p.e,
            FACTOR,
            p,
        )

    pension = household_stoch.pension_tpi(p, r, w, FACTOR, theta, n)
    expected = outlays(p)
    assert expected.max() > 0
    np.testing.assert_allclose(pension[: p.T], expected, rtol=1e-12)
    if (pension_system, earn_cap) in BANDED_SYSTEMS:
        # the cutoffs lie inside the range of labor income, and benefits
        # depend on them
        earnings = w[:, None, None] * n * p.e[-1]
        for cut in pensions.pension_earn_caps(p):
            assert earnings.min() < cut.min() <= cut.max() < earnings.max()
        looser = copy.deepcopy(p)
        looser.db_earn_cap_factor = 1.2 * p.db_earn_cap_factor
        looser.dc_earn_cap_factor = 1.2 * p.dc_earn_cap_factor
        assert (
            np.abs(
                outlays(looser) / expected.max() - expected / expected.max()
            ).max()
            > 1e-3
        )


@pytest.mark.parametrize("pension_system,earn_cap", BANDED_SYSTEMS)
def test_pension_tpi_matches_steady_state(pension_system, earn_cap):
    """
    With prices, labor and policy constant over time, the benefits
    households take as given along the time path are those of the steady
    state, with the cap on the labor income that earns a benefit and for
    the hybrid system: the two solvers of the household block read the
    same earnings cutoffs.
    """
    p = pension_specs(hsv_calibration(), pension_system, earn_cap)
    TS = p.T + p.S
    rng = np.random.default_rng(2)
    n = rng.uniform(0.2, 0.5, (p.S, p.J))
    p.n_preTP = n
    steady = household_stoch.pension_ss(p, W, FACTOR, n_eff=n, r=R)
    path = household_stoch.pension_tpi(
        p, np.full(TS, R), np.full(TS, W), FACTOR, n_eff=np.tile(n, (TS, 1, 1))
    )
    retire = int(p.retire[-1, -1])
    assert (steady[retire:] > 0).all()
    np.testing.assert_allclose(
        path[: p.T], np.broadcast_to(steady, (p.T,) + steady.shape), rtol=1e-10
    )
    uncapped = copy.deepcopy(p)
    uncapped.db_earn_cap_factor = 10.0 * p.db_earn_cap_factor
    uncapped.dc_earn_cap_factor = 10.0 * p.dc_earn_cap_factor
    other = household_stoch.pension_ss(uncapped, W, FACTOR, n_eff=n, r=R)
    assert np.abs(other / steady.max() - steady / steady.max()).max() > 1e-3


def test_points_system_tpi_not_supported():
    """
    OG-Core's aggregate pension outlays have no Points System formula
    along the time path, so the time path with the stochastic solver
    says so before solving households.
    """
    p = egm_specs(hsv_calibration())
    p.pension_system = "Points System"
    with pytest.raises(NotImplementedError, match="Points System"):
        TPI.run_TPI(p)


@pytest.mark.parametrize(
    "ndc_growth_rate,dir_growth_rate",
    [("LR GDP", "LR GDP"), ("r", "LR GDP"), ("LR GDP", "r"), ("r", "r")],
)
def test_ndc_pension_tpi_matches_aggregates(ndc_growth_rate, dir_growth_rate):
    """
    With an interest rate that varies over the path, the NDC benefits
    households take as given are those aggregate pension outlays count,
    for the growth rates that depend on the interest rate as well.
    """
    p = hsv_calibration()
    p.pension_system = "Notional Defined Contribution"
    p.tau_p = 0.1
    p.ndc_growth_rate = ndc_growth_rate
    p.dir_growth_rate = dir_growth_rate
    TS = p.T + p.S
    rng = np.random.default_rng(1)
    r = 0.05 + 0.03 * np.exp(-np.arange(TS) / 20)
    w = rng.uniform(0.9, 1.1, TS)
    n = rng.uniform(0.2, 0.5, (TS, p.S, p.J))
    p.replacement_rate_adjust = np.ones((TS, p.J))
    p.n_preTP = 0.9 * n[0]

    def outlays(r):
        return pensions.pension_amount(
            r[: p.T],
            w[: p.T],
            n[: p.T],
            1,
            None,
            0,
            None,
            False,
            "TPI",
            p.e,
            FACTOR,
            p,
        )

    expected = outlays(r)
    assert expected.max() > 0
    if "r" in (ndc_growth_rate, dir_growth_rate):
        # the comparison has to depend on the interest rate
        assert (outlays(r + 0.01) != expected).any()
    pension = household_stoch.pension_tpi(p, r, w, FACTOR, None, n)
    np.testing.assert_allclose(pension[: p.T], expected, rtol=1e-10)


@pytest.mark.parametrize(
    "credit,discount",
    [
        ("r", "r"),
        ("Curr GDP", "Curr GDP"),
        ("wage bill", "avg wage"),
        ("avg wage", "wage bill"),
        ("LR GDP", "r"),
    ],
)
@pytest.mark.parametrize("mortality", ["steady state", "cohort"])
@pytest.mark.parametrize("average_years", [1, 10])
def test_ndc_calendar_rates_match_aggregates(
    credit, discount, mortality, average_years
):
    """Cohorts and outlays use identical calendar rates and annuity rules."""
    p = hsv_calibration()
    p.update_specifications(
        {
            "pension_system": "Notional Defined Contribution",
            "tau_p": 0.1,
            "ndc_growth_rate": credit,
            "dir_growth_rate": discount,
            "ndc_growth_avg_years": average_years,
            "ndc_mortality": mortality,
        }
    )
    TS = p.T + p.S
    t = np.arange(TS)
    r = 0.05 + 0.03 * np.exp(-t / 20)
    w = 1.0 + 0.1 * np.exp(-t / 30)
    Y = 1.0 + 0.2 * np.exp(-t / 40)
    L = 0.4 + 0.04 * np.exp(-t / 25)
    rng = np.random.default_rng(10)
    n_eff = rng.uniform(0.2, 0.5, (TS, p.S, p.J))
    p.n_preTP = 0.9 * n_eff[0]
    p.replacement_rate_adjust[10:30] = 1.2
    rates = pensions.ndc_rates_path(r, Y, w, L, p, "TPI")
    paths = household_stoch.household_inputs_tpi(
        p,
        r,
        w,
        np.ones((TS, p.M)),
        np.tile(BQ, (TS, 1)),
        np.zeros(TS),
        np.full(TS, TR),
        FACTOR,
        p.ubi_nom_array / FACTOR,
        n_eff=n_eff,
        ndc_rates=rates,
    )
    expected = pensions.pension_amount(
        r[: p.T],
        w[: p.T],
        n_eff[: p.T],
        rates,
        None,
        0,
        None,
        False,
        "TPI",
        p.e,
        FACTOR,
        p,
    )
    np.testing.assert_allclose(paths["pension"][: p.T], expected, rtol=1e-10)
    fallback = household_stoch.pension_tpi(p, r, w, FACTOR, n_eff=n_eff)
    assert np.max(np.abs(paths["pension"][: p.T] - fallback[: p.T])) > 1e-5


def test_initial_distribution(stationary):
    """
    Households alive in period 0 have the steady state's distribution
    within their age and type, rescaled to the initial savings and moved
    onto the time path's asset grids with their means preserved.
    """
    p, sol = stationary
    ss_vars = {"dist": sol.dist, "b_grid": sol.b_grid, "z_grid": sol.z_grid}
    cond = conditional(sol.dist)
    b_sp1 = sol.cell_means(sol.b_policy)
    # the steady state's own savings and grids: unchanged
    init = household_stoch.initial_distribution_tpi(
        p, ss_vars, b_sp1, sol.b_grid
    )
    np.testing.assert_allclose(init[1:], cond[1:], atol=1e-12)
    newborn = np.zeros_like(init[0])
    newborn[:, 0, :] = p.z_dist0
    np.testing.assert_array_equal(init[0], newborn)
    # more wealth, on wider grids
    grid = sol.b_grid * 1.5
    init = household_stoch.initial_distribution_tpi(
        p, ss_vars, 1.1 * b_sp1, grid
    )
    np.testing.assert_allclose(init.sum(axis=(2, 3)), 1.0)
    means = (init * grid[None, :, :, None]).sum(axis=(2, 3))
    np.testing.assert_allclose(means[1:], 1.1 * b_sp1[:-1], rtol=1e-10)
    np.testing.assert_allclose(init.sum(axis=2), cond.sum(axis=2), atol=1e-12)
    with pytest.raises(ValueError, match="egm"):
        household_stoch.initial_distribution_tpi(
            p, {"b_grid": sol.b_grid}, b_sp1, grid
        )


def test_initial_distribution_cell_without_wealth(stationary):
    """
    Households in a cell with no wealth in the steady state hold the
    initial savings set for it, so its mean is that amount, and the
    distribution of its shocks does not change. With no initial savings
    they stay at zero.
    """
    p, sol = stationary
    cond = conditional(sol.dist)
    dist = cond.copy()
    dist[1, 0] = 0.0
    dist[1, 0, 0] = cond[1, 0].sum(axis=0)
    ss_vars = {"dist": dist, "b_grid": sol.b_grid, "z_grid": sol.z_grid}
    means = (dist * sol.b_grid[None, :, :, None]).sum(axis=(2, 3))
    b_sp1 = np.roll(means, -1, axis=0)
    b_sp1[0, 0] = 1.0
    init = household_stoch.initial_distribution_tpi(
        p, ss_vars, b_sp1, sol.b_grid
    )
    means = (init * sol.b_grid[None, :, :, None]).sum(axis=(2, 3))
    np.testing.assert_allclose(means[1:], b_sp1[:-1], rtol=1e-10)
    np.testing.assert_allclose(init[1, 0].sum(axis=0), dist[1, 0].sum(axis=0))
    b_sp1[0, 0] = 0.0
    init = household_stoch.initial_distribution_tpi(
        p, ss_vars, b_sp1, sol.b_grid
    )
    np.testing.assert_allclose(init[1, 0], dist[1, 0], atol=1e-12)


def test_initial_asset_grids(stationary):
    """
    Grids that hold initial wealth are left alone. Wealth above their
    top is rejected on those grids; initial_asset_grids stretches them
    by the steady state's sizing rule, keeping the number and proportions
    of their nodes, so that means are as requested. Grids stretched
    earlier in a solve stay so if they hold later wealth.
    """
    p, sol = stationary
    ss_vars = {"dist": sol.dist, "b_grid": sol.b_grid, "z_grid": sol.z_grid}
    cond = conditional(sol.dist)
    b_sp1 = sol.cell_means(sol.b_policy)
    np.testing.assert_array_equal(
        household_stoch.initial_asset_grids(p, ss_vars, b_sp1, sol.b_grid),
        sol.b_grid,
    )
    # the oldest households hold much more than in the steady state
    tilt = 1.0 + 7.0 * (np.arange(p.S) / (p.S - 1))[:, None] ** 3
    high = 1.5 * tilt * b_sp1
    with pytest.raises(ValueError, match="cannot hold initial wealth"):
        household_stoch.initial_distribution_tpi(p, ss_vars, high, sol.b_grid)
    grid = household_stoch.initial_asset_grids(p, ss_vars, high, sol.b_grid)
    assert grid.shape == sol.b_grid.shape
    assert (grid[:, -1] > sol.b_grid[:, -1]).all()
    np.testing.assert_allclose(
        grid / grid[:, -1:], sol.b_grid / sol.b_grid[:, -1:]
    )
    scale = (high[:-1] / sol.cell_means(sol.b_s())[1:])[:, :, None]
    massive = cond.sum(axis=3)[1:] > household_stoch.SolverOptions().mass_tol
    held = np.where(massive, scale * sol.b_grid[None], 0.0)
    np.testing.assert_allclose(
        grid[:, -1], p.b_grid_margin * held.max(axis=(0, 2))
    )
    init = household_stoch.initial_distribution_tpi(p, ss_vars, high, grid)
    means = (init * grid[None, :, :, None]).sum(axis=(2, 3))
    np.testing.assert_allclose(means[1:], high[:-1], rtol=1e-9)
    np.testing.assert_allclose(init.sum(axis=2), cond.sum(axis=2), atol=1e-12)
    # wealth that fits on grids stretched earlier does not change them
    np.testing.assert_array_equal(
        household_stoch.initial_asset_grids(p, ss_vars, high / 1.1, grid),
        grid,
    )


def test_initial_distribution_negative_wealth(stationary):
    """
    Households cannot start below the borrowing limit: initial savings
    below the bottom of the grids are rejected, not moved to it.
    """
    p, sol = stationary
    ss_vars = {"dist": sol.dist, "b_grid": sol.b_grid, "z_grid": sol.z_grid}
    b_sp1 = sol.cell_means(sol.b_policy)
    b_sp1[5, 0] = -0.5
    grid = household_stoch.initial_asset_grids(p, ss_vars, b_sp1, sol.b_grid)
    with pytest.raises(ValueError, match="borrowing limit"):
        household_stoch.initial_distribution_tpi(p, ss_vars, b_sp1, grid)


def test_initial_distribution_egm(stationary, tmp_path):
    """
    The transition path takes the initial distribution together with
    the grids it was built on.
    """
    p, sol = stationary
    p = copy.deepcopy(p)
    p.baseline_dir = str(tmp_path)
    os.makedirs(tmp_path / "SS")
    with open(tmp_path / "SS" / "SS_vars.pkl", "wb") as f:
        pickle.dump(
            {"dist": sol.dist, "b_grid": sol.b_grid, "z_grid": sol.z_grid}, f
        )
    high = 5.0 * sol.cell_means(sol.b_policy)
    init, grid = TPI.initial_distribution_egm(p, high, sol.b_grid)
    assert (grid[:, -1] > sol.b_grid[:, -1]).all()
    means = (init * grid[None, :, :, None]).sum(axis=(2, 3))
    np.testing.assert_allclose(means[1:], high[:-1], rtol=1e-9)


def test_dask_matches_serial(stationary, monkeypatch):
    """
    Cohorts solved on Dask workers give the same household block as in
    one process.
    """
    p, sol = stationary
    TS = p.T + p.S
    # a transition in the interest rate
    paths = constant_paths(p, sol, R + 0.01 * np.exp(-np.arange(TS) / 10))
    init = conditional(sol.dist)
    serial = TPI.solve_households_egm(p, paths, init, sol.b_grid, final=True)

    def no_fallback(*args, **kwargs):
        raise AssertionError("fell back to solving in this process")

    # with a client, the cohorts must be solved on the workers
    monkeypatch.setattr(household_stoch, "solve_households_tpi", no_fallback)
    cluster = LocalCluster(n_workers=2, threads_per_worker=1)
    client = Client(cluster)
    try:
        par = TPI.solve_households_egm(
            p, paths, init, sol.b_grid, client, final=True
        )
    finally:
        client.close()
        cluster.close()
    for k in household_stoch.TPI_CELL_MEANS:
        np.testing.assert_allclose(
            getattr(par, k), getattr(serial, k), atol=1e-14, err_msg=k
        )
    for k in serial.rates:
        np.testing.assert_allclose(par.rates[k], serial.rates[k], atol=1e-14)
    np.testing.assert_allclose(par.euler_savings, serial.euler_savings)
    assert par.diagnostics.n_points == serial.diagnostics.n_points
    # the transition moves away from the steady state
    assert np.abs(serial.b_sp1[0] / serial.b_sp1[-1] - 1).max() > 1e-3


def run_model(p):
    """Solve and save the steady state, then solve the time path."""
    ss = SS.run_SS(p)
    ss_dir = os.path.join(p.output_base, "SS")
    utils.mkdirs(ss_dir)
    with open(os.path.join(ss_dir, "SS_vars.pkl"), "wb") as f:
        pickle.dump(ss, f)
    return ss, TPI.run_TPI(p)


def assert_plots_use_distribution(p, tpi, p_reform=None, tpi_reform=None):
    """
    The inequality plots of time path output with the distribution of
    households show the measures saved over that distribution (which
    differ from those of the means by age and type), for each run, and
    flag a measure the output holds only for those means.
    """
    runs = [(p, tpi)] + ([(p_reform, tpi_reform)] if tpi_reform else [])
    kwargs = {
        "reform_tpi": tpi_reform,
        "reform_params": p_reform,
        "num_years_to_plot": p.T,
        "start_year": int(p.start_year),
    }
    saved_measures = [
        ("b_s", "gini", None, "gini"),
        ("b_s", "top_share", 0.1, "top_10_share"),
        ("b_s", "top_share", 0.01, "top_1_share"),
        ("c", "var_of_logs", None, "var_of_logs"),
        ("before_tax_income", "var_of_logs", None, "var_of_logs"),
    ]
    for var, measure, pctiles, name in saved_measures:
        fig = output_plots.inequality_plot(
            tpi, p, var=var, ineq_measure=measure, pctiles=pctiles, **kwargs
        )
        lines = fig.axes[0].lines
        assert len(lines) == len(runs)
        for line, (_, run) in zip(lines, runs):
            np.testing.assert_allclose(
                line.get_ydata(), run["inequality"][var][name], rtol=1e-12
            )
        assert "age-type means" not in fig.axes[0].get_ylabel()
        plt.close(fig)
    # within-type dispersion: more unequal than the means by age and type
    for run_p, run in runs:
        for var in ("c", "before_tax_income"):
            ineq = utils.Inequality(
                run[var][0], run_p.omega[0], run_p.lambdas, run_p.S, run_p.J
            )
            saved = run["inequality"][var]["var_of_logs"][0]
            assert saved > ineq.var_of_logs(), var
    with pytest.warns(UserWarning, match="means by age and type"):
        fig = output_plots.inequality_plot(tpi, p, var="c", **kwargs)
    for line, (run_p, run) in zip(fig.axes[0].lines, runs):
        gini = [
            utils.Inequality(
                run["c"][t], run_p.omega[t], run_p.lambdas, run_p.S, run_p.J
            ).gini()
            for t in range(p.T)
        ]
        np.testing.assert_allclose(line.get_ydata(), gini, rtol=1e-12)
    assert fig.axes[0].get_ylabel().endswith("(age-type means)")
    plt.close(fig)
    table = output_tables.model_fit_table(
        {"Gini coefficient, wealth": 0.8}, p, tpi
    )
    assert list(table["Moment"])[-1] == (
        "  Gini coefficient, wealth (age-type means)"
    )


def model_specs(tmp_path, baseline=True, solver="egm", nz=1, **updates):
    """The HSV test calibration, saving output under tmp_path."""
    p = hsv_calibration()
    p.baseline = baseline
    p.baseline_dir = os.path.join(tmp_path, "baseline")
    p.output_base = os.path.join(
        tmp_path, "baseline" if baseline else "reform"
    )
    p.update_specifications(updates)
    if solver == "egm":
        p = egm_specs(p, nz=nz)
    return p


@pytest.mark.parametrize(
    "pension_system",
    ["US-Style Social Security", "Notional Defined Contribution"],
)
def test_run_TPI_egm_outputs(tmp_path, monkeypatch, pension_system):
    """
    A few iterations of run_TPI with shocks give the outputs by period,
    age and type as means over the distribution, the asset grids, and
    inequality by period.
    """
    monkeypatch.setattr(TPI, "ENFORCE_SOLUTION_CHECKS", False)
    p = model_specs(
        tmp_path,
        nz=2,
        maxiter=2,
        pension_system=pension_system,
        tau_p=0.1,
        ndc_growth_rate="r",
        dir_growth_rate="r",
    )
    ss, tpi = run_model(p)
    shape = (p.T, p.S, p.J)
    for k in ("b_sp1", "b_s", "n", "c", "etr", "mtrx", "euler_savings"):
        assert tpi[k].shape == shape, k
    np.testing.assert_array_equal(tpi["b_grid"], ss["b_grid"])
    np.testing.assert_allclose(tpi["z_grid"], p.z_grid)
    for k in ("b_s", "c", "labor_income", "before_tax_income"):
        for v in tpi["inequality"][k].values():
            assert v.shape == (p.T,) and np.isfinite(v).all()
    assert_plots_use_distribution(p, tpi)
    # effective labor L is not computed from mean hours
    assert np.abs(tpi["L"] / aggr.get_L(tpi["n"], p, "TPI") - 1).max() > 1e-3
    assert np.abs(tpi["euler_savings"]).max() < 1e-3


def test_run_TPI_egm_anderson_initial_wealth(tmp_path, monkeypatch):
    """
    With the Anderson outer loop, initial wealth that targets a ratio to
    initial GDP is accelerated with the prices. Over a few iterations of
    run_TPI, the households alive in period 0 are solved from that
    wealth: the distribution each household solve starts from follows
    the initial savings set by the outer step before it, as with the
    damped update.
    """
    monkeypatch.setattr(TPI, "ENFORCE_SOLUTION_CHECKS", False)
    solve = TPI.solve_households_egm
    starts = []

    def record(p, paths, init_dist, b_grid, *args, **kwargs):
        starts.append((init_dist, b_grid))
        return solve(p, paths, init_dist, b_grid, *args, **kwargs)

    monkeypatch.setattr(TPI, "solve_households_egm", record)
    maxiter = 4
    p = model_specs(
        tmp_path,
        nz=2,
        maxiter=maxiter,
        initial_wealth_ratio=4.0,
        TPI_outer_method="anderson",
        nu=0.2,
    )
    ss, tpi = run_model(p)
    # one solve per iteration and the last pass after the loop
    assert len(starts) == maxiter + 1

    def held(start):
        init_dist, b_grid = start
        return (init_dist * b_grid[None, :, :, None]).sum(axis=(2, 3))[1:]

    # the last pass starts from the initial savings the path reports,
    # which add up to the initial wealth the outer loop ended on
    np.testing.assert_allclose(
        held(starts[-1]), tpi["b_sp1_preTP"][:-1], rtol=1e-9
    )
    B0 = aggr.get_B(tpi["b_sp1_preTP"], p, "SS", True)
    assert np.isfinite(B0) and B0 > 0
    # initial wealth starts in the steady state's proportions and moves
    # at every outer step, and households start from it in the iteration
    # that follows; the savings the path reports as held in period 0 are
    # those of the last iteration, before its outer step
    scale = held(starts[0]) / ss["b_sp1"][:-1]
    np.testing.assert_allclose(scale, scale[0, 0], rtol=1e-9)
    np.testing.assert_allclose(held(starts[-2]), tpi["b_s"][0, 1:], rtol=1e-9)
    levels = [held(start).sum() for start in starts]
    assert np.abs(np.diff(levels[:-1]) / levels[0]).min() > 1e-4
    assert np.isfinite(tpi["Y"]).all()


@pytest.fixture(scope="module")
def one_state_runs(tmp_path_factory):
    """
    Baseline and reform (CIT rate 21% to 35%) transition paths of the
    test calibration with OG-Core's solver and with the stochastic
    solver with one shock state.
    """
    out = {}
    for solver in ("root", "egm"):
        tmp = tmp_path_factory.mktemp(solver)
        for baseline, cit in ((True, 0.21), (False, 0.35)):
            p = model_specs(tmp, baseline, solver, cit_rate=[[cit]])
            out[solver, baseline] = (p,) + run_model(p)
    return out


def pct_changes(runs, solver):
    base, reform = runs[solver, True][2], runs[solver, False][2]
    return {k: 100 * (reform[k] / base[k] - 1) for k in MACRO_VARS}


@pytest.mark.local
def test_one_state_tpi_matches_default(one_state_runs):
    """
    With one shock state, the baseline transition path matches OG-Core's
    within the steady-state gap of Young's method, and the reform's
    effects (percent changes from the baseline) match within 0.01
    percentage points in every period.
    """
    base_root = one_state_runs["root", True][2]
    base_egm = one_state_runs["egm", True][2]
    for k in MACRO_VARS + ["B", "BQ", "TR"]:
        gap = np.abs(base_egm[k] / base_root[k] - 1).max()
        assert gap < 1e-3, (k, gap)
    root, egm = (
        pct_changes(one_state_runs, "root"),
        pct_changes(one_state_runs, "egm"),
    )
    for k in MACRO_VARS:
        diff = np.abs(egm[k] - root[k]).max()
        print(k, f"max |difference| = {diff:.1e} pp")
        assert diff < PP_TOL, (k, diff)


@pytest.mark.local
def test_one_state_tpi_reaches_steady_state(one_state_runs):
    """
    Baseline and reform paths satisfy the resource constraint and end at
    their steady states.
    """
    for solver in ("root", "egm"):
        for baseline in (True, False):
            p, ss, tpi = one_state_runs[solver, baseline]
            assert np.abs(tpi["resource_constraint_error"]).max() < p.RC_TPI
            for k in ("Y", "K", "r", "w"):
                assert abs(tpi[k][-1] / ss[k] - 1) < 1e-4, (solver, k)


@pytest.mark.local
def test_shocks_tpi(tmp_path, one_state_runs):
    """
    With five shock states, the baseline and reform paths converge,
    satisfy the resource constraint and end at their steady states, and
    the reform moves the economy in the same direction as with one
    state.
    """
    runs = {}
    for baseline, cit in ((True, 0.21), (False, 0.35)):
        p = model_specs(tmp_path, baseline, nz=5, cit_rate=[[cit]])
        p_, ss, tpi = (p,) + run_model(p)
        runs["egm", baseline] = (p_, ss, tpi)
        assert np.abs(tpi["resource_constraint_error"]).max() < p.RC_TPI
        for k in ("Y", "K", "r", "w"):
            assert abs(tpi[k][-1] / ss[k] - 1) < 1e-4, k
        assert tpi["inequality"]["b_s"]["gini"].min() > 0
    # standard tables and plots report the distribution of households,
    # for the baseline and the reform
    (p, ss, tpi), (p_r, ss_r, tpi_r) = runs["egm", True], runs["egm", False]
    assert_plots_use_distribution(p, tpi, p_r, tpi_r)
    table = output_tables.gini_table(ss, p, ss_r, p_r, var_list=["b_sp1"])
    assert table["Measured Over"][0] == "Households"
    np.testing.assert_allclose(
        [table["Baseline"][0], table["Reform"][0]],
        [x["inequality"]["b_sp1"]["gini"] for x in (ss, ss_r)],
        rtol=1e-12,
    )
    shocks = pct_changes(runs, "egm")
    one = pct_changes(one_state_runs, "egm")
    for k in MACRO_VARS:
        assert (np.sign(shocks[k][:10]) == np.sign(one[k][:10])).all(), k


@pytest.mark.local
@pytest.mark.parametrize(
    "pension_system,earn_cap",
    [
        ("Defined Benefits", False),
        ("Notional Defined Contribution", False),
        ("Defined Benefits", True),
        ("Notional Defined Contribution", True),
        ("Hybrid DB-NDC", False),
    ],
)
def test_defined_benefits_tpi(tmp_path, pension_system, earn_cap):
    """
    With pensions that depend on each cohort's earnings history, the
    one-state transition path matches OG-Core's, including NDC rates
    that vary with the interest rate along the path, the cap on the
    labor income that earns a benefit, and the hybrid system's earnings
    bands. (With one shock state, a cohort's mean earnings are each
    household's, so the cutoffs apply as in OG-Core.)
    """
    updates = {
        "pension_system": pension_system,
        "pension_earn_cap": earn_cap,
        "alpha_db": [[0.01]],
        "tau_p": 0.1,
        "ndc_growth_rate": "r",
        "dir_growth_rate": "r",
        "mindist_SS": 1e-9,  # the production tolerance
        **EQ_EARN_CAPS,
    }
    _, root = run_model(
        model_specs(tmp_path / "root", solver="root", **updates)
    )
    p = model_specs(tmp_path / "egm", **updates)
    ss, egm = run_model(p)
    assert egm["agg_pension_outlays"].min() > 0
    for k in MACRO_VARS + ["agg_pension_outlays"]:
        gap = np.abs(egm[k] / root[k] - 1).max()
        assert gap < 1e-3, (k, gap)
    if (pension_system, earn_cap) in BANDED_SYSTEMS:
        # the cutoffs bind for some working households and not for
        # others, and remove several times the share of labor income
        # that the comparison above tolerates
        retire = int(p.retire[-1, -1])
        earnings = (ss["w"] * ss["n"] * p.e[-1])[:retire]
        for cut in pensions.pension_earn_caps(p):
            assert earnings.min() < cut.min() <= cut.max() < earnings.max()
            below = np.minimum(earnings, cut.max()).mean() / earnings.mean()
            assert 1 - below > 5e-3


@pytest.mark.local
def test_cohort_payroll_tax_tpi(tmp_path):
    """
    With a payroll tax rate that a pension regime raises for the
    cohorts young enough when it begins (so the rate varies by age
    along the path), the one-state transition path matches OG-Core's.
    """
    p0 = hsv_calibration()
    updates = {
        "tau_payroll": [[0.05]],
        "pension_regimes": [
            {
                "year": p0.start_year + 5,
                "max_age_at_start": 40,
                "tau_payroll": list(np.linspace(0.08, 0.10, p0.J)),
            }
        ],
        "mindist_SS": 1e-9,  # the production tolerance
    }
    _, root = run_model(
        model_specs(tmp_path / "root", solver="root", **updates)
    )
    p = model_specs(tmp_path / "egm", **updates)
    _, egm = run_model(p)
    # the rate differs by age in some periods of the path
    assert tax._tau_payroll_by_age(p)[1]
    assert egm["payroll_tax_revenue"].min() > 0
    for k in MACRO_VARS + ["payroll_tax_revenue"]:
        gap = np.abs(egm[k] / root[k] - 1).max()
        assert gap < 1e-3, (k, gap)


@pytest.mark.local
@pytest.mark.parametrize("outer_method", ["picard", "anderson"])
def test_initial_wealth_ratio_stretches_grids(tmp_path, outer_method):
    """
    With an initial wealth ratio that is solved for along the path and
    grids sized closely to the steady state, the grids are stretched
    during the solve, and the path reaches the ratio and the steady
    state with the wealth households hold matching aggregates, with the
    damped outer loop and with the Anderson outer loop, which accelerates
    initial wealth with the prices.
    """
    ratio = 4.0
    p = model_specs(
        tmp_path,
        nz=3,
        b_grid_margin=1.1,
        initial_wealth_ratio=ratio,
        TPI_outer_method=outer_method,
    )
    ss, tpi = run_model(p)
    assert (tpi["b_grid"][:, -1] > ss["b_grid"][:, -1]).all()
    np.testing.assert_allclose(tpi["B"][0] / tpi["Y"][0], ratio, rtol=1e-3)
    held = tpi["b_s"][0, 1:]
    np.testing.assert_allclose(held, tpi["b_sp1_preTP"][:-1], rtol=1e-3)
    assert abs(tpi["r"][p.T - 1] / ss["r"] - 1) < 1e-3
