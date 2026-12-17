import os
import json
import tempfile
import pytest
import numpy as np
from ogcore.parameters import Specifications, revision_warnings_errors

# get path to puf if puf.csv in ogcore/ directory
CUR_PATH = os.path.abspath(os.path.dirname(__file__))

JSON_REVISION_FILE = """{
    "revision": {
        "frisch": 0.3
    }
}"""


@pytest.fixture(scope="module")
def revision_file():
    f = tempfile.NamedTemporaryFile(mode="a", delete=False)
    f.write(JSON_REVISION_FILE)
    f.close()
    # Must close and then yield for Windows platform
    yield f
    os.remove(f.name)


def test_create_specs_object():
    specs = Specifications()
    assert specs


def test_compute_default_params():
    specs = Specifications()
    specs.alpha_G = np.ones((10, 1))
    specs.compute_default_params()
    assert specs.alpha_G[10] == 1


def test_initial_wealth_parameters_default_to_none():
    """
    The optional initial wealth parameters are None unless set, round-trip
    through update_specifications, and a supplied distribution must be
    S x J and sum to one.
    """
    specs = Specifications()
    assert specs.initial_wealth_ratio is None
    assert specs.initial_hhwealth_dist is None
    specs.update_specifications({"initial_wealth_ratio": 3.0})
    assert specs.initial_wealth_ratio == 3.0
    specs.update_specifications({"initial_wealth_ratio": None})
    assert specs.initial_wealth_ratio is None
    dist = np.ones((specs.S, specs.J)) / (specs.S * specs.J)
    specs.update_specifications({"initial_hhwealth_dist": dist.tolist()})
    assert specs.initial_hhwealth_dist.shape == (specs.S, specs.J)
    assert np.isclose(specs.initial_hhwealth_dist.sum(), 1.0)
    specs.update_specifications({"initial_hhwealth_dist": None})
    assert specs.initial_hhwealth_dist is None
    with pytest.raises(ValueError, match="sum to one"):
        specs.update_specifications(
            {"initial_hhwealth_dist": (2 * dist).tolist()}
        )
    with pytest.raises(ValueError, match="shape"):
        specs.update_specifications(
            {"initial_hhwealth_dist": dist[:-1, :].tolist()}
        )


def test_alpha_FA_extended_over_time_path():
    # alpha_FA is a GDP-share fiscal parameter that may vary over the time
    # path, so it should be extrapolated to length T+S with the last value
    # carried forward (like alpha_G/alpha_T/alpha_I).  A multi-element path
    # previously stayed short and broke the TPI fiscal calculations when
    # broadcast against Y[:T].
    specs = Specifications()
    specs.alpha_FA = np.array([0.01, 0.02, 0.03])
    specs.compute_default_params()
    assert specs.alpha_FA.shape[0] == specs.T + specs.S
    assert specs.alpha_FA[0] == 0.01
    assert specs.alpha_FA[2] == 0.03
    # periods beyond the entered path take the last value entered
    assert specs.alpha_FA[specs.T] == 0.03
    assert specs.alpha_FA[-1] == 0.03


def test_tau_payroll_extended_over_T_and_J():
    # tau_payroll may vary over the time path and across lifetime income
    # groups, so it should be extrapolated from a scalar, a vector of
    # length J, or a (partial) time path. It is stored by period, age,
    # and group, (T+S) x S x J, with the same rate at every age unless
    # a pension regime sets it by birth cohort.
    specs = Specifications()
    shape = (specs.T + specs.S, specs.S, specs.J)
    assert specs.tau_payroll.shape == shape
    assert np.all(specs.tau_payroll == 0.0)
    # single value applies to all groups and periods
    specs.update_specifications({"tau_payroll": [[0.1]]})
    assert specs.tau_payroll.shape == shape
    assert np.allclose(specs.tau_payroll, 0.1)
    # one value per income group, constant over time
    by_J = [[0.01 * (j + 1) for j in range(specs.J)]]
    specs.update_specifications({"tau_payroll": by_J})
    assert specs.tau_payroll.shape == shape
    assert np.allclose(specs.tau_payroll[0], by_J[0])
    assert np.allclose(specs.tau_payroll[-1], by_J[0])
    # time path common across groups, last value carried forward
    specs.update_specifications({"tau_payroll": [[0.1], [0.2], [0.3]]})
    assert specs.tau_payroll.shape == shape
    assert np.allclose(specs.tau_payroll[:3, 0, 0], [0.1, 0.2, 0.3])
    assert np.allclose(specs.tau_payroll[3:], 0.3)
    assert np.allclose(specs.tau_payroll[1], 0.2)


def test_tau_payroll_pension_regime_grandfathers_older_workers():
    """
    A pension regime sets tau_payroll by birth cohort: the cohorts it
    covers pay the new rate from the regime's year on, older cohorts
    keep the base path, and the rate may differ by income group.
    """
    p = Specifications()
    new = np.linspace(0.15, 0.2, p.J)
    p.update_specifications(
        {
            "tau_payroll": [[0.1], [0.11]],
            "pension_regimes": [
                {
                    "year": p.start_year + 5,
                    "max_age_at_start": 30,
                    "tau_payroll": list(new),
                }
            ],
        }
    )
    tau = p.tau_payroll
    assert tau.shape == (p.T + p.S, p.S, p.J)
    E = p.starting_age
    # before the regime's year everyone pays the base path
    assert np.all(tau[0] == 0.1) and np.all(tau[1:5] == 0.11)
    # in the regime's year, those aged 30 or younger pay the new rates
    # and older workers the base rate
    s_cut = 30 - E
    assert np.allclose(tau[5, : s_cut + 1], new)
    assert np.all(tau[5, s_cut + 1 :] == 0.11)
    # the cohort aged 31 that year keeps the base rate for life, the
    # cohort aged 30 keeps the new one
    old = np.diagonal(tau[:, :, 0], offset=s_cut + 1 - 5)
    assert np.all(old[1:] == 0.11)
    young = np.diagonal(tau[:, :, 0], offset=s_cut - 5)
    assert np.all(young[:5] <= 0.11) and np.all(young[5:] == new[0])
    # in the steady state every cohort is covered
    assert np.allclose(tau[-1], new)
    # dropping the regime restores the base path at every age
    p.update_specifications({"pension_regimes": []})
    assert np.all(p.tau_payroll[1:] == 0.11)


def test_TxJ_params_collapse_when_J_changes():
    # A previously extrapolated T+S x J array that is uniform across J
    # should be re-extrapolated to the new J when J is changed, rather
    # than raising an error, so the T x J parameters need not be
    # re-specified when changing J (the T x S x J demographic and
    # ability parameters still must be).
    specs = Specifications()
    specs.update_specifications({"tau_payroll": [[0.1]]})
    assert specs.tau_payroll.shape[2] == 7
    rho_vec = np.zeros((1, 20))
    rho_vec[0, -1] = 1.0
    new_J_params = {
        "T": 30,
        "S": 20,
        "J": 2,
        "chi_n": np.ones(2),
        "e": np.ones((20, 2)),
        "eta": (np.ones((20, 2)) / (20 * 2)),
        "lambdas": [0.6, 0.4],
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
    specs.update_specifications(new_J_params)
    for item in [
        "tau_payroll",
        "labor_income_tax_noncompliance_rate",
        "capital_income_tax_noncompliance_rate",
        "replacement_rate_adjust",
        "income_tax_filer",
        "wealth_tax_filer",
    ]:
        shape = (specs.T + specs.S, 2)
        if item == "tau_payroll":
            # also by age
            shape = (specs.T + specs.S, specs.S, 2)
        assert getattr(specs, item).shape == shape, item
    assert np.allclose(specs.tau_payroll, 0.1)


rho_array = np.zeros((4, 3, 7))
rho_array[:, -1, :] = 1.0
param_updates1 = {
    "T": 4,
    "S": 3,
    "rho": rho_array.tolist(),
    "e": np.ones((3, 7)),
    "ubi_nom_017": 1000,
    "ubi_nom_1864": 1200,
    "ubi_nom_65p": 400,
    "ubi_growthadj": True,
}
expected1 = np.ones((7, 3, 7)) * 2180
param_updates2 = {
    "T": 4,
    "S": 3,
    "rho": rho_array.tolist(),
    "e": np.ones((3, 7)),
    "ubi_nom_017": 1000,
    "ubi_nom_1864": 1200,
    "ubi_nom_max": 2000,
    "ubi_nom_65p": 400,
    "ubi_growthadj": True,
}
expected2 = np.ones((7, 3, 7)) * 2000
param_updates3 = {
    "T": 4,
    "S": 3,
    "rho": rho_array.tolist(),
    "e": np.ones((3, 7)),
    "ubi_nom_017": 1000,
    "ubi_nom_1864": 1200,
    "ubi_nom_65p": 400,
    "ubi_growthadj": False,
    "g_y_annual": 0.03,
}
expected3 = np.array(
    [
        [[2180], [2180.0], [2180.0]],
        [[656.9250257], [656.9250257], [656.9250257]],
        [[197.9589401], [197.9589401], [197.9589401]],
        [[59.65329442], [59.65329442], [59.65329442]],
        [[17.97602843], [17.97602843], [17.97602843]],
        [[17.97602843], [17.97602843], [17.97602843]],
        [[17.97602843], [17.97602843], [17.97602843]],
    ]
)


@pytest.mark.parametrize(
    "param_updates, expected",
    [
        (param_updates1, expected1),
        (param_updates2, expected2),
        (param_updates3, expected3),
    ],
    ids=["UBI growth adj", "UBI hit max", "UBI no growth adj"],
)
def test_get_ubi_nom_objs(param_updates, expected):
    spec = Specifications()
    spec.update_specifications(param_updates)
    assert np.allclose(spec.ubi_nom_array, expected)


def test_update_specifications_with_dict():
    spec = Specifications()
    new_spec_dict = {
        "frisch": 0.3,
    }
    spec.update_specifications(new_spec_dict)
    assert spec.frisch == 0.3
    assert len(spec.errors) == 0


def test_update_specification_with_json():
    spec = Specifications()
    new_spec_json = """
        {
            "frisch": 0.3
        }
    """
    spec.update_specifications(new_spec_json)
    assert spec.frisch == 0.3
    assert len(spec.errors) == 0


def test_implement_reform():
    specs = Specifications()
    new_specs = {"tG1": 30, "T": 80, "frisch": 0.3, "tax_func_type": "DEP"}

    specs.update_specifications(new_specs)
    assert specs.frisch == 0.3
    assert specs.tG1 == 30
    assert specs.T == 80
    assert specs.tax_func_type == "DEP"
    assert len(specs.errors) == 0
    # assert len(specs.warnings) == 0


def test_implement_bad_reform1():
    specs = Specifications()
    # tG1 has an upper bound at T / 2
    new_specs = {
        "tG1": 50,
        "T": 80,
    }

    specs.update_specifications(new_specs, raise_errors=False)

    assert len(specs.errors) == 0


def test_implement_bad_reform2():
    specs = Specifications()
    # tG1 has an upper bound at T / 2
    new_specs = {"T": 80, "tax_func_type": "not_a_functional_form"}

    specs.update_specifications(new_specs, raise_errors=False)

    assert len(specs.errors) > 0
    assert specs.errors["tax_func_type"][0] == (
        'tax_func_type "not_a_functional_form" must be in list of '
        + "choices DEP, DEP_totalinc, GS, HSV, linear, mono, mono2D."
    )


def test_implement_bad_reform3():
    specs = Specifications()
    with pytest.raises(ValueError):
        specs.update_specifications(None, raise_errors=False)


def test_revision_warnings_errors():
    user_mods = {"frisch": 0.41}

    ew = revision_warnings_errors(user_mods)
    assert len(ew["errors"]) == 0
    assert len(ew["warnings"]) == 0

    user_mods = {"frisch": 0.1}

    bad_ew = revision_warnings_errors(user_mods)
    assert len(bad_ew["errors"]) > 0
    assert len(bad_ew["warnings"]) == 0


def test_conditional_validator():
    specs = Specifications()
    new_specs = {"budget_balance": True, "baseline_spending": True}
    specs.update_specifications(new_specs, raise_errors=False)
    assert len(specs.errors) > 0


def test_expand_taxfunc_params():
    specs = Specifications()
    new_specs = {"etr_params": [[[0.35]]]}
    specs.update_specifications(new_specs)
    assert len(specs.etr_params) == specs.T + specs.S
    assert len(specs.etr_params[0]) == specs.S
    assert specs.etr_params[0][0][0] == 0.35


def test_J_dimensioned_length_guard():
    """beta_annual / chi_b must have 1 or J values; see issue #1146.

    Wrong-length vectors used to flow through silently: a short one crashed
    much later (IndexError deep in the SS solve) and a long one was silently
    truncated to the first J entries.
    """
    # one value broadcasts to all J groups
    specs = Specifications()
    specs.update_specifications({"beta_annual": [0.95], "chi_b": [50.0]})
    assert specs.beta.shape == (specs.J,)
    assert specs.chi_b.shape == (specs.J,)
    assert np.allclose(specs.chi_b, 50.0)

    # a uniform vector of the wrong length is reshaped losslessly
    specs2 = Specifications()
    specs2.update_specifications({"beta_annual": [0.96, 0.96, 0.96]})
    assert specs2.beta.shape == (specs2.J,)

    # a non-uniform vector of the wrong length raises immediately
    specs3 = Specifications()
    with pytest.raises(ValueError, match="beta_annual"):
        specs3.update_specifications({"beta_annual": [0.94, 0.95, 0.96]})


def test_retire_is_a_period_by_age_array():
    """
    retire is a (T + S) x S array of the retirement period for the
    household of age s in period t. With no pension regimes every entry
    is the base retirement age. retirement_age itself is a single value;
    a uniform list collapses and a year-varying list is an error that
    points at pension_regimes.
    """
    p = Specifications()
    assert p.retire.shape == (p.T + p.S, p.S)
    assert p.retire.dtype.kind == "i"
    assert np.all(p.retire == 44)  # age 65 with starting_age 20
    assert p.retirement_age.shape == (1,)
    assert p.pension_regimes == []

    p.update_specifications({"retirement_age": [67, 67]})
    assert p.retirement_age.shape == (1,)
    assert np.all(p.retire == 46)

    with pytest.raises(ValueError, match="pension_regimes"):
        Specifications().update_specifications({"retirement_age": [65, 67]})


def test_pension_regime_calendar_only():
    """A regime with no cohort cutoff applies to everyone from its year."""
    p = Specifications()
    p.update_specifications(
        {"pension_regimes": [{"year": 2030, "retirement_age": 60}]}
    )
    t_switch = 2030 - p.start_year
    assert np.all(p.retire[:t_switch, :] == 44)
    assert np.all(p.retire[t_switch:, :] == 39)


def test_pension_regime_grandfathered():
    """
    A regime with max_age_at_start applies only to households at or
    below that age in its start year, in that year and every later one,
    so each cohort keeps one retirement age down its diagonal.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_regimes": [
                {"year": 2030, "max_age_at_start": 54, "retirement_age": 67}
            ]
        }
    )
    base, raised = 44, 46
    E = p.starting_age
    # before 2030 nothing changes
    assert np.all(p.retire[: 2030 - p.start_year, :] == base)
    # in 2030 ages up to 54 move, 55 and over stay
    t = 2030 - p.start_year
    assert np.all(p.retire[t, : 54 - E + 1] == raised)
    assert np.all(p.retire[t, 55 - E :] == base)
    # in 2045 the cutoff cohort is 69
    t = 2045 - p.start_year
    assert np.all(p.retire[t, : 69 - E + 1] == raised)
    assert np.all(p.retire[t, 70 - E :] == base)
    # the steady state is in the new regime
    assert np.all(p.retire[-1, :] == raised)
    # cohort diagonals: aged 40 in 2030 (35 in 2025) switches in 2030,
    # aged 60 in 2030 never does, born in 2032 always has the new age
    forty = np.diagonal(p.retire, offset=35 - E)
    assert np.all(forty[:5] == base) and np.all(forty[5:] == raised)
    sixty = np.diagonal(p.retire, offset=55 - E)
    assert np.all(sixty == base)
    born_2032 = np.diagonal(p.retire[7 : 7 + p.S, :])
    assert np.all(born_2032 == raised)


def test_pension_regime_birth_year_form():
    """
    A regime dated before start_year with max_age_at_start 0 is a
    birth-year cutoff: year 1980 covers everyone born in 1980 or later.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_regimes": [
                {"year": 1980, "max_age_at_start": 0, "retirement_age": 67}
            ]
        }
    )
    E = p.starting_age
    # in 2025 those born in 1980 are 45
    assert np.all(p.retire[0, : 45 - E + 1] == 46)
    assert np.all(p.retire[0, 46 - E :] == 44)


def test_pension_regimes_apply_in_list_order():
    """
    Later regimes overwrite earlier ones where both apply, so a phased
    schedule lists the narrower (younger) cutoffs last.
    """
    schedule = [
        {"year": 2030, "max_age_at_start": 54, "retirement_age": 67},
        {"year": 2030, "max_age_at_start": 44, "retirement_age": 68},
    ]
    p = Specifications()
    p.update_specifications({"pension_regimes": schedule})
    E = p.starting_age
    t = 2030 - p.start_year
    assert p.retire[t, 44 - E] == 47
    assert p.retire[t, 45 - E] == 46
    assert p.retire[t, 55 - E] == 44

    reversed_schedule = list(reversed(schedule))
    q = Specifications()
    q.update_specifications({"pension_regimes": reversed_schedule})
    # the 67 regime now comes last and covers the under-45s too
    assert q.retire[t, 44 - E] == 46
    assert q.retire[t, 45 - E] == 46


def test_pension_regime_with_fewer_periods_than_years():
    """
    With S = 40 each model period spans two years, so the calendar
    year of period t is start_year + 2t and ages run 20, 22, ...
    """
    with open(os.path.join(CUR_PATH, "testing_params.json")) as f:
        small = json.load(f)
    p = Specifications()
    small["pension_regimes"] = [
        {"year": 2030, "max_age_at_start": 54, "retirement_age": 67}
    ]
    p.update_specifications(small)
    assert p.S == 40
    assert p.retire.shape == (p.T + p.S, p.S)
    base = int(np.round((65 - p.starting_age) * 40 / 80.0) - 1)
    raised = int(np.round((67 - p.starting_age) * 40 / 80.0) - 1)
    assert raised > base
    # 2029 (t = 2) is before the regime, 2031 (t = 3) is after
    assert np.all(p.retire[2, :] == base)
    # at t = 3, age 20 + 2s, age in 2030 = 20 + 2s - 6 + 5 <= 54 means
    # s <= 17
    assert np.all(p.retire[3, :18] == raised)
    assert np.all(p.retire[3, 18:] == base)


@pytest.mark.parametrize(
    "regimes,match",
    [
        ("not a list", "list of dicts"),
        ([{"year": 2030, "retirement_age": 67, "foo": 1}], "unknown keys"),
        ([{"retirement_age": 67}], "missing the required 'year'"),
        ([{"year": 2030.5, "retirement_age": 67}], "integer calendar year"),
        ([{"year": 9999, "retirement_age": 67}], "after the end"),
        ([{"year": 2030}], "sets none of the pension parameters"),
        ([{"year": 2030, "retirement_age": [67]}], "single number"),
        ([{"year": 2030, "retirement_age": 120}], "above the maximum"),
        (
            [{"year": 2030, "max_age_at_start": -1, "retirement_age": 67}],
            "max_age_at_start",
        ),
        (
            # everyone at or below 70 in 2030 includes households already
            # retired at 65, whose benefits would stop
            [{"year": 2030, "max_age_at_start": 70, "retirement_age": 67}],
            "after it has retired",
        ),
        (
            # a cutoff so late that the final period still has cohorts
            # on the old age
            [{"year": 2423, "max_age_at_start": 54, "retirement_age": 67}],
            "spans more than one pension regime",
        ),
        ([{"year": 2030, "retirement_age": 101}], "above the maximum"),
        ([{"year": 2030, "retirement_age": 18}], "inside the working life"),
    ],
    ids=[
        "not a list",
        "unknown key",
        "missing year",
        "non-integer year",
        "year past path",
        "no parameters",
        "list value",
        "out of range",
        "negative age",
        "raises age of retirees",
        "steady state split",
        "above validator max",
        "retire before working life",
    ],
)
def test_pension_regimes_validation(regimes, match):
    p = Specifications()
    with pytest.raises(ValueError, match=match):
        p.update_specifications({"pension_regimes": regimes})


def test_pension_regimes_lowering_age_for_retirees_is_allowed():
    """
    Lowering the retirement age for everyone, including households
    already retired, withdraws no benefits and is accepted.
    """
    p = Specifications()
    p.update_specifications(
        {"pension_regimes": [{"year": 2030, "retirement_age": 62}]}
    )
    assert np.all(p.retire[-1, :] == 41)


def test_pension_regimes_from_json_string_and_dict_left_intact():
    """
    pension_regimes can arrive in a JSON string, and a revision dict is
    not modified by update_specifications.
    """
    revision = {
        "pension_regimes": [{"year": 2030, "retirement_age": 60}],
        "frisch": 0.5,
    }
    p = Specifications()
    p.update_specifications(json.dumps(revision))
    assert np.all(p.retire[-1, :] == 39)
    assert p.frisch == 0.5

    q = Specifications()
    q.update_specifications(revision)
    assert "pension_regimes" in revision
    assert np.all(q.retire[-1, :] == 39)


def test_pension_regimes_expand_db_and_ndc_parameters():
    """
    The DB and NDC parameters are expanded to arrays by period and age
    (and lifetime income group for alpha_db), and a grandfathered regime
    changes them only for the cohorts it covers. The regime sets some
    parameters and leaves the others at their base values.
    """
    p = Specifications()
    p.update_specifications(
        {
            "alpha_db": [[0.02]],
            "tau_p": 0.1,
            "pension_regimes": [
                {
                    "year": 2030,
                    "max_age_at_start": 54,
                    "alpha_db": 0.015,
                    "avg_earn_num_years": 45,
                    "tau_p": 0.12,
                    "k_ret": 0.4,
                }
            ],
        }
    )
    n_rows = p.T + p.S
    for name in ["avg_earn_num_years", "yr_contrib", "k_ret", "indR"]:
        assert np.asarray(getattr(p, name)).shape == (n_rows, p.S), name
    assert p.alpha_db.shape == (n_rows, p.S, p.J)
    # tau_p is also by lifetime income group; the regime sets one rate
    # for every group
    assert p.tau_p.shape == (n_rows, p.S, p.J)
    assert np.all(p.tau_p == p.tau_p[:, :, :1])
    assert p.retire.shape == (n_rows, p.S)
    # the regime covers the same cells for every parameter it sets, so
    # one mask describes them all; it is False before 2030 and True in
    # the steady state
    covered = p.tau_p[:, :, 0] == 0.12
    assert not covered[: 2030 - p.start_year].any()
    assert covered[-1].all()
    assert np.array_equal(p.alpha_db[:, :, 0] == 0.015, covered)
    assert np.array_equal(p.avg_earn_num_years == 45, covered)
    assert np.array_equal(p.k_ret == 0.4, covered)
    assert np.all(p.tau_p[~covered] == 0.1)
    assert np.all(p.alpha_db[~covered] == 0.02)
    assert np.all(p.avg_earn_num_years[~covered] == 35)
    # untouched parameters keep their base values everywhere
    assert np.all(p.yr_contrib == 40)
    assert np.all(p.indR == 0.0)
    assert np.all(p.retire == 44)
    # the cutoff in 2030 is age 54: cohorts aged 40 in 2030 switch that
    # year and never switch back, cohorts aged 60 never switch
    E = p.starting_age
    tau_p_0 = p.tau_p[:, :, 0]
    forty = np.diagonal(tau_p_0, offset=35 - E)
    assert np.all(forty[:5] == 0.1) and np.all(forty[5:] == 0.12)
    assert np.all(np.diagonal(tau_p_0, offset=55 - E) == 0.1)
    # a second update that does not mention the regimes rebuilds the
    # same arrays from the base values rather than layering on the
    # expanded ones
    p.update_specifications({"frisch": 0.5})
    assert np.array_equal(p.tau_p[:, :, 0] == 0.12, covered)
    assert np.all(p.tau_p[~covered] == 0.1)
    # and dropping the regimes restores the base values
    p.update_specifications({"pension_regimes": []})
    assert np.all(p.tau_p == 0.1) and np.all(p.alpha_db == 0.02)


def test_pension_regime_earn_cap_factors():
    """
    db_earn_cap_factor and dc_earn_cap_factor are expanded to arrays by
    period and age. The base value keeps its indexing (a single value
    is value / e^{g_y t}, a list is used as given), a regime's single
    value is indexed like a single base value, and a grandfathered
    regime changes the cap only for the cohorts it covers. Under the
    hybrid system a regime that puts the DB cap above the DC cap
    raises.
    """
    p = Specifications()
    p.update_specifications(
        {
            "dc_earn_cap_factor": [2.0, 2.0],
            "pension_regimes": [
                {
                    "year": 2030,
                    "max_age_at_start": 54,
                    "db_earn_cap_factor": 0.5,
                    "dc_earn_cap_factor": 1.5,
                }
            ],
        }
    )
    n_rows = p.T + p.S
    t_idx = np.arange(n_rows)[:, np.newaxis] * np.ones((1, p.S))
    index = np.exp(-p.g_y * t_idx)
    for name in ("db_earn_cap_factor", "dc_earn_cap_factor"):
        assert getattr(p, name).shape == (n_rows, p.S), name
    covered = np.isclose(p.db_earn_cap_factor, 0.5 * index)
    assert not covered[: 2030 - p.start_year].any()
    assert covered[-1].all()
    # the base: a single value indexed, a list held as entered
    assert np.allclose(p.db_earn_cap_factor[~covered], index[~covered])
    assert np.allclose(p.dc_earn_cap_factor[~covered], 2.0)
    # the regime's value is indexed, for the same cells
    assert np.allclose(p.dc_earn_cap_factor[covered], 1.5 * index[covered])
    # grandfathering: aged 40 in 2030 switches that year, aged 60 never
    E = p.starting_age
    forty = np.diagonal(covered, offset=35 - E)
    assert not forty[:5].any() and forty[5:].all()
    assert not np.diagonal(covered, offset=55 - E).any()
    # a regime value must be a single number
    with pytest.raises(ValueError, match="single number"):
        Specifications().update_specifications(
            {
                "pension_regimes": [
                    {"year": 2030, "db_earn_cap_factor": [0.5, 0.6]}
                ]
            }
        )
    # under the hybrid, a DB cap above the DC cap in any cell raises
    with pytest.raises(ValueError, match="at every age"):
        Specifications().update_specifications(
            {
                "pension_system": "Hybrid DB-NDC",
                "pension_regimes": [
                    {
                        "year": 2030,
                        "max_age_at_start": 54,
                        "db_earn_cap_factor": 3.0,
                    }
                ],
            }
        )


def test_pension_regime_alpha_db_by_group_and_year_of_payment():
    """
    alpha_db keeps its base form, a path by calendar year of payment and
    lifetime income group, and a regime overrides it by cohort with a
    single number or one value per group.
    """
    p = Specifications()
    J = p.J
    base_rows = [[0.02] * J, [0.02] * J, [0.04] * J]
    reform_vals = [0.01 + 0.001 * jj for jj in range(J)]
    p.update_specifications(
        {
            "alpha_db": base_rows,
            "pension_regimes": [
                {
                    "year": 2030,
                    "max_age_at_start": 54,
                    "alpha_db": reform_vals,
                }
            ],
        }
    )
    assert p.alpha_db.shape == (p.T + p.S, p.S, J)
    # year-of-payment base: the same at every age in a period
    assert np.all(p.alpha_db[0] == 0.02)
    assert np.all(p.alpha_db[1] == 0.02)
    assert np.all(p.alpha_db[2] == 0.04)
    assert np.all(p.alpha_db[4] == 0.04)  # extrapolated
    # from 2030 the covered cohorts get the regime's values by group
    # and the older cohorts keep the base path
    t = 2030 - p.start_year
    E = p.starting_age
    assert np.allclose(p.alpha_db[t, : 54 - E + 1], reform_vals)
    assert np.all(p.alpha_db[t, 55 - E :] == 0.04)
    assert np.allclose(p.alpha_db[-1], reform_vals)


def test_pension_regime_calendar_only_for_db_parameters():
    """
    With no max_age_at_start a regime applies to everyone from its
    start year, current retirees included, so the arrays change by
    row rather than by cohort.
    """
    p = Specifications()
    p.update_specifications(
        {
            "pension_regimes": [
                {"year": 2030, "alpha_db": 0.05, "yr_contrib": 30}
            ]
        }
    )
    t = 2030 - p.start_year
    assert np.all(p.alpha_db[:t] == 0.0) and np.all(p.alpha_db[t:] == 0.05)
    assert np.all(p.yr_contrib[:t] == 40) and np.all(p.yr_contrib[t:] == 30)


@pytest.mark.parametrize(
    "regimes,match",
    [
        ([{"year": 2030, "tau_p": 1.5}], "above the maximum"),
        ([{"year": 2030, "alpha_db": [0.01, 0.02]}], "list of J"),
        ([{"year": 2030, "alpha_db": "high"}], "list of J"),
        ([{"year": 2030, "avg_earn_num_years": [30]}], "single number"),
        ([{"year": 2030, "k_ret": -0.1}], "below the minimum"),
        (
            [{"year": 2423, "max_age_at_start": 54, "tau_p": 0.2}],
            "single value of tau_p",
        ),
    ],
    ids=[
        "tau_p above max",
        "alpha_db wrong length",
        "alpha_db not numeric",
        "list for scalar parameter",
        "k_ret below min",
        "steady state split on tau_p",
    ],
)
def test_pension_regimes_validation_db_ndc(regimes, match):
    p = Specifications()
    with pytest.raises(ValueError, match=match):
        p.update_specifications({"pension_regimes": regimes})


IO_M2 = {
    "M": 2,
    "I": 2,
    "alpha_c": [0.5, 0.5],
    "gamma": [0.3, 0.35],
    "epsilon": [1.0, 1.0],
    "Z": [[1.0, 1.0]],
    "gamma_g": [0.0, 0.0],
    "cit_rate": [[0.21, 0.21]],
}


def test_io_matrix_consumption_rows_only():
    """
    An io_matrix with only the I consumption rows is used as before, and
    government consumption and infrastructure investment are bought from
    industry M.
    """
    p = Specifications()
    assert p.io_matrix.shape == (1, 1)
    assert np.array_equal(p.io_matrix_g, [1.0])
    assert np.array_equal(p.io_matrix_Ig, [1.0])
    assert not p.G_from_industries
    p.update_specifications(dict(IO_M2, io_matrix=[[0.5, 0.5], [0.2, 0.8]]))
    assert np.array_equal(p.io_matrix, [[0.5, 0.5], [0.2, 0.8]])
    assert np.array_equal(p.io_matrix_g, [0.0, 1.0])
    assert np.array_equal(p.io_matrix_Ig, [0.0, 1.0])
    assert not p.G_from_industries


def test_io_matrix_government_rows():
    """
    With I + 2 rows, row I is government consumption and row I + 1 is
    infrastructure investment; io_matrix keeps the I consumption rows.
    The split survives a later update that does not touch io_matrix, and
    goes back to industry M when the rows are dropped.
    """
    p = Specifications()
    io = [[0.5, 0.5], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]]
    p.update_specifications(dict(IO_M2, io_matrix=io))
    assert np.array_equal(p.io_matrix, [[0.5, 0.5], [0.2, 0.8]])
    assert np.array_equal(p.io_matrix_g, [0.7, 0.3])
    assert np.array_equal(p.io_matrix_Ig, [0.1, 0.9])
    assert p.G_from_industries
    p.update_specifications({"frisch": 0.5})
    assert np.array_equal(p.io_matrix, [[0.5, 0.5], [0.2, 0.8]])
    assert np.array_equal(p.io_matrix_g, [0.7, 0.3])
    p.update_specifications({"io_matrix": io[:2]})
    assert np.array_equal(p.io_matrix_g, [0.0, 1.0])
    assert not p.G_from_industries
    # infrastructure from other industries alone does not make G a
    # solver unknown
    p.update_specifications({"io_matrix": io[:2] + [[0.0, 1.0], [0.1, 0.9]]})
    assert not p.G_from_industries
    assert np.array_equal(p.io_matrix_Ig, [0.1, 0.9])


@pytest.mark.parametrize(
    "io,match",
    [
        ([[0.5, 0.5], [0.2, 0.8], [0.7, 0.3]], "I rows"),
        ([[1.0], [1.0]], "M=2 columns"),
        ([[0.5, 0.6], [0.2, 0.8]], "sum to 1"),
    ],
    ids=["I + 1 rows", "wrong columns", "row sum"],
)
def test_io_matrix_warnings(io, match):
    """
    A matrix of the wrong shape, or with rows that do not sum to one, is
    accepted with a warning (a revision may set M or I before the
    matching matrix); one of the wrong shape leaves government spending
    on industry M.
    """
    p = Specifications()
    with pytest.warns(UserWarning, match=match):
        p.update_specifications(dict(IO_M2, io_matrix=io))
    assert np.array_equal(p.io_matrix_g, [0.0, 1.0])
    assert np.array_equal(p.io_matrix_Ig, [0.0, 1.0])


def test_io_matrix_capital_row():
    """
    An io_matrix with I + 3 rows gives the industry shares of the
    private capital good in its last row, and the capital good is the
    numeraire only when industries other than M make capital goods.
    """
    p = Specifications()
    io = [[0.5, 0.5], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9], [0.4, 0.6]]
    p.update_specifications(dict(IO_M2, io_matrix=io))
    assert np.array_equal(p.io_matrix_K, [0.4, 0.6])
    assert p.K_from_industries
    p.update_specifications({"io_matrix": io[:4]})
    assert np.array_equal(p.io_matrix_K, [0.0, 1.0])
    assert not p.K_from_industries


def test_trade_by_industry_parameters():
    """
    Foreign trade by industry is off by default and with one industry;
    import shares or exports from industries other than M turn it on, as
    do fixed exports, which are extended over time like other paths.
    """
    p = Specifications()
    assert not p.trade_by_industry
    assert np.array_equal(p.import_shares, np.zeros(4))
    assert np.array_equal(p.export_shares, [1.0])
    p.update_specifications(dict(IO_M2))
    assert not p.trade_by_industry
    assert np.array_equal(p.export_shares, [0.0, 1.0])
    p.update_specifications({"import_shares": [0.1, 0.0, 0.0, 0.2]})
    assert p.trade_by_industry
    p.update_specifications(
        {"import_shares": [0.0] * 4, "export_shares": [0.3, 0.7]}
    )
    assert p.trade_by_industry
    p.update_specifications({"export_shares": [0.0, 1.0]})
    assert not p.trade_by_industry
    p.update_specifications({"fixed_exports": [[0.02, 0.0]]})
    assert p.trade_by_industry
    assert p.fixed_exports.shape == (p.T + p.S, 2)
    assert np.allclose(p.fixed_exports[-1], [0.02, 0.0])


def test_trade_by_industry_parameter_warnings():
    """
    Export shares of the wrong length or that do not sum to one are
    flagged, and ones that sum to zero rejected; import shares need one
    entry per final-demand category, and are flagged with one industry.
    """
    p = Specifications()
    p.update_specifications(dict(IO_M2))
    with pytest.warns(UserWarning, match="M=2 entries"):
        p.update_specifications({"export_shares": [0.2, 0.3, 0.5]})
    assert np.array_equal(p.export_shares, [0.0, 1.0])
    with pytest.warns(UserWarning, match="sum to 1"):
        p.update_specifications({"export_shares": [0.2, 0.3]})
    with pytest.raises(ValueError, match="import_shares"):
        p.update_specifications({"import_shares": [0.1, 0.1]})
    # one share for each consumption good, then the other three
    p.update_specifications({"import_shares": [0.3, 0.1, 0.0, 0.0, 0.2]})
    assert np.allclose(p.import_shares_c, [0.3, 0.1])
    assert np.allclose(p.import_shares_fd, [0.0, 0.0, 0.2])
    assert p.trade_by_industry
    p = Specifications()
    with pytest.raises(ValueError, match="no composition"):
        p.update_specifications(dict(IO_M2, export_shares=[0.0, 0.0]))
    p = Specifications()
    with pytest.warns(UserWarning, match="import_shares is used only"):
        p.update_specifications({"import_shares": [0.1, 0.0, 0.0, 0.0]})
    assert not p.trade_by_industry
