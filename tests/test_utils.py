import pytest
from ogcore import utils
from ogcore.utils import Inequality
import pandas as pd
import numpy as np
import tempfile
import os
import pickle
from ogcore.parameters import Specifications

TOL = 1e-5
CUR_PATH = os.path.abspath(os.path.dirname(__file__))


def test_makedirs(tmp_path):
    """
    Test of utils.makedirs() function
    """
    utils.mkdirs(tmp_path)

    assert os.path.exists(tmp_path)


@pytest.mark.parametrize(
    "simul,data,expected",
    [
        (
            np.array([110, 23.4, -5.0]),
            np.array([100, 44.4, 6.0]),
            np.array([0.1, 0.47297297297297297, 1.8333333333333333]),
        ),
        (1, 0, 1),
    ],
    ids=["non-zeros", "w/ zero"],
)
def test_pct_diff_func(simul, data, expected):
    """
    Test of utils.pct_diff_func(), which returns the absolute value of
    the percentage difference between to arrays or scalars
    """
    pct_diff = utils.pct_diff_func(simul, data)

    assert np.allclose(expected, pct_diff)


def test_convex_combo():
    """
    Test of utils.convex_combo() function
    """
    expected = np.array([16.0, 1.5])
    nu = 0.4
    var1 = np.array([10.0, 1.5])
    var2 = np.array([20.0, 1.5])

    combo = utils.convex_combo(var1, var2, nu)

    assert np.allclose(expected, combo)


def test_pickle_file_compare():
    """
    Test of utils.pickle_file_compare() function
    """
    fname = os.path.join(
        CUR_PATH, "test_io_data", "SS_solver_outputs_baseline.pkl"
    )
    comparison = utils.pickle_file_compare(fname, fname)
    assert comparison


a = np.array([1.0, 1.0])
b = np.ones(2)
a0b0 = np.zeros(4)


@pytest.mark.parametrize(
    "a,b,relative",
    [(a, b, False), (a, b, True), (a0b0, a0b0, False)],
    ids=["not relative", "relative", "less than epsilon"],
)
def test_comp_array(a, b, relative):
    """
    Test of utils.comp_array() function
    """
    name = "Test arrays"
    exceptions = {"Test arrays": 1e-6}
    tol = 1e-5
    comparison = utils.comp_array(
        name, a, b, tol, [], exceptions=exceptions, relative=relative
    )

    assert comparison


a1 = np.array([1.0, 1.0])
b1 = np.zeros(2)
a2 = np.array([1.0, 1.0, 1.0])
b2 = np.ones(2)


@pytest.mark.parametrize(
    "a,b", [(a1, b1), (a2, b2)], ids=["distance fail", "shape not the same"]
)
def test_comp_array_failures(a, b):
    """
    Test of failures of utils.comp_array() function
    """
    name = "Test arrays"
    tol = 1e-5
    comparison = utils.comp_array(name, a, b, tol, [])

    assert not comparison


a = 1.0
b = 1.0
a0b0 = 0.0


@pytest.mark.parametrize(
    "a,b,relative",
    [(a, b, False), (a, b, True), (a0b0, a0b0, False)],
    ids=["not relative", "relative", "less than epsilon"],
)
def test_comp_scalar(a, b, relative):
    """
    Test of utils.comp_scalar() function
    """
    name = "Test arrays"
    exceptions = {"Test arrays": 1e-6}
    tol = 1e-5
    comparison = utils.comp_scalar(
        name, a, b, tol, [], exceptions=exceptions, relative=relative
    )

    assert comparison


def test_comp_scalar_failures():
    """
    Test of failures of utils.comp_scalar() function
    """
    name = "Test arrays"
    tol = 1e-5
    a = 1.0
    b = 2.0
    comparison = utils.comp_scalar(name, a, b, tol, [])

    assert not comparison


a1 = {"key1": 1.0, "key2": 1.0}
b1 = {"key1": 1.0, "key2": 1.0}
a2 = {"key1": np.ones(2), "key2": np.ones(2)}
b2 = {"key1": np.ones(2), "key2": np.ones(2)}
a3 = {"key1": 1.0, "key2": 1.0}
b3 = {"key1": 1.0, "key2": np.array([1.0])}


@pytest.mark.parametrize(
    "a,b",
    [(a1, b1), (a2, b2), (a3, b3)],
    ids=["scalar", "array", "mix of scalar and array"],
)
def test_dict_compare(a, b):
    """
    Test of utils.dict_compare() function
    """
    name1 = "Dictionary 1"
    name2 = "Dictionary 2"
    tol = 1e-5
    comparison = utils.dict_compare(name1, a, name2, b, tol, verbose=True)

    assert comparison


a1 = {"key1": 1.0, "key2": 1.0}
b1 = {"key1": 0.0, "key2": 1.0}
a2 = {"key1": 1.0, "key2": 1.0, "key3": 1.0}
b2 = {"key1": 0.0, "key2": 1.0}
a3 = {"key1": 0.0, "key2": 1.0}
b3 = {"key1": 1.0, "key2": 1.0, "key3": 1.0}
a4 = {"key1": 1.0, "key22": 1.0}
b4 = {"key1": 1.0, "key2": 1.0}
a5 = {"key1": [1.0, 1.0], "key2": [1.0, 1.0]}
b5 = {"key1": 0.0, "key2": 1.0}


@pytest.mark.parametrize(
    "a,b",
    [(a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5)],
    ids=[
        "unequal",
        "shape not the same - left longer",
        "shape not the same - right longer",
        "same size, but keys differ",
        "raise type error",
    ],
)
def test_dict_compare_failures(a, b):
    """
    Test of failures of utils.comp_array() function
    """
    name1 = "Dictionary 1"
    name2 = "Dictionary 2"
    tol = 1e-5
    comparison = utils.dict_compare(name1, a, name2, b, tol, verbose=True)

    assert not comparison


def test_rate_conversion():
    """
    Test of utils.rate_conversion
    """
    expected_rate = 0.3
    annual_rate = 0.3
    start_age = 20
    end_age = 80
    s = 60
    test_rate = utils.rate_conversion(annual_rate, start_age, end_age, s)
    assert np.allclose(expected_rate, test_rate)


# Parameter values to use for inequality tests
J = 2
S = 10
dist = np.array(
    [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 1, 1, 2, 3, 4, 5, 6, 7, 20]]
)
pop_weights = np.ones(S) / S
ability_weights = np.array([0.5, 0.5])


def test_create_ineq_object():
    """
    Test that Inequality class and be created
    """
    ineq = Inequality(dist, pop_weights, ability_weights, S, J)
    assert ineq


def test_gini():
    """
    Test of Gini coefficient calculation
    """
    ineq = Inequality(dist, pop_weights, ability_weights, S, J)
    gini = ineq.gini()
    assert np.allclose(gini, 0.41190476190476133)


def test_var_of_logs():
    """
    Test of variance of logs calculation
    """
    ineq = Inequality(dist, pop_weights, ability_weights, S, J)
    var_log = ineq.var_of_logs()
    assert np.allclose(var_log, 0.7187890928713506)


def test_ratio_pct1_pct2():
    """
    Test of percentile ratio calculation
    """
    ineq = Inequality(dist, pop_weights, ability_weights, S, J)
    ratio = ineq.ratio_pct1_pct2(0.9, 0.1)
    assert np.allclose(ratio, 9)


def test_pct():
    ineq = Inequality(dist, pop_weights, ability_weights, S, J)
    pct_value = ineq.pct(0.90)
    assert np.allclose(pct_value, 9.0)


def test_top_share():
    """
    Test of top share calculation
    """
    ineq = Inequality(dist, pop_weights, ability_weights, S, J)
    # the richest 5% of the population is the one point holding 20 of
    # the total of 105
    top_share = ineq.top_share(0.05)
    assert np.allclose(top_share, 20 / 105)
    # the richest 10% also holds the point with 10
    assert np.allclose(ineq.top_share(0.1), 30 / 105)


def weighted_points(values, weights):
    """Inequality object for points with the given population weights."""
    values = np.asarray(values, dtype=float).reshape(-1, 1)
    weights = np.asarray(weights, dtype=float).reshape(-1, 1)
    return Inequality(values, weights, None, values.size, 1)


def test_top_share_exact_cutoff():
    """
    When the cutoff falls between two points, the top group holds
    exactly the points above it: if 90% hold one unit each and 10% hold
    two, the richest 10% hold 2/11 of the total.
    """
    ineq = weighted_points([1, 2], [0.9, 0.1])
    assert np.allclose(ineq.top_share(0.1), 2 / 11)
    ineq = weighted_points([1, 2, 3, 6], [0.25, 0.25, 0.25, 0.25])
    assert np.allclose(ineq.top_share(0.25), 6 / 12)
    assert np.allclose(ineq.top_share(0.5), 9 / 12)
    assert np.allclose(ineq.top_share(0.75), 11 / 12)


def test_top_share_partial_cutoff():
    """
    A point that straddles the cutoff contributes only the part of its
    population needed to fill the top group.
    """
    ineq = weighted_points([1, 2], [0.9, 0.1])
    # half of the richest point
    assert np.allclose(ineq.top_share(0.05), 1 / 11)
    # the richest point and 10 points of population holding one unit
    assert np.allclose(ineq.top_share(0.2), (0.1 * 2 + 0.1 * 1) / 1.1)
    # a share inside the only point above a cutoff of mass
    ineq = weighted_points([0, 4, 10], [0.5, 0.3, 0.2])
    assert np.allclose(ineq.top_share(0.3), (0.2 * 10 + 0.1 * 4) / 3.2)


def test_top_share_ties():
    """Points with equal values can be counted in any order."""
    ineq = weighted_points([1, 5, 5, 5, 1], [0.3, 0.1, 0.1, 0.1, 0.4])
    total = 0.7 * 1 + 0.3 * 5
    assert np.allclose(ineq.top_share(0.2), 0.2 * 5 / total)
    assert np.allclose(ineq.top_share(0.3), 0.3 * 5 / total)
    assert np.allclose(ineq.top_share(0.5), (0.3 * 5 + 0.2 * 1) / total)


@pytest.mark.parametrize("pctile", [0.01, 0.05, 0.1, 0.25, 0.5, 0.9])
def test_top_share_invariant_to_splitting_points(pctile):
    """
    Splitting the population at one value across several points leaves
    top shares unchanged, and weights need not sum to one.
    """
    values = np.array([0.0, 1.0, 2.5, 4.0, 30.0])
    weights = np.array([0.2, 0.35, 0.25, 0.15, 0.05])
    expected = weighted_points(values, weights).top_share(pctile)
    split = weighted_points(
        np.repeat(values, 3),
        (weights[:, None] * np.array([0.5, 0.3, 0.2])).ravel(),
    )
    assert np.allclose(split.top_share(pctile), expected)
    scaled = weighted_points(values, 7.0 * weights)
    assert np.allclose(scaled.top_share(pctile), expected)


def test_top_share_matches_lorenz_curve():
    """
    The top share is one minus the Lorenz curve, linear between the
    points of the distribution, at the cutoff.
    """
    rng = np.random.default_rng(0)
    values = np.sort(rng.lognormal(size=50))
    weights = rng.uniform(0.5, 1.5, size=50)
    weights /= weights.sum()
    ineq = weighted_points(values, weights)
    population = np.concatenate(([0.0], np.cumsum(weights)))
    lorenz = np.concatenate(([0.0], np.cumsum(values * weights)))
    lorenz /= lorenz[-1]
    for pctile in (0.01, 0.1, 0.37, 0.8):
        expected = 1 - np.interp(1 - pctile, population, lorenz)
        assert np.allclose(ineq.top_share(pctile), expected)


def test_to_timepath_shape():
    """
    Test of function that converts vector to time path conformable array
    """
    in_array = np.ones(40)
    test_array = utils.to_timepath_shape(in_array)
    assert test_array.shape == (40, 1, 1)


p = Specifications()
p.T = 40
p.S = 3
p.J = 1
x1 = np.ones((p.S, p.J)) * 0.4
xT = np.ones((p.S, p.J)) * 5.0
expected1 = np.tile(
    np.array(
        [
            0.4,
            0.51794872,
            0.63589744,
            0.75384615,
            0.87179487,
            0.98974359,
            1.10769231,
            1.22564103,
            1.34358974,
            1.46153846,
            1.57948718,
            1.6974359,
            1.81538462,
            1.93333333,
            2.05128205,
            2.16923077,
            2.28717949,
            2.40512821,
            2.52307692,
            2.64102564,
            2.75897436,
            2.87692308,
            2.99487179,
            3.11282051,
            3.23076923,
            3.34871795,
            3.46666667,
            3.58461538,
            3.7025641,
            3.82051282,
            3.93846154,
            4.05641026,
            4.17435897,
            4.29230769,
            4.41025641,
            4.52820513,
            4.64615385,
            4.76410256,
            4.88205128,
            5.0,
            5.0,
            5.0,
            5.0,
        ]
    ).reshape(p.T + p.S, 1, 1),
    (1, p.S, p.J),
)
expected2 = np.tile(
    np.array(
        [
            0.4,
            0.63287311,
            0.85969757,
            1.08047337,
            1.29520053,
            1.50387903,
            1.70650888,
            1.90309007,
            2.09362262,
            2.27810651,
            2.45654175,
            2.62892834,
            2.79526627,
            2.95555556,
            3.10979619,
            3.25798817,
            3.40013149,
            3.53622617,
            3.66627219,
            3.79026956,
            3.90821828,
            4.02011834,
            4.12596976,
            4.22577252,
            4.31952663,
            4.40723208,
            4.48888889,
            4.56449704,
            4.63405654,
            4.69756739,
            4.75502959,
            4.80644313,
            4.85180802,
            4.89112426,
            4.92439185,
            4.95161078,
            4.97278107,
            4.9879027,
            4.99697567,
            5.0,
            5.0,
            5.0,
            5.0,
        ]
    ).reshape(p.T + p.S, 1, 1),
    (1, p.S, p.J),
)
expected3 = np.tile(
    np.array(
        [
            0.4,
            2.72911392,
            3.49243697,
            3.87169811,
            4.09849246,
            4.24937238,
            4.35698925,
            4.43761755,
            4.50027855,
            4.55037594,
            4.59134396,
            4.62546973,
            4.65433526,
            4.67906977,
            4.70050083,
            4.71924883,
            4.73578792,
            4.75048679,
            4.76363636,
            4.77546934,
            4.78617402,
            4.79590444,
            4.80478781,
            4.81293014,
            4.82042042,
            4.82733397,
            4.83373494,
            4.83967828,
            4.84521139,
            4.85037531,
            4.85520581,
            4.85973417,
            4.86398787,
            4.86799117,
            4.87176555,
            4.87533009,
            4.87870183,
            4.88189598,
            4.88492623,
            4.88780488,
            5.0,
            5.0,
            5.0,
        ]
    ).reshape(p.T + p.S, 1, 1),
    (1, p.S, p.J),
)
expected4 = np.ones((p.T + p.S, p.S, p.J)) * xT


@pytest.mark.parametrize(
    "x1,xT,p,shape,expected",
    [
        (x1, xT, p, "linear", expected1),
        (x1, xT, p, "quadratic", expected2),
        (x1, xT, p, "ratio", expected3),
        (xT, xT, p, "linear", expected4),
        (xT, xT, p, "quadratic", expected4),
        (xT, xT, p, "ratio", expected4),
    ],
    ids=[
        "linear",
        "quadratic",
        "ratio",
        "linear - trivial",
        "quadratic - trivial",
        "ratio- trivial",
    ],
)
def test_get_initial_path(x1, xT, p, shape, expected):
    """
    Test of utils.get_inital_path function
    """
    test_path = utils.get_initial_path(x1, xT, p, shape)
    assert np.allclose(test_path, expected)


@pytest.mark.parametrize(
    "filename",
    [("SS_solver_outputs_baseline.pkl"), ("tax_dict_for_tests.pkl")],
    ids=["Python 2 pickle file", "Python 3 pickle file"],
)
def test_safe_read_pickle(filename):
    """
    Test of utils.safe_read_pickle() function
    """
    fname = os.path.join(CUR_PATH, "test_io_data", filename)
    utils.safe_read_pickle(fname)

    assert True


@pytest.mark.parametrize(
    "method,has_key",
    [("SS", True), ("SS", False), ("TPI", True), ("TPI", False)],
    ids=[
        "SS, saved",
        "SS, reconstructed",
        "TPI, saved",
        "TPI, reconstructed",
    ],
)
def test_get_baseline_foreign_aid(method, has_key):
    """
    Test of utils.get_baseline_foreign_aid() function
    """
    p = Specifications()
    p.update_specifications({"alpha_FA": [0.02]})
    if method == "SS":
        Y = 1.5
        expected = 0.02 * Y if not has_key else 0.123
    else:
        Y = np.linspace(1.0, 2.0, p.T)
        expected = 0.02 * Y if not has_key else np.ones(p.T) * 0.123
    baseline_vars = {"Y": Y}
    if has_key:
        baseline_vars["foreign_aid"] = expected
        test_val = utils.get_baseline_foreign_aid(baseline_vars, p, method)
    else:
        with pytest.warns(UserWarning, match="foreign aid"):
            test_val = utils.get_baseline_foreign_aid(baseline_vars, p, method)

    assert np.allclose(test_val, expected)


@pytest.fixture
def picklefile1():
    x = {"a": 1}
    pfile = tempfile.NamedTemporaryFile(mode="a", delete=False)
    with open(pfile.name, "wb") as f:
        pickle.dump(x, f)
    pfile.close()
    # must close and then yield for Windows platform
    yield pfile
    os.remove(pfile.name)


@pytest.fixture
def picklefile2():
    y = {"a": 1, "b": 2}

    pfile = tempfile.NamedTemporaryFile(mode="a", delete=False)
    with open(pfile.name, "wb") as f:
        pickle.dump(y, f)
    pfile.close()
    # must close and then yield for Windows platform
    yield pfile
    os.remove(pfile.name)


@pytest.fixture
def picklefile3():
    x = {"a": np.array([100.0, 200.0, 300.0]), "b": 2}
    pfile = tempfile.NamedTemporaryFile(mode="a", delete=False)
    with open(pfile.name, "wb") as f:
        pickle.dump(x, f)
    pfile.close()
    # must close and then yield for Windows platform
    yield pfile
    os.remove(pfile.name)


@pytest.fixture
def picklefile4():
    x = {"a": np.array([100.0, 200.0, 300.1]), "b": 2}
    pfile = tempfile.NamedTemporaryFile(mode="a", delete=False)
    with open(pfile.name, "wb") as f:
        pickle.dump(x, f)
    pfile.close()
    # must close and then yield for Windows platform
    yield pfile
    os.remove(pfile.name)


def test_compare_pickle_file_bad(picklefile1, picklefile2):
    assert not utils.pickle_file_compare(picklefile1.name, picklefile2.name)


def test_compare_pickle_file_bad2(picklefile3, picklefile4):
    assert not utils.pickle_file_compare(picklefile3.name, picklefile4.name)


def test_compare_pickle_file_relative(picklefile3, picklefile4):
    assert utils.pickle_file_compare(
        picklefile3.name, picklefile4.name, relative=True
    )


def test_compare_pickle_file_basic(picklefile1):
    assert utils.pickle_file_compare(picklefile1.name, picklefile1.name)


def test_compare_dict_basic():
    from ogcore.utils import dict_compare

    lhs = {"a": 1, "b": 2}
    rhs = {"c": 4, "b": 2}
    assert not dict_compare("lhs.pkle", lhs, "rhs.pkle", rhs, tol=TOL)


def test_compare_dict_more_lhs():
    lhs = {"a": 1, "b": 2, "c": 3}
    rhs = {"c": 4, "b": 2}
    assert not utils.dict_compare("lhs.pkle", lhs, "rhs.pkle", rhs, tol=TOL)


def test_compare_dict_diff_ndarrays():
    lhs = {"a": np.array([1, 2, 3]), "b": 2}
    rhs = {"a": np.array([1, 3]), "b": 2}
    assert not utils.dict_compare("lhs.pkle", lhs, "rhs.pkle", rhs, tol=TOL)


def test_compare_dict_diff_ndarrays2():
    lhs = {"a": np.array([1.0, 2.0, 3.0]), "b": 2}
    rhs = {"a": np.array([1.0, 2.0, 3.1]), "b": 2}
    assert not utils.dict_compare("lhs.pkle", lhs, "rhs.pkle", rhs, tol=TOL)


def test_comp_array_relative():
    x = np.array([100.0, 200.0, 300.0])
    y = np.array([100.01, 200.02, 300.03])
    unequal = []
    assert not utils.comp_array("test", y, x, 1e-3, unequal)
    assert utils.comp_array("test", y, x, 1e-3, unequal, relative=True)


def test_comp_array_relative_exception():
    x = np.array([100.0, 200.0, 300.0])
    y = np.array([100.01, 200.02, 300.03])
    unequal = []
    exc = {"var": 1e-3}
    assert utils.comp_array(
        "var", y, x, 1e-5, unequal, exceptions=exc, relative=True
    )


def test_comp_scalar_relative():
    x = 100
    y = 100.01
    unequal = []
    assert not utils.comp_scalar("test", y, x, 1e-3, unequal)
    assert utils.comp_scalar("test", y, x, 1e-3, unequal, relative=True)


def test_comp_scalar_relative_exception():
    x = 100
    y = 100.01
    unequal = []
    exc = {"var": 1e-3}
    assert utils.comp_scalar(
        "var", y, x, 1e-5, unequal, exceptions=exc, relative=True
    )


def test_compare_dict_diff_ndarrays_relative():
    lhs = {"a": np.array([100.0, 200.0, 300.0]), "b": 2}
    rhs = {"a": np.array([100.0, 200.0, 300.1]), "b": 2}
    assert utils.dict_compare(
        "lhs.pkle", lhs, "rhs.pkle", rhs, tol=1e-3, relative=True
    )


def test_print_progress():
    """
    Test print_progress() function for complete and incomplete status
    """
    assert utils.print_progress(1, 5) == "Incomplete"
    assert utils.print_progress(5, 5) == "Complete"
    assert utils.print_progress(0, 5) == "Incomplete"


def test_fetch_files_from_web():
    """
    Test fetch_files_from_web() that it returns a list of local
    directory paths that is the same length as the input list of URLs
    """
    zipfilename1 = (
        "https://www.federalreserve.gov/econres/" + "files/scfp2016s.zip"
    )
    zipfilename2 = (
        "https://www.federalreserve.gov/econres/" + "files/scfp2013s.zip"
    )
    url_list = [zipfilename1, zipfilename2]
    paths_list = utils.fetch_files_from_web(url_list)
    assert len(paths_list) == len(url_list)


def test_not_connected():
    """
    Test that not_connected function works
    """
    # Default values should return False, i.e., connected
    assert not utils.not_connected()


def test_not_connected_true():
    """
    Test that not_connected function works
    """
    # Default values should return True, i.e., not connected
    assert utils.not_connected("http://10.255.255.1")


dict1 = {"var1": [1, 2, 3, 4, 5], "var2": [2, 4, 6, 8, 10]}
df1 = pd.DataFrame.from_dict(dict1)
test_data = [(df1, "tex", 0), (df1, "json", 2), (df1, "html", 3)]


@pytest.mark.parametrize(
    "df,output_type,precision", test_data, ids=["tex", "json", "html"]
)
def test_save_return_table(df, output_type, precision):
    test_str = utils.save_return_table(df, output_type, None, precision)
    assert isinstance(test_str, str)


path1 = "output.tex"
path2 = "output.csv"
path3 = "output.json"
path4 = "output.xlsx"
# # writetoafile(file.strpath)  # or use str(file)
# assert file.read() == 'Hello\n'
test_data = [
    (df1, "tex", path1),
    (df1, "csv", path2),
    (df1, "json", path3),
    (df1, "excel", path4),
]


@pytest.mark.parametrize(
    "df,output_type,path", test_data, ids=["tex", "csv", "json", "excel"]
)
def test_save_return_table_write(tmpdir, df, output_type, path):
    """
    Test of the utils.save_return_table function for case when write to
    disk
    """
    newpath = os.path.join(tmpdir, path)
    utils.save_return_table(df, output_type, path=newpath)
    filehandle = open(newpath)
    try:
        assert filehandle.read() is not None
    except UnicodeDecodeError:
        from openpyxl import load_workbook

        wb = load_workbook(filename=newpath)


def test_avg_by_bin():
    """
    Test of the utils.avg_by_bin function
    """
    # Simulate some data
    np.random.seed(10)
    N = 100
    xlo = 0.001
    xhi = 2 * np.pi
    x = np.arange(xlo, xhi, step=(xhi - xlo) / N)
    y0 = np.sin(x) + np.log(x)
    y = y0 + np.random.randn(N) * 0.5
    weights = np.ones(N)

    x_binned, y_binned, weights_binned = utils.avg_by_bin(
        x, y, weights=weights
    )
    x_expected = np.array(
        [
            0.28369834,
            0.91191687,
            1.5401354,
            2.16835393,
            2.79657246,
            3.42479099,
            4.05300952,
            4.68122805,
            5.30944658,
            5.93766512,
        ]
    )
    y_expected = np.array(
        [
            -1.59153872,
            0.75418082,
            1.58652565,
            1.63032804,
            1.27174446,
            1.17049742,
            0.53239289,
            0.63974983,
            0.75635262,
            1.47998768,
        ]
    )
    weights_expected = np.array(
        [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    )

    assert np.allclose(x_binned, x_expected)
    assert np.allclose(y_binned, y_expected)
    assert np.allclose(weights_binned, weights_expected)


test_data = [
    (np.array([[2.3]]), (4, 3), np.ones((4, 3)) * 2.3),
    (np.array([[2.3, 2.3, 2.3]]), (4, 3), np.ones((4, 3)) * 2.3),
    (np.array([[2.3], [2.3], [2.3]]), (4, 3), np.ones((4, 3)) * 2.3),
    (np.array([2.3, 2.3]), (4,), np.ones(4) * 2.3),
    (
        np.array([[2.3, 2.3], [2.3, 2.3], [2.3, 2.3]]),
        (4, 3, 2),
        np.ones((4, 3, 2)) * 2.3,
    ),
    # (np.array([[2.3, 2.3, 2.3], [2.3, 2.3, 2.3]]), (4, 3, 2),
    #  np.ones((4, 3, 2)) * 2.3), use this one to test assert error
]


@pytest.mark.parametrize(
    "param_in,dims,expected",
    test_data,
    ids=["2D, scalar in", "2D, 1D in", "2D in", "1D out", "3D out"],
)
def test_extrapolate_array(param_in, dims, expected):
    """
    Test of the utils.extrapolate_array function
    """
    test_value = utils.extrapolate_array(param_in, dims=dims)

    assert np.allclose(test_value, expected)


T_L = 20
S_L = 4
list1 = [[[3]]] * (T_L + 10)
list2 = [[[3]]] * (T_L - 6)
list3 = [[[3]] * (S_L + 2)]
list4 = [[[3]] * (S_L - 2)]
list5 = np.ones((18, 2, 3))
test_data = [
    (list1, (T_L, S_L, 1)),
    (list2, (T_L, S_L, 1)),
    (list3, (T_L, S_L, 1)),
    (list4, (T_L, S_L, 1)),
    (list5, (T_L, S_L, 3)),
]


@pytest.mark.parametrize(
    "list_in,dims",
    test_data,
    ids=[" > T + S", "<T", ">S", "<S", "Numpy array"],
)
def test_extrapolate_nested_list(list_in, dims):
    """
    Test of the utils.extrapolate_nested_list function
    """

    test_value = utils.extrapolate_nested_list(list_in, dims=dims)

    min_S = dims[1]
    max_S = dims[1]
    min_p = dims[2]
    max_p = dims[2]
    for t in range(len(test_value)):
        min_S = min(min_S, len(test_value[t]))
        max_S = max(max_S, len(test_value[t]))
        for s in range(len(test_value[t])):
            min_p = min(len(test_value[t][s]), min_p)
            max_p = max(len(test_value[t][s]), max_p)

    assert len(test_value) == dims[0] + dims[1]
    assert len(test_value[0]) == dims[1]
    assert len(test_value[0][0]) == dims[2]
    assert min_S == dims[1]
    assert max_S == dims[1]
    assert min_p == dims[2]
    assert max_p == dims[2]


arr1 = np.array([1.0, 2.0, 2.0, 3.0])
expected_array1 = np.tile(arr1.reshape(1, 4), (20, 1))
expected_array2 = expected_array1.copy()
expected_array2[0, :] = np.array([1.0, 2.0, 3.0, 4.0])
expected_array3 = expected_array2.copy()
expected_array3[1, :] = np.array([1.0, 2.0, 3.0, 4.0])
expected_array3[2, :] = np.array([1.0, 2.0, 2.5, 3.5])
expected_array3[3, :] = np.array([1.0, 2.0, 2.0, 3.0])
expected_array4 = expected_array3.copy()
expected_array4[2, :] = np.array([1.0, 2.0, 2.75, 3.75])
expected_array4[3:, :] = np.array([1.0, 2.0, 2.5, 3.5])
expected_array5 = np.tile(
    np.array([1.0, 2.0, 3.0, 4.0]).reshape(1, 4), (20, 1)
)
expected_array6 = expected_array3.copy()
expected_array6[2, :] = np.array([1.0, 2.0, 2.125, 3.125])
expected_array6[3:, :] = np.array([1.0, 2.0, 1.25, 2.25])


@pytest.mark.parametrize(
    "start_period,end_period,total_effect,expected",
    [
        (0, 0, 1, expected_array1),
        (1, 1, 1, expected_array2),
        (1, 3, 1, expected_array3),
        (1, 3, 0.5, expected_array4),
        (1, 3, 0.0, expected_array5),
        (1, 3, 1.75, expected_array6),
    ],
    ids=[
        "Immediate start and phase in",
        "Start one period in, immediate phase in",
        "Start one period in, phase in over two periods",
        "Start one period in, phase in over two periods, partial period"
        " effect",
        "0 effect",
        "Start one period in, phase in over two periods, partial period"
        " effect > 1",
    ],
)
def test_shift_bio_clock(start_period, end_period, total_effect, expected):
    """
    Test of utils.shift_bio_clock
    """
    # create variation over age
    param_S = np.array([1, 2, 3, 4])
    # tile this over time dim
    param_in = np.tile(param_S.reshape(1, 4), (20, 1))
    param_shift = utils.shift_bio_clock(
        param_in,
        initial_effect_period=start_period,
        final_effect_period=end_period,
        total_effect=total_effect,
        min_age_effect_felt=2,
    )
    assert np.allclose(param_shift, expected)


p1 = Specifications()
expected_pct_change1 = {
    "K": np.ones(p1.T) * 0.2,
    "Y": np.ones(p1.T) * 0.2,
    "C": np.ones(p1.T) * 0.2,
    "L": np.ones(p1.T) * 0.1,
    "r": np.ones(p1.T) * 0.2,
    "w": np.ones(p1.T) * 0.08333333333333333,
}
p1.g_n = np.ones(p1.T + p1.S) * 0.015
p1.g_y = 0.03
p2 = Specifications()
p2.g_n = np.ones(p2.T + p2.S) * 0.01
p2.g_y = 0.04
g_y_discount = np.exp(np.arange(p2.T) * (p2.g_y - p1.g_y))
pop_growth1 = np.ones(p1.T)
pop_growth1[1:] = np.cumprod(1 + p1.g_n[: p1.T - 1])
pop_growth2 = np.ones(p2.T)
pop_growth2[1:] = np.cumprod(1 + p2.g_n[: p2.T - 1])
g_n_discount = pop_growth2 / pop_growth1
expected_pct_change2 = {
    "K": (np.ones(p2.T) * (1.2 * g_y_discount * g_n_discount)) - 1,
    "Y": (np.ones(p2.T) * (1.2 * g_y_discount * g_n_discount)) - 1,
    "C": (np.ones(p2.T) * (1.2 * g_y_discount * g_n_discount)) - 1,
    "L": (np.ones(p2.T) * (1.1 * g_n_discount)) - 1,
    "r": np.ones(p2.T) * 1.2 - 1,
    "w": (np.ones(p2.T) * (1.08333333333333333 * g_y_discount)) - 1,
}


@pytest.mark.parametrize(
    "p1,p2,expected",
    [
        (p1, p1, expected_pct_change1),
        (p1, p2, expected_pct_change2),
    ],
    ids=[
        "Same growth rates",
        "Different growth rates",
    ],
)
def test_unstationarize_vars(p1, p2, expected):
    """
    A test of the percentage change calculation function
    """
    base_tpi = {
        "K": np.ones(p1.T) * 1000,
        "Y": np.ones(p1.T) * 2000,
        "C": np.ones(p1.T) * 1500,
        "L": np.ones(p1.T) * 100,
        "r": np.ones(p1.T) * 0.05,
        "w": np.ones(p1.T) * 1.2,
    }
    reform_tpi = {
        "K": np.ones(p2.T) * 1200,
        "Y": np.ones(p2.T) * 2400,
        "C": np.ones(p2.T) * 1800,
        "L": np.ones(p2.T) * 110,
        "r": np.ones(p2.T) * 0.06,
        "w": np.ones(p2.T) * 1.3,
    }
    pct_change = {}
    for k in base_tpi.keys():
        base_unstationarized = utils.unstationarize_vars(k, base_tpi, p1)
        reform_unstationarized = utils.unstationarize_vars(k, reform_tpi, p2)
        pct_change[k] = (
            reform_unstationarized - base_unstationarized
        ) / base_unstationarized

    for key in pct_change.keys():
        print("Checking ", key)
        assert np.allclose(pct_change[key], expected[key])


def test_params_to_json():
    """
    Test of the params_to_json function
    """
    p = Specifications()
    j_str = utils.params_to_json(p)
    assert isinstance(j_str, str)


def test_params_to_json_save(tmpdir):
    """
    Test of the params_to_json function
    """
    p = Specifications()
    utils.params_to_json(p, path=os.path.join(tmpdir, "test.json"))
    # read in file
    with open(os.path.join(tmpdir, "test.json"), "r") as f:
        j_str = f.read()
    assert isinstance(j_str, str)


def test_D3_to_df():
    """D3_to_df reshapes a (T, S, J) array into a tidy (Year, Age) x J
    DataFrame with the right shape, index, and values."""
    T, S, J = 4, 3, 2
    arr = np.arange(T * S * J, dtype=float).reshape(T, S, J)
    tpi_vars = {"c_path": arr}
    df = utils.D3_to_df(tpi_vars, var="c_path", start_year=2025)
    # shape: T*S rows, J columns
    assert df.shape == (T * S, J)
    assert list(df.index.names) == ["Year", "Age"]
    # first year label starts at start_year
    assert df.index[0] == ("2025", "0")
    # last year label is start_year + T - 1
    assert df.index[-1] == (str(2025 + T - 1), str(S - 1))
    # values round-trip: row (t, s), column j equals arr[t, s, j]
    assert df.loc[("2026", "1")].tolist() == arr[1, 1, :].tolist()


def test_D3_to_df_errors():
    """D3_to_df raises on a missing key or a non-3D array."""
    with pytest.raises(ValueError):
        utils.D3_to_df({"c_path": np.zeros((2, 3, 2))}, var="missing")
    with pytest.raises(ValueError):
        utils.D3_to_df({"c_path": np.zeros((2, 3))}, var="c_path")
