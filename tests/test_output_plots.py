"""
Tests of output_plots.py module
"""

import pytest
import os
import sys
import numpy as np
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from ogcore import utils, output_plots, constants
from ogcore.parameters import Specifications

# Load in test results and parameters
CUR_PATH = os.path.abspath(os.path.dirname(__file__))
base_ss = utils.safe_read_pickle(
    os.path.join(CUR_PATH, "test_io_data", "SS_vars_baseline.pkl")
)
base_tpi = utils.safe_read_pickle(
    os.path.join(CUR_PATH, "test_io_data", "TPI_vars_baseline.pkl")
)

reform_ss = utils.safe_read_pickle(
    os.path.join(CUR_PATH, "test_io_data", "SS_vars_reform.pkl")
)
reform_tpi = utils.safe_read_pickle(
    os.path.join(CUR_PATH, "test_io_data", "TPI_vars_reform.pkl")
)
base_params = Specifications()
base_params.update_specifications(
    {
        "M": 3,
        "gamma": [0.5, 0.5, 0.5],
        "gamma_g": [0.0, 0.0, 0.0],
        "epsilon": [0.5, 0.5, 0.5],
        "I": 3,
        "alpha_c": [0.3, 0.4, 0.3],
        "io_matrix": np.eye(3),
    }
)
reform_params = Specifications()
reform_params.update_specifications(
    {
        "M": 3,
        "gamma": [0.5, 0.5, 0.5],
        "gamma_g": [0.0, 0.0, 0.0],
        "epsilon": [0.5, 0.5, 0.5],
        "I": 3,
        "alpha_c": [0.3, 0.4, 0.3],
        "io_matrix": np.eye(3),
    }
)
reform_taxfunctions = utils.safe_read_pickle(
    os.path.join(CUR_PATH, "test_io_data", "TxFuncEst_reform.pkl")
)


test_data = [
    (
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        "pct_diff",
        False,
        None,
        None,
    ),
    (
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        "diff",
        False,
        None,
        None,
    ),
    (
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        "forecast",
        False,
        None,
        None,
    ),
    (
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        "levels",
        False,
        None,
        None,
    ),
    (base_tpi, base_params, None, None, "levels", False, None, None),
    (base_tpi, base_params, None, None, "levels", False, [2040, 2060], None),
    (
        base_tpi,
        base_params,
        None,
        None,
        "levels",
        False,
        None,
        "Test plot title",
    ),
    (
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        "pct_diff",
        True,
        None,
        None,
    ),
]


@pytest.mark.parametrize(
    "base_tpi,base_params,reform_tpi,reform_parms,plot_type,"
    + "stationarized,vertical_line_years,plot_title",
    test_data,
    ids=[
        "Pct Diff",
        "Diff",
        "Forecast",
        "Levels w reform",
        "Levels w/o reform",
        "Vertical line included",
        "Plot title included",
        "Stationarized pct diff",
    ],
)
def test_plot_aggregates(
    base_tpi,
    base_params,
    reform_tpi,
    reform_parms,
    plot_type,
    stationarized,
    vertical_line_years,
    plot_title,
):
    fig = output_plots.plot_aggregates(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        var_list=["Y", "r"],
        plot_type=plot_type,
        stationarized=stationarized,
        num_years_to_plot=20,
        start_year=int(base_params.start_year),
        forecast_data=np.ones(20),
        forecast_units="ones",
        vertical_line_years=vertical_line_years,
        plot_title=plot_title,
    )
    assert fig
    plt.close()


test_data = [
    (base_tpi, base_params, reform_tpi, reform_params, "pct_diff", None, None),
    (base_tpi, base_params, reform_tpi, reform_params, "diff", None, None),
    (base_tpi, base_params, reform_tpi, reform_params, "forecast", None, None),
    (base_tpi, base_params, reform_tpi, reform_params, "levels", None, None),
    (base_tpi, base_params, None, None, "levels", None, None),
    (base_tpi, base_params, None, None, "levels", [2040, 2060], None),
    (base_tpi, base_params, None, None, "levels", None, "Test plot title"),
]


@pytest.mark.parametrize(
    "base_tpi,base_params,reform_tpi,reform_parms,plot_type,"
    + "vertical_line_years,plot_title",
    test_data,
    ids=[
        "Pct Diff",
        "Diff",
        "Forecast",
        "Levels w reform",
        "Levels w/o reform",
        "Vertical line included",
        "Plot title included",
    ],
)
def test_plot_industry_aggregates(
    base_tpi,
    base_params,
    reform_tpi,
    reform_parms,
    plot_type,
    vertical_line_years,
    plot_title,
):
    fig = output_plots.plot_industry_aggregates(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        var_list=["Y_m"],
        plot_type=plot_type,
        num_years_to_plot=20,
        start_year=int(base_params.start_year),
        forecast_data=np.ones(20),
        forecast_units="ones",
        vertical_line_years=vertical_line_years,
        plot_title=plot_title,
    )
    assert fig
    plt.close()


test_data = [
    (base_tpi, base_params, None, None, None, None),
    (base_tpi, base_params, reform_tpi, reform_params, None, None),
    (base_tpi, base_params, reform_tpi, reform_params, [2040, 2060], None),
    (base_tpi, base_params, None, None, None, "Test plot title"),
]


def test_plot_aggregates_save_fig(tmpdir):
    path = os.path.join(tmpdir, "test_plot.png")
    output_plots.plot_aggregates(
        base_tpi,
        base_params,
        start_year=int(base_params.start_year),
        plot_type="levels",
        path=path,
    )
    img = mpimg.imread(path)

    assert isinstance(img, np.ndarray)


def test_plot_aggregates_not_a_type(tmpdir):
    with pytest.raises(AssertionError):
        output_plots.plot_aggregates(
            base_tpi,
            base_params,
            start_year=int(base_params.start_year),
            plot_type="levels2",
        )


def test_plot_aggregates_interest_rate_pct_diff_label():
    fig = output_plots.plot_aggregates(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        var_list=["r"],
        plot_type="pct_diff",
        num_years_to_plot=20,
        start_year=int(base_params.start_year),
    )

    assert fig.axes[0].get_ylabel() == "Percentage point change"
    plt.close()


def test_plot_aggregates_interest_rate_levels_label():
    fig = output_plots.plot_aggregates(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        var_list=["r"],
        plot_type="levels",
        num_years_to_plot=20,
        start_year=int(base_params.start_year),
    )

    assert fig.axes[0].get_ylabel() == "Rate"
    plt.close()


test_data = [
    (base_tpi, base_params, None, None, None, None, "levels"),
    (base_tpi, base_params, reform_tpi, reform_params, None, None, "levels"),
    (base_tpi, base_params, reform_tpi, reform_params, None, None, "diffs"),
    (
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        [2040, 2060],
        None,
        "levels",
    ),
    (base_tpi, base_params, None, None, None, "Test plot title", "levels"),
]


@pytest.mark.parametrize(
    "base_tpi,base_params,reform_tpi,reform_params,"
    + "vertical_line_years,plot_title,plot_type",
    test_data,
    ids=[
        "No reform",
        "With reform",
        "Differences",
        "Vertical line included",
        "Plot title included",
    ],
)
def test_plot_gdp_ratio(
    base_tpi,
    base_params,
    reform_tpi,
    reform_params,
    vertical_line_years,
    plot_title,
    plot_type,
):
    fig = output_plots.plot_gdp_ratio(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        start_year=int(base_params.start_year),
        plot_type=plot_type,
        vertical_line_years=vertical_line_years,
        plot_title=plot_title,
    )
    assert fig
    plt.close()


def test_plot_gdp_ratio_save_fig(tmpdir):
    path = os.path.join(tmpdir, "test_plot.png")
    output_plots.plot_aggregates(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        start_year=int(base_params.start_year),
        reform_params=reform_params,
        path=path,
    )
    img = mpimg.imread(path)

    assert isinstance(img, np.ndarray)


def test_plot_gdp_ratio_pct_diff_label():
    fig = output_plots.plot_gdp_ratio(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        start_year=int(base_params.start_year),
        plot_type="pct_diff",
    )

    assert fig.axes[0].get_ylabel() == "Percentage points of GDP"
    plt.close()


def test_ability_bar():
    fig = output_plots.ability_bar(
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        start_year=int(base_params.start_year),
        plot_title=" Test Plot Title",
    )
    assert fig
    plt.close()


def test_ability_bar_save_fig(tmpdir):
    path = os.path.join(tmpdir, "test_plot.png")
    output_plots.ability_bar(
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        start_year=int(base_params.start_year),
        path=path,
    )
    img = mpimg.imread(path)

    assert isinstance(img, np.ndarray)


def test_ability_bar_ss():
    fig = output_plots.ability_bar_ss(
        base_ss,
        base_params,
        reform_ss,
        reform_params,
        plot_title=" Test Plot Title",
    )
    assert fig
    plt.close()


data_for_plot = np.ones(80) * 0.3


@pytest.mark.parametrize(
    "by_j,plot_data",
    [(True, None), (False, None), (False, data_for_plot)],
    ids=["By j", "Not by j", "Plot data"],
)
def test_ss_profiles(by_j, plot_data):
    fig = output_plots.ss_profiles(
        base_ss,
        base_params,
        reform_ss,
        reform_params,
        by_j=by_j,
        plot_data=plot_data,
        plot_title=" Test Plot Title",
    )
    assert fig
    plt.close()


def test_ss_profiles_save_fig(tmpdir):
    path = os.path.join(tmpdir, "test_plot.png")
    output_plots.ss_profiles(
        base_ss, base_params, reform_ss, reform_params, path=path
    )
    img = mpimg.imread(path)

    assert isinstance(img, np.ndarray)


@pytest.mark.parametrize("by_j", [True, False], ids=["By j", "Not by j"])
def test_tpi_profiles(by_j):
    fig = output_plots.tpi_profiles(
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        start_year=int(base_params.start_year),
        by_j=by_j,
        plot_title=" Test Plot Title",
    )
    assert fig
    plt.close()


test_data = [
    (base_params, base_ss, None, None, "levels", None),
    (base_params, base_ss, reform_params, reform_ss, "levels", None),
    (base_params, base_ss, reform_params, reform_ss, "diff", None),
    (base_params, base_ss, reform_params, reform_ss, "pct_diff", None),
    (
        base_params,
        base_ss,
        reform_params,
        reform_ss,
        "pct_diff",
        "Test Plot Title",
    ),
]


def test_tpi_profiles_save_fig(tmpdir):
    path = os.path.join(tmpdir, "test_plot.png")
    output_plots.tpi_profiles(
        base_tpi,
        base_params,
        reform_tpi,
        reform_params,
        start_year=int(base_params.start_year),
        path=path,
    )
    img = mpimg.imread(path)

    assert isinstance(img, np.ndarray)


@pytest.mark.parametrize(
    "base_params,base_ss,reform_params,reform_ss,plot_type,plot_title",
    test_data,
    ids=[
        "Levels",
        "Levels w/ reform",
        "Differences",
        "Pct Diffs",
        "Plot title included",
    ],
)
def test_ss_3Dplot(
    base_params, base_ss, reform_params, reform_ss, plot_type, plot_title
):
    fig = output_plots.ss_3Dplot(
        base_params,
        base_ss,
        reform_params=reform_params,
        reform_ss=reform_ss,
        plot_type=plot_type,
        plot_title=plot_title,
    )
    assert fig
    plt.close()


def test_ss_3Dplot_save_fig(tmpdir):
    path = os.path.join(tmpdir, "test_plot.png")
    output_plots.ss_3Dplot(
        base_params,
        base_ss,
        reform_params=reform_params,
        reform_ss=reform_ss,
        path=path,
    )
    img = mpimg.imread(path)

    assert isinstance(img, np.ndarray)


@pytest.mark.parametrize(
    "base_tpi,base_params,reform_tpi, reform_params,ineq_measure,"
    + "pctiles,plot_type",
    [
        (base_tpi, base_params, None, None, "gini", None, "levels"),
        (
            base_tpi,
            base_params,
            reform_tpi,
            reform_params,
            "gini",
            None,
            "levels",
        ),
        (
            base_tpi,
            base_params,
            reform_tpi,
            reform_params,
            "var_of_logs",
            None,
            "diff",
        ),
        (
            base_tpi,
            base_params,
            reform_tpi,
            reform_params,
            "pct_ratio",
            (0.9, 0.1),
            "levels",
        ),
        (
            base_tpi,
            base_params,
            reform_tpi,
            reform_params,
            "top_share",
            (0.01),
            "pct_diff",
        ),
    ],
    ids=[
        "Just baseline",
        "Baseline + Reform",
        "Base + Refore, var logs, diff",
        "Base + Refore, pct ratios",
        "Base + Refore, top share, pct diff",
    ],
)
def test_inequality_plot(
    base_tpi,
    base_params,
    reform_tpi,
    reform_params,
    ineq_measure,
    pctiles,
    plot_type,
):
    fig = output_plots.inequality_plot(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        start_year=int(base_params.start_year),
        ineq_measure=ineq_measure,
        pctiles=pctiles,
        plot_type=plot_type,
    )
    assert fig
    plt.close()


def with_inequality(tpi, seed):
    """
    TPI output that also holds inequality measures over the full
    distribution of households, as with household_solver = 'egm'.
    """
    rng = np.random.default_rng(seed)
    T = tpi["c"].shape[0]
    out = dict(tpi)
    out["inequality"] = {
        "b_s": {
            k: rng.uniform(0.2, 0.6, T)
            for k in ("gini", "top_10_share", "top_1_share")
        },
        "c": {"var_of_logs": rng.uniform(0.2, 0.6, T)},
        "labor_income": {"var_of_logs": rng.uniform(0.2, 0.6, T)},
        "before_tax_income": {"var_of_logs": rng.uniform(0.2, 0.6, T)},
    }
    return out


def plotted_values(fig):
    """The values of each line of an inequality plot."""
    return [line.get_ydata() for line in fig.axes[0].lines]


def cell_mean_values(tpi, params, var, measure, pctiles, num_years):
    """An inequality measure of the means by age and type, by period."""
    values = np.zeros(num_years)
    for t in range(num_years):
        ineq = utils.Inequality(
            tpi[var][t], params.omega[t], params.lambdas, params.S, params.J
        )
        if measure == "gini":
            values[t] = ineq.gini()
        elif measure == "var_of_logs":
            values[t] = ineq.var_of_logs()
        elif measure == "pct_ratio":
            values[t] = ineq.ratio_pct1_pct2(*pctiles)
        elif measure == "top_share":
            values[t] = ineq.top_share(pctiles)
    return values


@pytest.mark.parametrize(
    "var,ineq_measure,pctiles,saved_name",
    [
        ("b_s", "gini", None, "gini"),
        ("b_s", "top_share", 0.1, "top_10_share"),
        ("b_s", "top_share", 0.01, "top_1_share"),
        ("c", "var_of_logs", None, "var_of_logs"),
        ("labor_income", "var_of_logs", None, "var_of_logs"),
        ("before_tax_income", "var_of_logs", None, "var_of_logs"),
    ],
)
@pytest.mark.parametrize("plot_type", ["levels", "diff", "pct_diff"])
def test_inequality_plot_over_distribution(
    var, ineq_measure, pctiles, saved_name, plot_type, recwarn
):
    """
    Measures saved over the full distribution of households are the
    values plotted, for the baseline and the reform.
    """
    num_years = 30
    base, reform = with_inequality(base_tpi, 0), with_inequality(reform_tpi, 1)
    fig = output_plots.inequality_plot(
        base,
        base_params,
        reform_tpi=reform,
        reform_params=reform_params,
        var=var,
        ineq_measure=ineq_measure,
        pctiles=pctiles,
        plot_type=plot_type,
        num_years_to_plot=num_years,
        start_year=int(base_params.start_year),
    )
    base_values = base["inequality"][var][saved_name][:num_years]
    reform_values = reform["inequality"][var][saved_name][:num_years]
    expected = {
        "levels": [base_values, reform_values],
        "diff": [reform_values - base_values],
        "pct_diff": [(reform_values - base_values) / base_values],
    }[plot_type]
    lines = plotted_values(fig)
    assert len(lines) == len(expected)
    for line, values in zip(lines, expected):
        np.testing.assert_allclose(line, values, rtol=1e-12)
    assert "age-type means" not in fig.axes[0].get_ylabel()
    assert not [w for w in recwarn if "age and type" in str(w.message)]
    plt.close()


@pytest.mark.parametrize(
    "var,ineq_measure,pctiles,inequality_runs",
    [
        # measures the output does not hold over the distribution
        ("c", "gini", None, "both"),
        ("b_sp1", "gini", None, "both"),
        ("b_s", "top_share", 0.05, "both"),
        ("b_s", "pct_ratio", (0.9, 0.1), "both"),
        ("b_s", "var_of_logs", None, "both"),
        # a measure only one of the runs holds
        ("b_s", "gini", None, "baseline"),
        ("b_s", "gini", None, "reform"),
    ],
)
def test_inequality_plot_flags_cell_means(
    var, ineq_measure, pctiles, inequality_runs
):
    """
    A measure that the runs do not both hold over the full distribution
    of households is plotted for the means by age and type, with a
    warning and a label that says so.
    """
    num_years = 30
    base, reform = base_tpi, reform_tpi
    if inequality_runs in ("both", "baseline"):
        base = with_inequality(base_tpi, 0)
    if inequality_runs in ("both", "reform"):
        reform = with_inequality(reform_tpi, 1)
    with pytest.warns(UserWarning, match="means by age and type"):
        fig = output_plots.inequality_plot(
            base,
            base_params,
            reform_tpi=reform,
            reform_params=reform_params,
            var=var,
            ineq_measure=ineq_measure,
            pctiles=pctiles,
            num_years_to_plot=num_years,
            start_year=int(base_params.start_year),
        )
    lines = plotted_values(fig)
    for line, (tpi, params) in zip(
        lines, ((base_tpi, base_params), (reform_tpi, reform_params))
    ):
        np.testing.assert_allclose(
            line,
            cell_mean_values(
                tpi, params, var, ineq_measure, pctiles, num_years
            ),
            rtol=1e-12,
        )
    assert fig.axes[0].get_ylabel().endswith("(age-type means)")
    plt.close()


def test_inequality_plot_over_distribution_later_start():
    """
    A plot that starts after the model's first year shows the saved
    measures for the years plotted.
    """
    num_years, skip = 20, 7
    base = with_inequality(base_tpi, 0)
    fig = output_plots.inequality_plot(
        base,
        base_params,
        var="b_s",
        ineq_measure="gini",
        num_years_to_plot=num_years,
        start_year=int(base_params.start_year) + skip,
    )
    line = fig.axes[0].lines[0]
    np.testing.assert_allclose(
        line.get_ydata(),
        base["inequality"]["b_s"]["gini"][skip : skip + num_years],
        rtol=1e-12,
    )
    np.testing.assert_array_equal(
        line.get_xdata(),
        int(base_params.start_year) + skip + np.arange(num_years),
    )
    plt.close()


@pytest.mark.parametrize("plot_type", ["diff", "pct_diff"])
def test_inequality_plot_flags_cell_means_differences(plot_type):
    """
    Differences between runs in a measure of the means by age and type
    are flagged in the same way as levels.
    """
    num_years = 30
    base, reform = with_inequality(base_tpi, 0), with_inequality(reform_tpi, 1)
    with pytest.warns(UserWarning, match="means by age and type"):
        fig = output_plots.inequality_plot(
            base,
            base_params,
            reform_tpi=reform,
            reform_params=reform_params,
            var="c",
            ineq_measure="gini",
            plot_type=plot_type,
            num_years_to_plot=num_years,
            start_year=int(base_params.start_year),
        )
    base_values, reform_values = (
        cell_mean_values(tpi, params, "c", "gini", None, num_years)
        for tpi, params in (
            (base_tpi, base_params),
            (reform_tpi, reform_params),
        )
    )
    expected = reform_values - base_values
    if plot_type == "pct_diff":
        expected = expected / base_values
    (line,) = plotted_values(fig)
    np.testing.assert_allclose(line, expected, rtol=1e-12)
    assert fig.axes[0].get_ylabel().endswith("(age-type means)")
    plt.close()


def test_inequality_plot_default_solver(recwarn):
    """
    Without the distribution of households, the plot is of the means by
    age and type, as before, without a warning or a changed label.
    """
    num_years = 30
    fig = output_plots.inequality_plot(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        var="b_s",
        ineq_measure="gini",
        num_years_to_plot=num_years,
        start_year=int(base_params.start_year),
    )
    lines = plotted_values(fig)
    for line, (tpi, params) in zip(
        lines, ((base_tpi, base_params), (reform_tpi, reform_params))
    ):
        np.testing.assert_allclose(
            line,
            cell_mean_values(tpi, params, "b_s", "gini", None, num_years),
            rtol=1e-12,
        )
    assert fig.axes[0].get_ylabel() == "Gini Coefficient"
    assert not [w for w in recwarn if "age and type" in str(w.message)]
    plt.close()


def test_inequality_plot_save_fig(tmpdir):
    path = os.path.join(tmpdir, "test_plot.png")
    output_plots.inequality_plot(
        base_tpi,
        base_params,
        reform_tpi=reform_tpi,
        reform_params=reform_params,
        start_year=int(base_params.start_year),
        path=path,
    )
    img = mpimg.imread(path)

    assert isinstance(img, np.ndarray)


def test_plot_all(tmpdir):
    if sys.version_info[1] < 11:
        base_output_path = os.path.join(CUR_PATH, "test_io_data", "OUTPUT")
        reform_output_path = os.path.join(CUR_PATH, "test_io_data", "OUTPUT")
        output_plots.plot_all(base_output_path, reform_output_path, tmpdir)
        img1 = mpimg.imread(os.path.join(tmpdir, "MacroAgg_PctChange.png"))
        img2 = mpimg.imread(
            os.path.join(tmpdir, "SSLifecycleProfile_Cons_Reform.png")
        )
        img3 = mpimg.imread(
            os.path.join(tmpdir, "SSLifecycleProfile_Save_Reform.png")
        )

        assert isinstance(img1, np.ndarray)
        assert isinstance(img2, np.ndarray)
        assert isinstance(img3, np.ndarray)
    else:
        assert True


def test_lambda_labels():
    """
    Test of the lambda_labels function in output_plots.py
    """
    labels = output_plots.lambda_labels(
        [0.25, 0.25, 0.2, 0.1, 0.1, 0.09, 0.01]
    )
    print(labels)
    for k, v in labels.items():
        print(k, v)
        assert v == constants.GROUP_LABELS[7][k]
