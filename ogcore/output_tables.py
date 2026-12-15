import numpy as np
import pandas as pd
import os
from ogcore.constants import VAR_LABELS, DEFAULT_START_YEAR
from ogcore import tax
from ogcore.utils import save_return_table, Inequality
from ogcore.utils import unstationarize_vars
from ogcore import household_stoch

cur_path = os.path.split(os.path.abspath(__file__))[0]

# With household_solver = "egm", model output holds inequality measures
# over the full distribution of households ("inequality"). The tables
# report those where they exist and say which population each measure
# is over: households, or the means by age and type.
_HOUSEHOLDS = "Households"
_CELL_MEANS = "Age-type means"
# measures of ineq_table, as named in the steady-state output
_SS_INEQUALITY_MEASURES = {
    "Gini Coefficient": "gini",
    "Var of Logs": "var_of_logs",
    "90/10 Ratio": "90/10 ratio",
    "Top 10% Share": "top_10_share",
    "Top 1% Share": "top_1_share",
}


def _var_label(var):
    """
    Label of a model variable. Household labor income ("labor_income")
    is in the model output but has no entry in ``VAR_LABELS``.
    """
    return VAR_LABELS.get(var, var.replace("_", " ").capitalize())


def _saved_inequality(runs, var):
    """
    Inequality measures of a variable over the full distribution of
    households, as saved in the model output of each run.

    Args:
        runs (list): SS or TPI output of each model run
        var (string): name of the variable

    Returns:
        saved (list or None): the saved measures of each run, or None
            unless every run has them
    """
    saved = [run.get("inequality", {}).get(var) for run in runs]
    if any(measures is None for measures in saved):
        return None
    return saved


def macro_table(
    base_tpi,
    base_params,
    reform_tpi=None,
    reform_params=None,
    var_list=["Y", "C", "K", "L", "r", "w"],
    output_type="pct_diff",
    stationarized=True,
    num_years=10,
    include_SS=True,
    include_overall=True,
    start_year=DEFAULT_START_YEAR,
    table_format=None,
    path=None,
):
    """
    Create a table of macro aggregates.

    Args:
        base_tpi (dictionary): TPI output from baseline run
        base_params (OG-Core Specifications class): baseline parameters object
        reform_tpi (dictionary): TPI output from reform run
        reform_params (OG-Core Specifications class): reform parameters object
        var_list (list): names of variable to use in table
        output_type (string): type of plot, can be:

            * 'pct_diff': plots percentage difference between baseline and
              reform ((reform-base)/base)
            * 'diff': plots difference between baseline and reform
              (reform-base)
            * 'levels': variables in model units

        stationarized (bool): whether used stationarized variables (False only
            affects pct_diff right now)
        num_years (integer): number of years to include in table
        include_SS (bool): whether to include the steady-state results in the
            table
        include_overall (bool): whether to include results over the entire
            budget window as a column in the table
        start_year (integer): year to start table
        table_format (string): format to return table in: 'csv', 'tex',
            'excel', 'json', if None, a DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table in DataFrame or string format or `None` if saved
            to disk

    """
    assert isinstance(start_year, (int, np.integer))
    assert isinstance(num_years, (int, np.integer))
    # Make sure both runs cover same time period
    if reform_tpi is not None:
        assert base_params.start_year == reform_params.start_year
    year_vec = np.arange(start_year, start_year + num_years)
    start_index = start_year - base_params.start_year
    if not stationarized:
        for v in var_list:
            base_tpi[v] = unstationarize_vars(v, base_tpi, base_params)
            if reform_tpi:
                reform_tpi[v] = unstationarize_vars(
                    v, reform_tpi, reform_params
                )
    # Check that reform included if doing pct_diff or diff plot
    if output_type == "pct_diff" or output_type == "diff":
        assert reform_tpi is not None
    year_list = year_vec.tolist()
    if include_overall:
        year_list.append(str(year_vec[0]) + "-" + str(year_vec[-1]))
    if include_SS:
        year_list.append("SS")
    table_dict = {"Year": year_list}
    for i, v in enumerate(var_list):
        if output_type == "pct_diff":
            # multiple by 100 so in percentage points
            results = ((reform_tpi[v] - base_tpi[v]) / base_tpi[v]) * 100
            results_years = results[start_index : start_index + num_years]
            results_overall = (
                (
                    reform_tpi[v][start_index : start_index + num_years].sum()
                    - base_tpi[v][start_index : start_index + num_years].sum()
                )
                / base_tpi[v][start_index : start_index + num_years].sum()
            ) * 100
            results_SS = results[-1]
            results_for_table = results_years
            if include_overall:
                results_for_table = np.append(
                    results_for_table, results_overall
                )
            if include_SS:
                results_for_table = np.append(results_for_table, results_SS)
            table_dict[VAR_LABELS[v]] = results_for_table
        elif output_type == "diff":
            results = reform_tpi[v] - base_tpi[v]
            results_years = results[start_index : start_index + num_years]
            results_overall = (
                reform_tpi[v][start_index : start_index + num_years].sum()
                - base_tpi[v][start_index : start_index + num_years].sum()
            )
            results_SS = results[-1]
            results_for_table = results_years
            if include_overall:
                results_for_table = np.append(
                    results_for_table, results_overall
                )
            if include_SS:
                results_for_table = np.append(results_for_table, results_SS)
            table_dict[VAR_LABELS[v]] = results_for_table
        else:
            results_years = base_tpi[v][start_index : start_index + num_years]
            results_overall = results_years.sum()
            results_SS = base_tpi[v][-1]
            results_for_table = results_years
            if include_overall:
                results_for_table = np.append(
                    results_for_table, results_overall
                )
            if include_SS:
                results_for_table = np.append(results_for_table, results_SS)
            table_dict[VAR_LABELS[v] + " Baseline"] = results_for_table
            if reform_tpi is not None:
                results_years = reform_tpi[v][
                    start_index : start_index + num_years
                ]
                results_overall = results_years.sum()
                results_SS = reform_tpi[v][-1]
                results_for_table = results_years
                if include_overall:
                    results_for_table = np.append(
                        results_for_table, results_overall
                    )
                if include_SS:
                    results_for_table = np.append(
                        results_for_table, results_SS
                    )
                table_dict[VAR_LABELS[v] + " Reform"] = results_for_table
        # Make df with dict so can use pandas functions
        table_df = (
            pd.DataFrame.from_dict(table_dict, orient="columns")
            .set_index("Year")
            .transpose()
        )
        table_df.reset_index(inplace=True)
        table_df.rename(columns={"index": "Variable"}, inplace=True)
        table = save_return_table(table_df, table_format, path)

    return table


def macro_table_SS(
    base_ss,
    reform_ss,
    var_list=["Y", "C", "K", "L", "r", "w"],
    table_format=None,
    path=None,
):
    """
    Create a table of macro aggregates from the steady-state solutions.

    Args:
        base_ss (dictionary): SS output from baseline run
        reform_ss (dictionary): SS output from reform run
        var_list (list): names of variable to use in table
        table_format (string): format to return table in: 'csv', 'tex',
            'excel', 'json', if None, a DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table in DataFrame or string format or `None` if saved
            to disk

    """
    table_dict = {
        "Variable": [],
        "Baseline": [],
        "Reform": [],
        "% Change (or pp diff)": [],
    }
    for i, v in enumerate(var_list):
        table_dict["Variable"].append(VAR_LABELS[v])
        table_dict["Baseline"].append(base_ss[v])
        table_dict["Reform"].append(reform_ss[v])
        if v != "D/Y":
            diff = ((reform_ss[v] - base_ss[v]) / base_ss[v]) * 100
        else:
            diff = (
                reform_ss["D"] / reform_ss["Y"] - base_ss["D"] / base_ss["Y"]
            )
        table_dict["% Change (or pp diff)"].append(diff)
        # Make df with dict so can use pandas functions
        table_df = pd.DataFrame.from_dict(
            table_dict, orient="columns"
        ).set_index("Variable")
        table = save_return_table(table_df, table_format, path, precision=3)

    return table


def npv_table(
    base_tpi,
    base_params,
    reform_tpi,
    reform_params,
    var_list=["Y"],
    discount_rates=[0.01, 0.02, 0.03, 0.04, 0.06],
    num_years=10,
    stationarized=False,
    factor=None,
    start_year=DEFAULT_START_YEAR,
    table_format=None,
    path=None,
):
    """
    Create a table of the net present value (NPV) of the change
    (reform minus baseline) in flow variables over a horizon, computed
    at several discount rates.

    For each variable the NPV is

    .. math::
        NPV = \\sum_{t=0}^{num\\_years-1}
        \\frac{x^{reform}_{t} - x^{base}_{t}}{(1 + r)^{t}}

    where :math:`x_{t}` is the value of the variable in period `t` and
    `r` is the discount rate. Values are un-stationarized by default so
    the NPV is taken over the actual (trend-inclusive) level path, which
    is the economically meaningful object to discount; pass
    `stationarized=True` to discount the stationarized model values
    instead. Results are in model units unless a `factor` is supplied,
    in which case the change in each variable is scaled by `factor`
    (the model's units-to-currency scaling factor, ``factor_ss`` in the
    steady-state output) so the NPV is reported in the local currency
    units of the model's calibration rather than model units.

    Args:
        base_tpi (dictionary): TPI output from baseline run
        base_params (OG-Core Specifications class): baseline parameters object
        reform_tpi (dictionary): TPI output from reform run
        reform_params (OG-Core Specifications class): reform parameters object
        var_list (list): names of variables to include in the table
        discount_rates (list): annual discount rates to compute the NPV at,
            each expressed as a decimal (e.g. 0.03 for 3%)
        num_years (integer): number of years to include in the NPV sum
        stationarized (bool): whether to use the stationarized model values; if
            False (default) the variables are un-stationarized before
            discounting
        factor (scalar or None): the model's units-to-currency scaling factor
            (``factor_ss`` from the steady-state output). If given, the change
            in each variable is multiplied by `factor` so the NPV is expressed
            in the calibration's local currency units; if None (default) the
            NPV is in model units
        start_year (integer): first year of the NPV window
        table_format (string): format to return table in: 'csv', 'tex',
            'excel', 'json', if None, a DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table in DataFrame or string format or `None` if saved
            to disk

    """
    assert reform_tpi is not None, (
        "npv_table computes the NPV of the reform-minus-baseline change, "
        "so a reform run is required."
    )
    assert isinstance(start_year, (int, np.integer))
    assert isinstance(num_years, (int, np.integer))
    assert num_years <= base_params.T
    # Make sure both runs cover the same time period
    assert base_params.start_year == reform_params.start_year
    start_index = start_year - base_params.start_year
    periods = np.arange(num_years)
    # Difference in each variable over the NPV window, un-stationarized
    # unless the caller asks for the stationarized values
    diffs = {}
    for v in var_list:
        if stationarized:
            base_v = base_tpi[v]
            reform_v = reform_tpi[v]
        else:
            base_v = unstationarize_vars(v, base_tpi, base_params)
            reform_v = unstationarize_vars(v, reform_tpi, reform_params)
        diffs[v] = (reform_v - base_v)[start_index : start_index + num_years]
        if factor is not None:
            # scale model units to the calibration's local currency units
            diffs[v] = diffs[v] * factor
    table_dict = {"Variable": [VAR_LABELS[v] for v in var_list]}
    for r in discount_rates:
        discount = (1 + r) ** periods
        table_dict["{:.1%}".format(r)] = [
            (diffs[v] / discount).sum() for v in var_list
        ]
    table_df = pd.DataFrame.from_dict(table_dict, orient="columns")
    table = save_return_table(table_df, table_format, path)

    return table


def ineq_table(
    base_ss,
    base_params,
    reform_ss=None,
    reform_params=None,
    var_list=["c"],
    table_format=None,
    path=None,
):
    """
    Creates table with various inequality measures in the model
    steady-state.

    The measures are over the model's age and lifetime income groups.
    If a run used ``household_solver = "egm"``, they are over the full
    distribution of households for the variables in the ``inequality``
    entry of the steady-state output of every run in the table (savings,
    consumption, labor income and before-tax income), and the column
    "Measured Over" says which population each row is over.

    Args:
        base_ss (dictionary): SS output from baseline run
        base_params (OG-Core Specifications class): baseline parameters object
        reform_ss (dictionary): SS output from reform run
        reform_params (OG-Core Specifications class): reform parameters object
        var_list (list): names of variable to use in table
        table_format (string): format to return table in: 'csv', 'tex',
            'excel', 'json', if None, a DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table in DataFrame or string format or `None`
            if saved to disk

    """
    runs = [base_ss, reform_ss] if reform_ss else [base_ss]
    params = [base_params, reform_params]
    measures = list(_SS_INEQUALITY_MEASURES)
    table_dict = {"Steady-State Variable": [], "Inequality Measure": []}
    if any("inequality" in ss for ss in runs):
        table_dict["Measured Over"] = []
    table_dict["Baseline"] = []
    if reform_ss:
        table_dict["Reform"] = []
        table_dict["% Change"] = []
    for i, v in enumerate(var_list):
        saved = _saved_inequality(runs, v)
        if saved:
            values = [
                np.array([x[k] for k in _SS_INEQUALITY_MEASURES.values()])
                for x in saved
            ]
        else:
            values = []
            for ss, p in zip(runs, params):
                ineq = Inequality(ss[v], p.omega_SS, p.lambdas, p.S, p.J)
                values.append(
                    np.array(
                        [
                            ineq.gini(),
                            ineq.var_of_logs(),
                            ineq.ratio_pct1_pct2(0.90, 0.10),
                            ineq.top_share(0.1),
                            ineq.top_share(0.01),
                        ]
                    )
                )
        table_dict["Steady-State Variable"].extend(
            [_var_label(v), "", "", "", ""]
        )
        table_dict["Inequality Measure"].extend(measures)
        if "Measured Over" in table_dict:
            table_dict["Measured Over"].extend(
                [_HOUSEHOLDS if saved else _CELL_MEANS] * len(measures)
            )
        base_values = values[0]
        table_dict["Baseline"].extend(list(base_values))
        if reform_ss:
            reform_values = values[1]
            table_dict["Reform"].extend(list(reform_values))
            table_dict["% Change"].extend(
                list(((reform_values - base_values) / base_values) * 100)
            )
    # Make df with dict so can use pandas functions
    table_df = pd.DataFrame.from_dict(table_dict)
    table = save_return_table(table_df, table_format, path, precision=3)

    return table


def gini_table(
    base_ss,
    base_params,
    reform_ss=None,
    reform_params=None,
    var_list=["c"],
    table_format=None,
    path=None,
):
    """
    Creates table with measures of the Gini coefficient: overall,
    across lifetime earnings group, and across age.

    If a run used ``household_solver = "egm"``, the overall Gini
    coefficient is over the full distribution of households for the
    variables in the ``inequality`` entry of the steady-state output of
    every run in the table, and the column "Measured Over" says which
    population each row is over. The Gini coefficients across lifetime
    earnings groups and across ages are always those of the means by
    age and type.

    Args:
        base_ss (dictionary): SS output from baseline run
        base_params (OG-Core Specifications class): baseline parameters object
        reform_ss (dictionary): SS output from reform run
        reform_params (OG-Core Specifications class): reform parameters object
        var_list (list): names of variable to use in table
        table_format (string): format to return table in: 'csv', 'tex',
            'excel', 'json', if None, a DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table in DataFrame or string format or `None`
            if saved to disk

    """
    runs = [base_ss, reform_ss] if reform_ss else [base_ss]
    table_dict = {"Steady-State Variable": [], "Gini Type": []}
    if any("inequality" in ss for ss in runs):
        table_dict["Measured Over"] = []
    table_dict["Baseline"] = []
    if reform_ss:
        table_dict["Reform"] = []
        table_dict["% Change"] = []
    for i, v in enumerate(var_list):
        saved = _saved_inequality(runs, v)
        base_ineq = Inequality(
            base_ss[v],
            base_params.omega_SS,
            base_params.lambdas,
            base_params.S,
            base_params.J,
        )
        if reform_ss:
            reform_ineq = Inequality(
                reform_ss[v],
                reform_params.omega_SS,
                reform_params.lambdas,
                reform_params.S,
                reform_params.J,
            )
        table_dict["Steady-State Variable"].extend([_var_label(v), "", ""])
        table_dict["Gini Type"].extend(
            ["Overall", "Lifetime Income Group, $j$", "Age , $s$"]
        )
        if "Measured Over" in table_dict:
            table_dict["Measured Over"].extend(
                [
                    _HOUSEHOLDS if saved else _CELL_MEANS,
                    _CELL_MEANS,
                    _CELL_MEANS,
                ]
            )
        base_values = np.array(
            [
                saved[0]["gini"] if saved else base_ineq.gini(),
                base_ineq.gini(type="ability"),
                base_ineq.gini(type="age"),
            ]
        )
        table_dict["Baseline"].extend(list(base_values))
        if reform_ss:
            reform_values = np.array(
                [
                    saved[1]["gini"] if saved else reform_ineq.gini(),
                    reform_ineq.gini(type="ability"),
                    reform_ineq.gini(type="age"),
                ]
            )
            table_dict["Reform"].extend(list(reform_values))
            table_dict["% Change"].extend(
                list(((reform_values - base_values) / base_values) * 100)
            )
    # Make df with dict so can use pandas functions
    table_df = pd.DataFrame.from_dict(table_dict)
    table = save_return_table(table_df, table_format, path, precision=3)

    return table


def wealth_moments_table(
    base_ss, base_params, data_moments=None, table_format=None, path=None
):
    """
    Creates table with moments of the wealth distribution from the model
    and SCF data.

    The model moments are over the model's age and lifetime income
    groups. With ``household_solver = "egm"`` they are over the full
    steady-state distribution of households, and the variance of log
    wealth is over households with positive savings.

    Args:
        base_ss (dictionary): SS output from baseline run
        base_params (OG-Core Specifications class): baseline parameters object
        table_format (string): format to return table in: 'csv', 'tex',
            'excel', 'json', if None, a DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table in DataFrame or string format or `None`
            if saved to disk

    """
    table_dict = {
        "Moment": [
            "Share 0-25%",
            "Share 25-50%",
            "Share 50-70%",
            "Share 70-80%",
            "Share 80-90%",
            "Share 90-99%",
            "Share 99-100%",
            "Gini Coefficient",
            "var(ln(Wealth))",
        ],
        "Data": [],
        "Model": [],
    }
    if "dist" in base_ss:
        # savings and population at each asset and shock node
        savings, mass = base_ss["b_policy"], base_ss["dist"]
        base_ineq = household_stoch.node_inequality(savings, mass)
        var_of_logs = household_stoch.node_inequality(
            savings, np.where(savings > 0, mass, 0.0)
        ).var_of_logs()
    else:
        base_ineq = Inequality(
            base_ss["b_sp1"],
            base_params.omega_SS,
            base_params.lambdas,
            base_params.S,
            base_params.J,
        )
        var_of_logs = base_ineq.var_of_logs()
    base_values = [
        1 - base_ineq.top_share(0.75),
        base_ineq.top_share(0.75) - base_ineq.top_share(0.5),
        base_ineq.top_share(0.5) - base_ineq.top_share(0.3),
        base_ineq.top_share(0.3) - base_ineq.top_share(0.2),
        base_ineq.top_share(0.2) - base_ineq.top_share(0.1),
        base_ineq.top_share(0.1) - base_ineq.top_share(0.01),
        base_ineq.top_share(0.01),
        base_ineq.gini(),
        var_of_logs,
    ]
    table_dict["Model"].extend(base_values)
    # Add moments from the data
    if data_moments is not None:
        table_dict["Data"] = data_moments
    # Make df with dict so can use pandas functions
    table_df = pd.DataFrame.from_dict(table_dict)
    table = save_return_table(table_df, table_format, path, precision=3)

    return table


def time_series_table(
    base_params,
    base_tpi,
    reform_params=None,
    reform_tpi=None,
    stationarized=True,
    table_format=None,
    path=None,
):
    """
    This function dumps many of the macro time series from the
    transition path into an output table.

    Args:
        base_params (OG-Core Specifications class): baseline parameters object
        base_tpi (dictionary): TP output from baseline run
        reform_params (OG-Core Specifications class): reform parameters object
        reform_tpi (dictionary): TP output from reform run
        stationarized (bool): whether to report stationarized output
        table_format (string): format to return table in: 'csv', 'tex',
            'excel', 'json', if None, a DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table in DataFrame or string format or `None`
            if saved to disk

    """
    T = base_params.T
    # keep just items of interest for final table
    vars_to_keep = [
        "Y",
        "L",
        "G",
        "TR",
        "B",
        "K",
        "K_d",
        "K_f",
        "D",
        "D_d",
        "D_f",
        "r",
        "r_gov",
        "r_p",
        "w",
        "total_tax_revenue",
        "business_tax_revenue",
    ]
    # unstationarize variables if needed
    if not stationarized:
        for v in vars_to_keep:
            base_tpi[v] = unstationarize_vars(v, base_tpi, base_params)
            if reform_tpi:
                reform_tpi[v] = unstationarize_vars(
                    v, reform_tpi, reform_params
                )
    base_dict = {k: base_tpi[k] for k in vars_to_keep}
    # update key names
    base_dict_final = dict(
        (VAR_LABELS[k] + ": Baseline", v[:T]) for (k, v) in base_dict.items()
    )
    # create df
    table_df = pd.DataFrame.from_dict(base_dict_final)
    if reform_tpi is not None:
        assert base_params.start_year == reform_params.start_year
        assert base_params.T == reform_params.T
        reform_dict = {k: reform_tpi[k] for k in vars_to_keep}
        # update key names
        reform_dict_final = dict(
            (VAR_LABELS[k] + ": Reform", v[:T])
            for (k, v) in reform_dict.items()
        )
        df_reform = pd.DataFrame.from_dict(reform_dict_final)
        # merge dfs
        table_df = table_df.merge(df_reform, left_index=True, right_index=True)
    # rename index to year
    table_df.reset_index(inplace=True)
    table_df.rename(columns={"index": "Year"}, inplace=True)
    # update index to reflect years
    table_df["Year"] = table_df["Year"] + base_params.start_year

    table = save_return_table(table_df, table_format, path)

    return table


def dynamic_revenue_decomposition(
    base_params,
    base_tpi,
    base_ss,
    reform_params,
    reform_tpi,
    reform_ss,
    num_years=10,
    include_SS=True,
    include_overall=True,
    include_business_tax=True,
    full_break_out=False,
    start_year=DEFAULT_START_YEAR,
    table_format=None,
    path=None,
):
    """
    This function decomposes the source of changes in tax revenues to
    determine the percentage change in tax revenues that can be
    attributed to macroeconomic feedback effects.

    Args:
        base_params (OG-Core Specifications class): baseline parameters
            object
        base_tpi (dictionary): TP output from baseline run
        base_ss (dictionary): SS output from baseline run
        reform_params (OG-Core Specifications class): reform parameters
            object
        reform_tpi (dictionary): TP output from reform run
        reform_ss (dictionary): SS output from reform run
        num_years (integer): number of years to include in table
        include_SS (bool): whether to include the steady-state results
            in the table
        include_overall (bool): whether to include results over the
            entire budget window as a column in the table
        include_business_tax (bool): whether to include business tax
            revenue changes in result
        full_break_out (bool): whether to break out behavioral and macro
            effects
        start_year (integer): year to start table
        table_format (string): format to return table in: 'csv', 'tex',
            'excel', 'json', if None, a DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table in DataFrame or string format or `None`
            if saved to disk

    .. note::

        The decomposition is the following:

        1. Simulate the baseline and reform in OG-Core. Save the
           resulting series of tax revenues. Call these series for the
           baseline and reform A and D, respectively.
        2. Create a third revenue series that is computed using the
           baseline behavior (i.e., `b_s` and `n`) and macro
           variables (`tr`, `bq`, `r`, `w`), but with the tax function
           parameter estimates from the reform policy.  Call this
           series B.
        3. Create a fourth revenue series that is computed using the
           reform behavior (i.e., `b_s` and `n`) and tax
           functions estimated on the reform tax policy, but
           the macro variables (`tr`, `bq`, `r`, `w`) from the baseline.
           Call this series C.
        4. Calculate the percentage difference between B and A -- call
           this the "static" change from the macro model.  Calculate the
           percentage difference between C and B -- call this the
           behavioral effects.  Calculate the percentage difference
           between D and C -- call this the macroeconomic effect.  The
           full dynamic effect is difference between D and A.

        One can apply the percentage difference from the macro feedback
        effect to ("static") revenue estimates from the policy change
        to produce an estimate of the revenue including macro feedback.

    """
    assert isinstance(start_year, (int, np.integer))
    assert isinstance(num_years, (int, np.integer))
    # Make sure both runs cover same time period
    assert base_params.start_year == reform_params.start_year
    year_vec = np.arange(start_year, start_year + num_years)
    start_index = start_year - base_params.start_year
    year_list = year_vec.tolist()
    if include_overall:
        year_list.append(str(year_vec[0]) + "-" + str(year_vec[-1]))
    if include_SS:
        year_list.append("SS")
    table_dict = {"Year": year_list}
    T, S, J = base_params.T, base_params.S, base_params.J
    num_params = len(base_params.etr_params[0][0])
    base_etr_params_4D = [
        [
            [
                [base_params.etr_params[t][s][i] for i in range(num_params)]
                for j in range(J)
            ]
            for s in range(S)
        ]
        for t in range(T)
    ]
    reform_etr_params_4D = [
        [
            [
                [reform_params.etr_params[t][s][i] for i in range(num_params)]
                for j in range(J)
            ]
            for s in range(S)
        ]
        for t in range(T)
    ]
    tax_rev_dict = {"indiv": {}, "biz": {}, "total": {}}
    indiv_liab = {}
    # Baseline IIT + payroll tax liability
    indiv_liab["A"] = tax.income_tax_liab(
        base_tpi["r_p"][:T],
        base_tpi["w"][:T],
        base_tpi["b_s"],
        base_tpi["n"][:T, :, :],
        base_ss["factor"],
        0,
        None,
        "TPI",
        base_params.e,
        base_etr_params_4D,
        base_params,
    )
    # IIT + payroll tax liability using baseline behavior and macros
    # with the reform tax functions (this is the OG-Core static estimate)
    indiv_liab["B"] = tax.income_tax_liab(
        base_tpi["r_p"][:T],
        base_tpi["w"][:T],
        base_tpi["b_s"],
        base_tpi["n"][:T, :, :],
        base_ss["factor"],
        0,
        None,
        "TPI",
        base_params.e,
        reform_etr_params_4D,
        base_params,
    )
    # IIT + payroll tax liability using reform behavior and baseline
    # macros
    indiv_liab["C"] = tax.income_tax_liab(
        base_tpi["r_p"][:T],
        base_tpi["w"][:T],
        reform_tpi["b_s"],
        reform_tpi["n"][:T, :, :],
        base_ss["factor"],
        0,
        None,
        "TPI",
        reform_params.e,
        reform_etr_params_4D,
        reform_params,
    )
    # IIT + payroll tax liability from the reform simulation
    indiv_liab["D"] = tax.income_tax_liab(
        reform_tpi["r_p"][:T],
        reform_tpi["w"][:T],
        reform_tpi["b_s"],
        reform_tpi["n"][:T, :, :],
        base_ss["factor"],
        0,
        None,
        "TPI",
        reform_params.e,
        reform_etr_params_4D,
        reform_params,
    )
    # Business tax revenue from the baseline simulation
    tax_rev_dict["biz"]["A"] = tax.get_biz_tax(
        base_tpi["w"][:T],
        base_tpi["Y_m"][:T, :],
        base_tpi["L_m"][:T, :],
        base_tpi["K_m"][:T, :],
        base_tpi["p_m"][:T],
        base_params,
        None,
        "TPI",
    ).sum(axis=-1)
    # Business tax revenue found using baseline behavior and macros with
    # the reform tax rates
    tax_rev_dict["biz"]["B"] = tax.get_biz_tax(
        base_tpi["w"][:T],
        base_tpi["Y_m"][:T, :],
        base_tpi["L_m"][:T, :],
        base_tpi["K_m"][:T, :],
        base_tpi["p_m"][:T],
        reform_params,
        None,
        "TPI",
    ).sum(axis=-1)
    # Business tax revenue found using the reform behavior and baseline
    # macros with the reform tax rates
    tax_rev_dict["biz"]["C"] = tax.get_biz_tax(
        base_tpi["w"][:T],
        reform_tpi["Y_m"][:T, :],
        reform_tpi["L_m"][:T, :],
        reform_tpi["K_m"][:T, :],
        reform_tpi["p_m"][:T],
        reform_params,
        None,
        "TPI",
    ).sum(axis=-1)
    # Business tax revenue from the reform
    tax_rev_dict["biz"]["D"] = tax.get_biz_tax(
        reform_tpi["w"][:T],
        reform_tpi["Y_m"][:T, :],
        reform_tpi["L_m"][:T, :],
        reform_tpi["K_m"][:T, :],
        reform_tpi["p_m"][:T],
        reform_params,
        None,
        "TPI",
    ).sum(axis=-1)
    pop_weights = base_params.omega[:T, :, :]
    for k in indiv_liab.keys():
        tax_rev_dict["indiv"][k] = (indiv_liab[k] * pop_weights).sum(1).sum(1)
        tax_rev_dict["total"][k] = (
            tax_rev_dict["indiv"][k] + tax_rev_dict["biz"][k]
        )
    results_for_table = {"indiv": {}, "biz": {}, "total": {}}
    for type in ["indiv", "biz", "total"]:
        # Rate change effect
        pct_change1 = (
            (tax_rev_dict[type]["B"] - tax_rev_dict[type]["A"])
            / tax_rev_dict[type]["A"]
        ) * 100
        # Behavior effect
        pct_change2 = (
            (tax_rev_dict[type]["C"] - tax_rev_dict[type]["B"])
            / tax_rev_dict[type]["A"]
        ) * 100
        # Macro effect
        pct_change3 = (
            (tax_rev_dict[type]["D"] - tax_rev_dict[type]["C"])
            / tax_rev_dict[type]["A"]
        ) * 100
        # Dynamic effect (behavior + macro)
        pct_change4 = (
            (tax_rev_dict[type]["D"] - tax_rev_dict[type]["B"])
            / tax_rev_dict[type]["A"]
        ) * 100
        # Total change in tax revenue (rates + behavior + macro)
        pct_change5 = (
            (tax_rev_dict[type]["D"] - tax_rev_dict[type]["A"])
            / tax_rev_dict[type]["A"]
        ) * 100
        pct_change_overall1 = (
            (
                tax_rev_dict[type]["B"][
                    start_index : start_index + num_years
                ].sum()
                - tax_rev_dict[type]["A"][
                    start_index : start_index + num_years
                ].sum()
            )
            / tax_rev_dict[type]["A"][
                start_index : start_index + num_years
            ].sum()
        ) * 100
        pct_change_overall2 = (
            (
                tax_rev_dict[type]["C"][
                    start_index : start_index + num_years
                ].sum()
                - tax_rev_dict[type]["B"][
                    start_index : start_index + num_years
                ].sum()
            )
            / tax_rev_dict[type]["A"][
                start_index : start_index + num_years
            ].sum()
        ) * 100
        pct_change_overall3 = (
            (
                tax_rev_dict[type]["D"][
                    start_index : start_index + num_years
                ].sum()
                - tax_rev_dict[type]["C"][
                    start_index : start_index + num_years
                ].sum()
            )
            / tax_rev_dict[type]["A"][
                start_index : start_index + num_years
            ].sum()
        ) * 100
        pct_change_overall4 = (
            (
                tax_rev_dict[type]["D"][
                    start_index : start_index + num_years
                ].sum()
                - tax_rev_dict[type]["B"][
                    start_index : start_index + num_years
                ].sum()
            )
            / tax_rev_dict[type]["A"][
                start_index : start_index + num_years
            ].sum()
        ) * 100
        pct_change_overall5 = (
            (
                tax_rev_dict[type]["D"][
                    start_index : start_index + num_years
                ].sum()
                - tax_rev_dict[type]["A"][
                    start_index : start_index + num_years
                ].sum()
            )
            / tax_rev_dict[type]["A"][
                start_index : start_index + num_years
            ].sum()
        ) * 100
        if include_overall:
            results_for_table[type][1] = np.append(
                pct_change1[start_index : start_index + num_years],
                pct_change_overall1,
            )
            results_for_table[type][2] = np.append(
                pct_change2[start_index : start_index + num_years],
                pct_change_overall2,
            )
            results_for_table[type][3] = np.append(
                pct_change3[start_index : start_index + num_years],
                pct_change_overall3,
            )
            results_for_table[type][4] = np.append(
                pct_change4[start_index : start_index + num_years],
                pct_change_overall4,
            )
            results_for_table[type][5] = np.append(
                pct_change5[start_index : start_index + num_years],
                pct_change_overall5,
            )
        if include_SS:
            results_for_table[type][1] = np.append(
                results_for_table[type][1], pct_change1[-1]
            )
            results_for_table[type][2] = np.append(
                results_for_table[type][2], pct_change2[-1]
            )
            results_for_table[type][3] = np.append(
                results_for_table[type][3], pct_change3[-1]
            )
            results_for_table[type][4] = np.append(
                results_for_table[type][4], pct_change4[-1]
            )
            results_for_table[type][5] = np.append(
                results_for_table[type][5], pct_change5[-1]
            )
    if full_break_out:
        if include_business_tax:
            table_dict = {
                "Year": year_list,
                # IIT and Payroll Taxes
                "IIT: Pct Change due to tax rates": results_for_table["indiv"][
                    1
                ],
                "IIT: Pct Change due to behavior": results_for_table["indiv"][
                    2
                ],
                "IIT: Pct Change due to macro": results_for_table["indiv"][3],
                "IIT: Overall Pct Change in taxes": results_for_table["indiv"][
                    5
                ],
                # Business Taxes
                "CIT: Pct Change due to tax rates": results_for_table["biz"][
                    1
                ],
                "CIT: Pct Change due to behavior": results_for_table["biz"][2],
                "CIT: Pct Change due to macro": results_for_table["biz"][3],
                "CIT: Overall Pct Change in taxes": results_for_table["biz"][
                    5
                ],
                # All Taxes
                "All: Pct Change due to tax rates": results_for_table["total"][
                    1
                ],
                "All: Pct Change due to behavior": results_for_table["total"][
                    2
                ],
                "All: Pct Change due to macro": results_for_table["total"][3],
                "All: Overall Pct Change in taxes": results_for_table["total"][
                    5
                ],
            }
        else:
            table_dict = {
                "Year": year_list,
                "Pct Change due to tax rates": results_for_table["indiv"][1],
                "Pct Change due to behavior": results_for_table["indiv"][2],
                "Pct Change due to macro": results_for_table["indiv"][3],
                "Overall Pct Change in taxes": results_for_table["indiv"][5],
            }
    else:
        if include_business_tax:
            table_dict = {
                "Year": year_list,
                # 'IIT and Payroll Taxes:':
                # np.ones(results_for_table['indiv'][1].shape[0]) * np.nan,
                "IIT: Pct Change due to tax rates": results_for_table["indiv"][
                    1
                ],
                "IIT: Pct Change due to dynamics": results_for_table["indiv"][
                    4
                ],
                "IIT: Overall Pct Change in taxes": results_for_table["indiv"][
                    5
                ],
                # 'Business Taxes:':
                # np.ones(results_for_table['biz'][1].shape[0]) * np.nan,
                "CIT: Pct Change due to tax rates": results_for_table["biz"][
                    1
                ],
                "CIT: Pct Change due to dynamics": results_for_table["biz"][4],
                "CIT: Overall Pct Change in taxes": results_for_table["biz"][
                    5
                ],
                # 'All Taxes:':
                # np.ones(results_for_table['total'][1].shape[0]) * np.nan,
                "All: Pct Change due to tax rates": results_for_table["total"][
                    1
                ],
                "All: Pct Change due to dynamics": results_for_table["total"][
                    4
                ],
                "All: Overall Pct Change in taxes": results_for_table["total"][
                    5
                ],
            }
        else:
            table_dict = {
                "Year": year_list,
                "Pct Change due to tax rates": results_for_table["indiv"][1],
                "Pct Change due to dynamics": results_for_table["indiv"][4],
                "Overall Pct Change in taxes": results_for_table["indiv"][5],
            }
    # Make df with dict so can use pandas functions
    table_df = (
        pd.DataFrame.from_dict(table_dict, orient="columns")
        .set_index("Year")
        .transpose()
    )
    table_df.reset_index(inplace=True)
    table_df.rename(columns={"index": "Variable"}, inplace=True)
    table = save_return_table(table_df, table_format, path)

    return table


def model_fit_table(
    targets_dict,
    params,
    tpi_output,
    t=0,
    table_format=None,
    path=None,
):
    """
    Creates a table summarizing the model fit.

    Args:
        targets_dict (dict): maps each parameter name to a one-item
            dict ``{target_description: data_value}``, e.g.::

                {
                    'Gini coefficient of wealth': 0.82,
                    'Investment rate (I/K)': 0.07,
                    'Gini coefficient of income': 0.55,
                }

        params (OG-Core Specifications class): model parameters object
        tpi_output (dict): output dictionary returned by ``TPI.run_TPI``.
            The distributional moments are computed from the means by
            age and lifetime income group. With
            ``household_solver = "egm"`` they leave out dispersion
            within those groups and are labeled "(age-type means)";
            ``tpi_output["inequality"]`` holds measures over the full
            distribution of households.
        t (int): period index used for model moment calculations.
            Defaults to ``0`` (first period of the transition path).
            Pass ``-1`` to use the last period, which approximates
            steady-state values.
        table_format (string): format to return table in: ``'csv'``,
            ``'tex'``, ``'excel'``, ``'json'``; if ``None`` a
            DataFrame is returned
        path (string): path to save table to

    Returns:
        table (various): table as a DataFrame, formatted string, or
            ``None`` if saved to disk

    """
    # Ordered groups and the moment descriptions belonging to each
    MOMENT_GROUPS = [
        (
            "Macroeconomic moments",
            [
                r"Investment rate $(I/K)$",
                r"Capital-Output ratio $(K/Y)$",
                r"Consumption-Output ratio $(C/Y)$",
                r"Savings rate $(B/Y)$",
                r"Interest rate $(r)$",
                r"Capital share of output",
                r"Labor share of output",
            ],
        ),
        (
            "Fiscal moments",
            [
                r"Revenue to GDP ratio $(T/Y)$",
                r"Gov't consumption to GDP ratio $(G/Y)$",
                r"Pension outlays to GDP ratio $(Pension/Y)$",
                r"Infrastructure spending to GDP ratio $(I_g/Y)$",
                r"Debt to GDP ratio $(D/Y)$",
            ],
        ),
        (
            "Distributional moments",
            [
                "Gini coefficient, wealth",
                "Gini coefficient, income",
                "Gini coefficient, after-tax income",
            ],
        ),
        (
            "Demographic moments",
            [
                r"Fraction 65+",
                r"Pop growth rate",
            ],
        ),
    ]

    # Compute model moments for all entries in targets_dict
    computed = {}
    for moment, data_val in targets_dict.items():
        target_desc = moment

        # Macroeconomic moments
        if target_desc == r"Investment rate $(I/K)$":
            model_val = tpi_output["I"][t] / tpi_output["K"][t]
        elif target_desc == r"Capital-Output ratio $(K/Y)$":
            model_val = tpi_output["K"][t] / tpi_output["Y"][t]
        elif target_desc == r"Consumption-Output ratio $(C/Y)$":
            model_val = tpi_output["C"][t] / tpi_output["Y"][t]
        elif target_desc == r"Savings rate $(B/Y)$":
            model_val = tpi_output["B"][t] / tpi_output["Y"][t]
        elif target_desc == r"Interest rate $(r)$":
            model_val = tpi_output["r"][t]
        elif target_desc == r"Capital share of output":
            model_val = (
                1
                - tpi_output["w"][t] * tpi_output["L"][t] / tpi_output["Y"][t]
            )
        elif target_desc == r"Labor share of output":
            model_val = (
                tpi_output["w"][t] * tpi_output["L"][t] / tpi_output["Y"][t]
            )
        # Fiscal moments
        elif target_desc == r"Revenue to GDP ratio $(T/Y)$":
            model_val = tpi_output["total_tax_revenue"][t] / tpi_output["Y"][t]
        elif target_desc == r"Gov't consumption to GDP ratio $(G/Y)$":
            model_val = tpi_output["G"][t] / tpi_output["Y"][t]
        elif target_desc == r"Pension outlays to GDP ratio $(Pension/Y)$":
            model_val = (
                tpi_output["agg_pension_outlays"][t] / tpi_output["Y"][t]
            )
        elif target_desc == r"Infrastructure spending to GDP ratio $(I_g/Y)$":
            model_val = tpi_output["I_g"][t] / tpi_output["Y"][t]
        elif target_desc == r"Debt to GDP ratio $(D/Y)$":
            model_val = tpi_output["D"][t] / tpi_output["Y"][t]
        # Distributional moments
        elif target_desc == "Gini coefficient, wealth":
            dist = tpi_output["b_sp1"][t]
            pop_weights = params.omega[t]
            pop_weights = pop_weights / pop_weights.sum()
            ineq = Inequality(
                dist, pop_weights, params.lambdas, params.S, params.J
            )
            model_val = ineq.gini()
        elif target_desc == "Gini coefficient, income":
            dist = tpi_output["before_tax_income"][t]
            pop_weights = params.omega[t]
            pop_weights = pop_weights / pop_weights.sum()
            ineq = Inequality(
                dist, pop_weights, params.lambdas, params.S, params.J
            )
            model_val = ineq.gini()
        elif target_desc == "Gini coefficient, after-tax income":
            dist = (
                tpi_output["before_tax_income"][t]
                - tpi_output["hh_net_taxes"][t]
            )
            pop_weights = params.omega[t]
            pop_weights = pop_weights / pop_weights.sum()
            ineq = Inequality(
                dist, pop_weights, params.lambdas, params.S, params.J
            )
            model_val = ineq.gini()
        # Demographic moments
        elif target_desc == r"Fraction 65+":
            idx_65 = max(0, 65 - params.starting_age)
            omega_t = params.omega[t]
            model_val = omega_t[idx_65:].sum() / omega_t.sum()
        elif target_desc == r"Pop growth rate":
            # g_n[t] is now growth from period t to t+1; the boundary
            # growth into period 0 lives in g_n_preTP. Report the growth
            # into period t so this stays calendar-aligned with the
            # omega[t]-based moments above.
            model_val = params.g_n_preTP if t == 0 else params.g_n[t - 1]
        else:
            model_val = np.nan

        computed[target_desc] = (data_val, model_val)

    # Build the grouped table; skip any group with no matching moments
    all_grouped = {m for _, moments in MOMENT_GROUPS for m in moments}
    table_dict = {"Moment": [], "Data": [], "Model": []}

    # With household_solver = "egm", the distributional moments leave
    # out the dispersion within age and lifetime income groups
    flag_cell_means = "inequality" in tpi_output

    for group_name, group_moments in MOMENT_GROUPS:
        group_entries = [m for m in group_moments if m in computed]
        if not group_entries:
            continue
        # Group header row (no data values)
        table_dict["Moment"].append(group_name)
        table_dict["Data"].append(np.nan)
        table_dict["Model"].append(np.nan)
        # Indented moment rows
        for m in group_entries:
            data_val, model_val = computed[m]
            if flag_cell_means and group_name == "Distributional moments":
                m = f"{m} ({_CELL_MEANS.lower()})"
            table_dict["Moment"].append(f"  {m}")
            table_dict["Data"].append(data_val)
            table_dict["Model"].append(model_val)

    # Append any moments not belonging to a known group
    for target_desc, (data_val, model_val) in computed.items():
        if target_desc not in all_grouped:
            table_dict["Moment"].append(target_desc)
            table_dict["Data"].append(data_val)
            table_dict["Model"].append(model_val)

    table_df = pd.DataFrame.from_dict(table_dict)
    table = save_return_table(table_df, table_format, path, precision=4)

    return table
