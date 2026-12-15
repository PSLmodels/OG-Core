"""
------------------------------------------------------------------------
Functions for taxes in the steady state and along the transition path.
------------------------------------------------------------------------
"""

# Packages
import numpy as np
from ogcore import utils, pensions
from ogcore.txfunc import get_tax_rates

"""
------------------------------------------------------------------------
    Functions
------------------------------------------------------------------------
"""


def ETR_wealth(b, h_wealth, m_wealth, p_wealth, tax_filer):
    r"""
    Calculates the effective tax rate on wealth.

    .. math::
        \tau_{t}^{etr,w} =
        p^{w}\left(\frac{h^{w}b_{j,s,t}}{h^{w}b_{j,s,t} + m^{w}}\right)

    Args:
        b (Numpy array): savings
        h_wealth (scalar): parameter of wealth tax function
        p_wealth (scalar): parameter of wealth tax function
        m_wealth (scalar): parameter of wealth tax function
        tax_filer (Numpy array): array indicating tax filer status

    Returns:
        tau_w (Numpy array): effective tax rate on wealth, size = SxJ

    """
    tau_w = (p_wealth * h_wealth * b) / (h_wealth * b + m_wealth)

    tau_w = tau_w * tax_filer
    # TODO: figure out how to handle non-filers wih diff j and over time path

    return tau_w


def MTR_wealth(b, h_wealth, m_wealth, p_wealth, tax_filer):
    r"""
    Calculates the marginal tax rate on wealth from the wealth tax.

    .. math::
        \tau^{mtrw}_{t} = \tau^{etr,w}_{t}
        \left[2 - \left(\frac{h^w b_{j,s,t}}{h^w b_{j,s,t} + m^w}\right)\right]

    Args:
        b (Numpy array): savings
        h_wealth (scalar): parameter of wealth tax function
        p_wealth (scalar): parameter of wealth tax function
        m_wealth (scalar): parameter of wealth tax function
        tax_filer (Numpy array): array indicating tax filer status

    Returns:
        tau_prime (Numpy array): marginal tax rate on wealth, size = SxJ

    """
    tau_prime = ETR_wealth(b, h_wealth, m_wealth, p_wealth, tax_filer) * 2 - (
        (h_wealth**2 * p_wealth * b**2) / ((b * h_wealth + m_wealth) ** 2)
    )
    tau_prime = tau_prime * tax_filer
    # TODO: figure out how to handle non-filers in TPI when j is None

    return tau_prime


def ETR_income(
    r,
    w,
    b,
    n,
    factor,
    e,
    etr_params,
    labor_noncompliance_rate,
    capital_noncompliance_rate,
    tax_filer,
    p,
):
    """
    Calculates effective personal income tax rate.

    Args:
        r (array_like): real interest rate
        w (array_like): real wage rate
        b (Numpy array): savings
        n (Numpy array): labor supply
        factor (scalar): scaling factor converting model units to
            dollars
        e (Numpy array): effective labor units
        etr_params (list): list of effective tax rate function
            parameters or nonparametric function
        labor_noncompliance_rate (Numpy array): income tax noncompliance
            rate for labor income
        capital_noncompliance_rate (Numpy array): income tax
            noncompliance rate for capital income
        tax_filer (Numpy array): array indicating tax filer status
        p (OG-Core Specifications object): model parameters

    Returns:
        tau (Numpy array): effective tax rate on total income

    """
    X = (w * e * n) * factor
    Y = (r * b) * factor
    noncompliance_rate = (
        (X * labor_noncompliance_rate) + (Y * capital_noncompliance_rate)
    ) / (X + Y)

    tau = get_tax_rates(
        etr_params, X, Y, None, p.tax_func_type, "etr", for_estimation=False
    )

    tau = tau * (1 - noncompliance_rate) * tax_filer

    return tau


def MTR_income(
    r,
    w,
    b,
    n,
    factor,
    mtr_capital,
    e,
    etr_params,
    mtr_params,
    noncompliance_rate,
    tax_filer,
    p,
):
    r"""
    Generates the marginal tax rate on labor income for households.

    Args:
        r (array_like): real interest rate
        w (array_like): real wage rate
        b (Numpy array): savings
        n (Numpy array): labor supply
        factor (scalar): scaling factor converting model units to
            dollars
        mtr_capital (bool): whether to compute the marginal tax rate on
            capital income or labor income
        e (Numpy array): effective labor units
        etr_params (list): list of effective tax rate function
            parameters or nonparametric function
        mtr_params (list): list of marginal tax rate function
            parameters or nonparametric function
        noncompliance_rate (Numpy array): income tax noncompliance rate
        tax_filer (Numpy array): array indicating tax filer status
        p (OG-Core Specifications object): model parameters

    Returns:
        tau (Numpy array): marginal tax rate on income source

    """
    X = (w * e * n) * factor
    Y = (r * b) * factor

    if p.analytical_mtrs:
        tau = get_tax_rates(
            etr_params,
            X,
            Y,
            None,
            p.tax_func_type,
            "mtr",
            p.analytical_mtrs,
            mtr_capital,
            for_estimation=False,
        )
    else:
        tau = get_tax_rates(
            mtr_params,
            X,
            Y,
            None,
            p.tax_func_type,
            "mtr",
            p.analytical_mtrs,
            mtr_capital,
            for_estimation=False,
        )

    tau = tau * (1 - noncompliance_rate) * tax_filer

    return tau


def get_biz_tax(w, Y, L, K, p_m, p, m, method):
    r"""
    Finds total business income tax revenue.

    .. math::
        R_{t}^{b} = \sum_{m=1}^{M}\tau_{m,t}^{b}(Y_{m,t} - w_{t}L_{m,t}) -
        \tau_{m,t}^{b}\delta_{m,t}^{\tau}K_{m,t}^{\tau}
        - \tau^{inv}_{m,t}I_{m,t}

    Args:
        w (array_like): wage
        Y (array_like): aggregate output for each industry
        L (array_like): aggregate labor demand for each industry
        K (array_like): aggregate capital demand for each industry
        p_m (array_like): output prices
        p (OG-Core Specifications object): model parameters
        m (int or None): index for production industry, if None, then
            compute for all industries
    Returns:
        business_revenue (array_like): aggregate business tax revenue

    """
    if m is not None:
        if method == "SS":
            delta_tau = p.delta_tau[-1, m]
            tau_b = p.tau_b[-1, m]
            tau_inv = p.inv_tax_credit[-1, m]
            price = p_m[m]
            Inv = p.delta * K[m]  # compute gross investment
        else:
            delta_tau = p.delta_tau[: p.T, m].reshape(p.T)
            tau_b = p.tau_b[: p.T, m].reshape(p.T)
            tau_inv = p.inv_tax_credit[: p.T, m].reshape(p.T)
            price = p_m[: p.T, m].reshape(p.T)
            w = w.reshape(p.T)
            Inv = p.delta * K
    else:
        if method == "SS":
            delta_tau = p.delta_tau[-1, :]
            tau_b = p.tau_b[-1, :]
            tau_inv = p.inv_tax_credit[-1, :]
            price = p_m
            Inv = p.delta * K
        else:
            delta_tau = p.delta_tau[: p.T, :].reshape(p.T, p.M)
            tau_b = p.tau_b[: p.T, :].reshape(p.T, p.M)
            tau_inv = p.inv_tax_credit[: p.T, :].reshape(p.T, p.M)
            price = p_m[: p.T, :].reshape(p.T, p.M)
            w = w.reshape(p.T, 1)
            Inv = p.delta * K

    business_revenue = (
        tau_b * (price * Y - w * L) - tau_b * delta_tau * K - tau_inv * Inv
    )
    return business_revenue


def net_taxes(
    r,
    w,
    b,
    n,
    bq,
    factor,
    tr,
    ubi,
    theta,
    t,
    j,
    shift,
    method,
    e,
    etr_params,
    p,
    ndc_rates=None,
    inc_pay_tax_liab=None,
    w_tax_liab=None,
):
    """
    Calculate net taxes paid for each household.

    Args:
        r (array_like): real interest rate
        w (array_like): real wage rate
        b (Numpy array): savings
        n (Numpy array): labor supply
        bq (Numpy array): bequests received
        factor (scalar): scaling factor converting model units to
            dollars
        tr (Numpy array): government transfers to the household
        ubi (Numpy array): universal basic income payments to households
        theta (Numpy array): social security replacement rate value for
            lifetime income group j
        t (int): time period
        j (int): index of lifetime income group
        shift (bool): whether computing for periods 0--s or 1--(s+1),
            =True for 1--(s+1)
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        e (Numpy array): effective labor units
        etr_params (list): list of effective tax rate function parameters
        p (OG-Core Specifications object): model parameters
        ndc_rates (NDCRates): calendar paths of the NDC credited and
            discount rates (``pensions.ndc_rates_path``); None for the
            steady-state rates
        inc_pay_tax_liab (Numpy array): income and payroll tax liability
            of each household, if already computed (with idiosyncratic
            shocks, the mean over each age and type's distribution);
            computed from b, n and e if None
        w_tax_liab (Numpy array): wealth tax liability of each
            household, if already computed; computed from b if None

    Returns:
        net_tax (Numpy array): net taxes paid for each household

    """
    if inc_pay_tax_liab is None:
        T_I = income_tax_liab(
            r, w, b, n, factor, t, j, method, e, etr_params, p
        )
    else:
        T_I = inc_pay_tax_liab
    pension = pensions.pension_amount(
        r, w, n, ndc_rates, theta, t, j, shift, method, e, factor, p
    )
    T_BQ = bequest_tax_liab(r, b, bq, t, j, method, p)
    if w_tax_liab is None:
        T_W = wealth_tax_liab(r, b, t, j, method, p)
    else:
        T_W = w_tax_liab
    # print("Net taxes shapes = ", T_I.shape, pension.shape,
    #        T_BQ.shape, T_W.shape)
    net_tax = T_I - pension + T_BQ + T_W - tr - ubi

    return net_tax


def _tau_payroll_by_age(p):
    """
    The payroll tax rate ``p.tau_payroll`` and whether it varies by age.

    ``Specifications`` builds ``tau_payroll`` as a (T + S) x S x J
    array by period, age, and lifetime income group, since
    ``pension_regimes`` may set the rate by birth cohort. With no such
    regime the rate is the same at every age in a period, and it is
    then returned as an array by period and group, the form in which
    it was stored before it could vary by age (and the form a caller
    may still set by hand).

    The result is cached on ``p`` and recomputed only when
    ``tau_payroll`` is reassigned (compared by identity, so changing
    the array's elements in place is not detected).

    Args:
        p (OG-Core Specifications object): model parameters

    Returns:
        (tuple): the rates (by period, age, and group if they vary by
            age; otherwise by period and group) and whether they vary
            by age
    """
    source = p.tau_payroll
    cached = getattr(p, "_tau_payroll_cache", None)
    if cached is not None and cached[0] is source:
        return cached[1], cached[2]
    rates = np.asarray(source, dtype=float)
    by_age = rates.ndim == 3
    if by_age and np.all(rates == rates[:, :1, :]):
        rates, by_age = rates[:, 0, :], False
    p._tau_payroll_cache = (source, rates, by_age)
    return rates, by_age


def payroll_tax_rate(p, t, j, method, length=None, hh_ndim=1):
    """
    The payroll tax rate ``tau_payroll`` that applies to the households
    a calculation covers.

    The rate may vary by model period, age, and lifetime income group
    (``pension_regimes`` can set it by birth cohort, so that, for
    example, workers above some age when a reform begins keep the old
    rate). The households covered are identified in the same way as
    in ``income_tax_liab`` and ``household.FOC_labor``:

    * ``method`` 'SS': the steady state, which has a single rate for
      each income group (the final period of the time path)
    * ``method`` 'TPI_scalar': the household in its last period of
      life in model period 0
    * ``method`` 'TPI' and ``hh_ndim`` 1: one household over the
      ``length`` remaining periods of its life starting in period
      ``t``, so that it is age S - length in period ``t``; its rates
      run down a diagonal of the period-by-age array
    * ``method`` 'TPI' and ``hh_ndim`` 2 or 3: households of every age
      in each of the ``length`` periods from ``t``

    Args:
        p (OG-Core Specifications object): model parameters
        t (int): first model period (used with method 'TPI')
        j (int or None): index of lifetime income group, None for all
        method (str): 'SS', 'TPI', or 'TPI_scalar'
        length (int): number of periods (used with method 'TPI')
        hh_ndim (int): number of dimensions of the household arrays
            (savings, labor supply) the rate will multiply

    Returns:
        tau_payroll (scalar or Numpy array): the rate, shaped to
            broadcast against the household arrays: for method 'TPI',
            length ``length`` (one household), ``length`` x 1 or
            ``length`` x S (one group, every age), or ``length`` x 1 x J
            or ``length`` x S x J (every group and age); for the other
            methods, a scalar (one group) or length J
    """
    rates, by_age = _tau_payroll_by_age(p)
    js = slice(None) if j is None else j
    if method == "SS":
        return rates[-1, -1, js] if by_age else rates[-1, js]
    if method == "TPI_scalar":
        return rates[0, -1, js] if by_age else rates[0, js]
    if not by_age:
        tau_payroll = rates[t : t + length, js]
        if hh_ndim == 3 and j is None:
            tau_payroll = tau_payroll.reshape(length, 1, p.J)
        elif hh_ndim == 2:
            tau_payroll = tau_payroll.reshape(tau_payroll.shape[0], 1)
        return tau_payroll
    if hh_ndim == 1 and j is not None:
        # one household: age S - length in period t, and a period
        # older in each period after it; periods beyond the end of the
        # path read the final (steady-state) period
        steps = np.arange(length)
        periods = np.minimum(t + steps, rates.shape[0] - 1)
        return rates[periods, p.S - length + steps, j]
    return rates[t : t + length, :, js]


def income_tax_liab(r, w, b, n, factor, t, j, method, e, etr_params, p):
    """
    Calculate income and payroll tax liability for each household

    Args:
        r (array_like): real interest rate
        w (array_like): real wage rate
        b (Numpy array): savings
        n (Numpy array): labor supply
        factor (scalar): scaling factor converting model units to
            dollars
        t (int): time period
        j (int): index of lifetime income group
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        e (Numpy array): effective labor units
        etr_params (list): effective tax rate function parameters
        p (OG-Core Specifications object): model parameters

    Returns:
        T_I (Numpy array): total income and payroll taxes paid for each
            household

    """
    if j is not None:
        if method == "TPI":
            length = r.shape[0]
            if b.ndim == 2:
                r = r.reshape(r.shape[0], 1)
                w = w.reshape(w.shape[0], 1)
                labor_income_tax_compliance_rate = (
                    p.labor_income_tax_noncompliance_rate[
                        t : t + length, j
                    ].reshape(length, 1)
                )
                capital_income_tax_compliance_rate = (
                    p.capital_income_tax_noncompliance_rate[
                        t : t + length, j
                    ].reshape(length, 1)
                )
                tax_filer = p.income_tax_filer[t : t + length, j].reshape(
                    length, 1
                )
            else:
                labor_income_tax_compliance_rate = (
                    p.labor_income_tax_noncompliance_rate[t : t + length, j]
                )
                capital_income_tax_compliance_rate = (
                    p.capital_income_tax_noncompliance_rate[t : t + length, j]
                )
                tax_filer = p.income_tax_filer[t : t + length, j]
            tau_payroll = payroll_tax_rate(p, t, j, method, length, b.ndim)
        elif method == "TPI_scalar":
            labor_income_tax_compliance_rate = (
                p.labor_income_tax_noncompliance_rate[0, j]
            )
            capital_income_tax_compliance_rate = (
                p.capital_income_tax_noncompliance_rate[0, j]
            )
            tax_filer = p.income_tax_filer[0, j]
            tau_payroll = payroll_tax_rate(p, t, j, method)
        else:
            labor_income_tax_compliance_rate = (
                p.labor_income_tax_noncompliance_rate[-1, j]
            )
            capital_income_tax_compliance_rate = (
                p.capital_income_tax_noncompliance_rate[-1, j]
            )
            tax_filer = p.income_tax_filer[-1, j]
            tau_payroll = payroll_tax_rate(p, t, j, method)
    else:
        if method == "TPI":
            r = utils.to_timepath_shape(r)
            w = utils.to_timepath_shape(w)
            length = r.shape[0]
            labor_income_tax_compliance_rate = (
                p.labor_income_tax_noncompliance_rate[
                    t : t + length, :
                ].reshape(length, 1, p.J)
            )
            capital_income_tax_compliance_rate = (
                p.capital_income_tax_noncompliance_rate[
                    t : t + length, :
                ].reshape(length, 1, p.J)
            )
            tax_filer = p.income_tax_filer[t : t + length, :].reshape(
                length, 1, p.J
            )
            tau_payroll = payroll_tax_rate(p, t, None, method, length, 3)
        elif method == "TPI_scalar":
            labor_income_tax_compliance_rate = (
                p.labor_income_tax_noncompliance_rate[0, :]
            )
            capital_income_tax_compliance_rate = (
                p.capital_income_tax_noncompliance_rate[0, :]
            )
            tax_filer = p.income_tax_filer[0, :]
            tau_payroll = payroll_tax_rate(p, t, None, method)
        else:
            labor_income_tax_compliance_rate = (
                p.labor_income_tax_noncompliance_rate[-1, :]
            )
            capital_income_tax_compliance_rate = (
                p.capital_income_tax_noncompliance_rate[-1, :]
            )
            tax_filer = p.income_tax_filer[-1, :]
            tau_payroll = payroll_tax_rate(p, t, None, method)
    income = r * b + w * e * n
    labor_income = w * e * n

    T_I = (
        ETR_income(
            r,
            w,
            b,
            n,
            factor,
            e,
            etr_params,
            labor_income_tax_compliance_rate,
            capital_income_tax_compliance_rate,
            tax_filer,
            p,
        )
        * income
    )

    # Linear payroll tax, with a rate that may vary over time, by age
    # (when pension_regimes set it by birth cohort), and by lifetime
    # income group j (see payroll_tax_rate)
    T_P = tau_payroll * labor_income

    income_payroll_tax_liab = T_I + T_P

    return income_payroll_tax_liab


def wealth_tax_liab(r, b, t, j, method, p):
    """
    Calculate wealth tax liability for each household.

    Args:
        r (array_like): real interest rate
        b (Numpy array): savings
        t (int): time period
        j (int): index of lifetime income group
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        p (OG-Core Specifications object): model parameters

    Returns:
        T_W (Numpy array): wealth tax liability for each household

    """
    if j is not None:
        if method == "TPI":
            if b.ndim == 2:
                r = r.reshape(r.shape[0], 1)
            tax_filer = p.wealth_tax_filer[:, j]  # TODO check this
        else:
            tax_filer = p.wealth_tax_filer[-1, j]
    else:
        if method == "TPI":
            r = utils.to_timepath_shape(r)
            tax_filer = p.wealth_tax_filer[:, :]
        elif method == "TPI_scalar":
            tax_filer = p.tax_filer[t, :]
        elif method == "SS":
            tax_filer = p.wealth_tax_filer[-1, :]

    if method == "SS":
        T_W = (
            ETR_wealth(
                b, p.h_wealth[-1], p.m_wealth[-1], p.p_wealth[-1], tax_filer
            )
            * b
        )
    elif method == "TPI":
        length = r.shape[0]
        if len(b.shape) == 1:
            T_W = (
                ETR_wealth(
                    b,
                    p.h_wealth[t : t + length],
                    p.m_wealth[t : t + length],
                    p.p_wealth[t : t + length],
                    tax_filer[t : t + length],
                )
                * b
            )
        elif len(b.shape) == 2:
            T_W = (
                ETR_wealth(
                    b,
                    p.h_wealth[t : t + length],
                    p.m_wealth[t : t + length],
                    p.p_wealth[t : t + length],
                    tax_filer[t : t + length],
                )
                * b
            )
        else:
            T_W = (
                ETR_wealth(
                    b,
                    p.h_wealth[t : t + length].reshape(length, 1, 1),
                    p.m_wealth[t : t + length].reshape(length, 1, 1),
                    p.p_wealth[t : t + length].reshape(length, 1, 1),
                    tax_filer[t : t + length, :].reshape(length, 1, p.J),
                )
                * b
            )
    elif method == "TPI_scalar":
        T_W = (
            ETR_wealth(
                b, p.h_wealth[0], p.m_wealth[0], p.p_wealth[0], tax_filer
            )
            * b
        )

    return T_W


def bequest_tax_liab(r, b, bq, t, j, method, p):
    """
    Calculate liability due from taxes on bequests for each household.

    Args:
        r (array_like): real interest rate
        b (Numpy array): savings
        bq (Numpy array): bequests received
        t (int): time period
        j (int): index of lifetime income group
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        p (OG-Core Specifications object): model parameters

    Returns:
        T_BQ (Numpy array): bequest tax liability for each household

    """
    if j is not None:
        lambdas = p.lambdas[j]
        if method == "TPI":
            if b.ndim == 2:
                r = r.reshape(r.shape[0], 1)
    else:
        lambdas = np.transpose(p.lambdas)
        if method == "TPI":
            r = utils.to_timepath_shape(r)

    if method == "SS":
        T_BQ = p.tau_bq[-1] * bq
    elif method == "TPI":
        length = r.shape[0]
        if len(b.shape) == 1:
            T_BQ = p.tau_bq[t : t + length] * bq
        elif len(b.shape) == 2:
            T_BQ = p.tau_bq[t : t + length].reshape(length, 1) * bq / lambdas
        else:
            T_BQ = p.tau_bq[t : t + length].reshape(length, 1, 1) * bq
    elif method == "TPI_scalar":
        # The above methods won't work if scalars are used.  This option
        # is only called by the SS_TPI_firstdoughnutring function in TPI.
        T_BQ = p.tau_bq[0] * bq

    return T_BQ


def cons_tax_liab(c, p_i, p, method="SS"):
    """
    Calculates consumption tax liability for each household.

    Args:
        c (numpy.ndarray): Consumption array. Dimensions depend on the method:
            - If method == "SS": shape (I, S, J)
            - If method != "SS": shape (T, I, S, J)
        p_i (numpy.ndarray): Array of consumption tax rates by good.
            Shape (I,) or (T, I).
        p (OG-Core Specifications object): Model parameters, including
            tax rates and dimensions.
        method (str, optional): Indicates whether calculation is for
            steady-state ('SS') or transition path ('TPI').
            Default is 'SS'.

    Returns:
        c_tax (numpy.ndarray): Consumption tax liability for each household.
            - If method == "SS": shape (S, J)
            - If method != "SS": shape (T, S, J)
    """
    if method == "SS":
        c_tax = ((p.tau_c[-1, :] * p_i).reshape(p.I, 1, 1) * c).sum(axis=0)
    else:
        c_tax = (
            (p.tau_c[: p.T, :] * p_i[: p.T, :]).reshape(p.T, p.I, 1, 1) * c
        ).sum(axis=1)

    return c_tax
