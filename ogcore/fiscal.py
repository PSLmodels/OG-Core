"""
------------------------------------------------------------------------

Fiscal policy functions for unbalanced budgeting. In particular, some
functions require time-path calculation.

------------------------------------------------------------------------
"""

# Packages
import numpy as np

"""
------------------------------------------------------------------------
    Functions
------------------------------------------------------------------------
"""


def D_G_path(r, dg_fixed_values, p, fdc_fund_revenue=0.0, p_g=None, p_Ig=None):
    r"""
    Calculate the time paths of debt and government spending

    .. math::
        \begin{split}
            &e^{g_y}\left(1 + \tilde{g}_{n,t+1}\right)\hat{D}_{t+1}
            + \hat{Rev}_t + \hat{\Psi}_t - \hat{\Phi}_t
            = (1 + r_{gov,t})\hat{D}_t
            + p_{g,t}\hat{G}_t + p_{I_g,t}\hat{I}_{g,t}
            + \hat{TR}_t + \hat{UBI}_t \quad\forall t \\
            &p_{g,t}\hat{G}_t = g_{g,t}\:\alpha_{g}\: \hat{Y}_t \\
            &\text{where}\quad g_{g,t} =
            \begin{cases}
            1 \quad\text{if}\quad t < T_{G1} \\
            \frac{e^{g_y}(1+\tilde{g}_{n,t+1})[\rho_{d}\alpha_{D}
            \hat{Y}_{t}+(1-\rho_{d})\hat{D}_{t}]-(1+r_{gov,t})
            \hat{D}_{t}-p_{I_g,t}\hat{I}_{g,t}-\hat{TR}_{t}-\hat{UBI}_t
            +\hat{Rev}_{t}}{\alpha_g \hat{Y}_t}
            \quad\text{if}\quad T_{G1}\leq t<T_{G2} \\
            \frac{e^{g_y}(1+\tilde{g}_{n,t+1})\alpha_{D}\hat{Y}_{t}
            -(1+r_{gov,t})\hat{D}_{t}-p_{I_g,t}\hat{I}_{g,t}-\hat{TR}_{t}
            -\hat{UBI}_t+\hat{Rev}_{t}}{\alpha_g \hat{Y}_t}
            \quad\text{if}\quad t \geq T_{G2}
            \end{cases} \\
            &\text{and}\quad g_{tr,t} = 1 \quad\forall t \\
            &e^{g_y}\bigl[1+\tilde{g}_{n,t+1}\bigr]\hat{D}^{f}_{t+1}
            = \hat{D}^{f}_{t} + \zeta_{D}\Bigl(e^{g_y}
            \bigl[1+\tilde{g}_{n,t+1}\bigr]\hat{D}_{t+1}
            - \hat{D}_{t}\Bigr) \quad\forall t
        \end{split}

    Args:
        r (Numpy array): interest rate on private capital over the
            time path
        dg_fixed_values (tuple): (Y, total_tax_revenue,
            agg_pension_outlays, UBI_outlays, TR, I_g, foreign_aid,
            Gbaseline, D0_baseline) values of variables that are taken
            as given in the government budget constraint, where
            Gbaseline is government spending over the time path in the
            baseline equilibrium (used only if baseline_spending=True)
            and D0_baseline is initial debt in the baseline equilibrium
            (used only if baseline=False)
        p (OG-Core Specifications object): model parameters
        fdc_fund_revenue (scalar or array_like): net payment from the
            funded defined contribution fund's reserve to the
            government over the time path, $\hat{\Psi}_t -
            \hat{\Phi}_t$: before ``tG1`` the reserve above its
            ceiling, in period ``tG1 - 1`` the whole remaining balance
            (negative for a deficit the government covers), and from
            ``tG1`` on the spread (not tax revenue); it enters the
            budget constraint wherever tax revenue $\hat{Rev}_t$ does
        p_g (array_like): price of the government consumption good
            over the time path, $p_{g,t}$; None (the default) means one
            in every period, as when the numeraire good supplies all of it
        p_Ig (array_like): price of the public infrastructure
            investment good over the time path, $p_{I_g,t}$; None (the
            default) means one in every period

    Returns:
        (tuple): fiscal variable path output:

            * D (Numpy array): government debt over the time path
            * G (Numpy array): government spending over the time path
            * D_d (Numpy array): domestic held government debt over the
                time path
            * D_f (Numpy array): foreign held government debt over the
                time path
            * new_borrowing_f: new borrowing from foreigners

    """
    (
        Y,
        total_tax_revenue,
        agg_pension_outlays,
        UBI_outlays,
        TR,
        I_g,
        foreign_aid,
        Gbaseline,
        D0_baseline,
    ) = dg_fixed_values
    p_g = np.ones(p.T) if p_g is None else np.asarray(p_g)[: p.T]
    p_Ig = np.ones(p.T) if p_Ig is None else np.asarray(p_Ig)[: p.T]
    # FDC fund revenue is not tax revenue, but it enters the budget
    # constraint in the same way
    total_tax_revenue = np.asarray(total_tax_revenue, dtype=float).copy()
    total_tax_revenue[: p.T] += np.broadcast_to(
        np.asarray(fdc_fund_revenue, dtype=float), (p.T,)
    )

    growth = (1 + np.append(p.g_n_preTP, p.g_n[: p.T])) * np.exp(p.g_y)

    D = np.zeros(p.T + 1)
    if p.baseline:
        D[0] = p.initial_debt_ratio * Y[0]
    else:
        D[0] = D0_baseline

    if p.baseline_spending:
        G = p.alpha_bs_G[: p.T] * Gbaseline[: p.T]
    else:
        # alpha_G is a share of GDP in value, so the quantity of the
        # government consumption good is that value over its price
        G = p.alpha_G[: p.T] * Y[: p.T] / p_g

    if p.budget_balance:
        D = np.zeros(p.T + 1)
        G = p.alpha_G[: p.T] * Y[: p.T] / p_g
        D_f = np.zeros(p.T)
        D_d = np.zeros(p.T)
        r_gov = get_r_gov(r[: p.T], np.zeros(p.T), p, method="TPI")
        new_borrowing = np.zeros(p.T)
        debt_service = np.zeros(p.T)
        new_borrowing_f = np.zeros(p.T)
    else:
        t = 1
        r_gov = np.zeros_like(r)
        r_gov[0] = get_r_gov(r[0], D[0] / Y[0], p, method="scalar", t=0)
        while t < p.T - 1:
            D[t] = (1 / growth[t]) * (
                (1 + r_gov[t - 1]) * D[t - 1]
                + p_g[t - 1] * G[t - 1]
                + p_Ig[t - 1] * I_g[t - 1]
                + TR[t - 1]
                + UBI_outlays[t - 1]
                + agg_pension_outlays[t - 1]
                - total_tax_revenue[t - 1]
                - foreign_aid[t - 1]
            )
            r_gov[t] = get_r_gov(r[t], D[t] / Y[t], p, method="scalar", t=t)
            if (t >= p.tG1) and (t < p.tG2):
                G[t] = (
                    growth[t + 1]
                    * (p.rho_G * p.debt_ratio_ss * Y[t] + (1 - p.rho_G) * D[t])
                    - (1 + r_gov[t]) * D[t]
                    + total_tax_revenue[t]
                    + foreign_aid[t]
                    - agg_pension_outlays[t]
                    - p_Ig[t - 1] * I_g[t - 1]
                    - TR[t]
                    - UBI_outlays[t]
                ) / p_g[t]
            elif t >= p.tG2:
                G[t] = (
                    growth[t + 1] * (p.debt_ratio_ss * Y[t])
                    - (1 + r_gov[t]) * D[t]
                    + total_tax_revenue[t]
                    + foreign_aid[t]
                    - agg_pension_outlays[t]
                    - p_Ig[t - 1] * I_g[t - 1]
                    - TR[t]
                    - UBI_outlays[t]
                ) / p_g[t]
            t += 1

        # in final period, growth rate has stabilized, so we can replace
        # growth[t+1] with growth[t]
        t = p.T - 1
        D[t] = (1 / growth[t]) * (
            (1 + r_gov[t - 1]) * D[t - 1]
            + p_g[t - 1] * G[t - 1]
            + p_Ig[t - 1] * I_g[t - 1]
            + TR[t - 1]
            + UBI_outlays[t - 1]
            + agg_pension_outlays[t - 1]
            - total_tax_revenue[t - 1]
            - foreign_aid[t - 1]
        )
        r_gov[t] = get_r_gov(r[t], D[t] / Y[t], p, method="scalar", t=t)
        G[t] = (
            growth[t] * (p.debt_ratio_ss * Y[t])
            - (1 + r_gov[t]) * D[t]
            + total_tax_revenue[t]
            + foreign_aid[t]
            - agg_pension_outlays[t]
            - p_Ig[t - 1] * I_g[t - 1]
            - TR[t]
            - UBI_outlays[t]
        ) / p_g[t]
        D[t + 1] = (1 / growth[t + 1]) * (
            (1 + r_gov[t]) * D[t]
            + p_g[t] * G[t]
            + p_Ig[t - 1] * I_g[t - 1]
            + TR[t]
            + UBI_outlays[t]
            + agg_pension_outlays[t]
            - total_tax_revenue[t]
            - foreign_aid[t]
        )
        D_ratio_max = np.amax(D[: p.T] / Y[: p.T])
        print("Maximum debt ratio: ", D_ratio_max)

        # Find foreign and domestic debt holding
        # Fix initial amount of foreign debt holding
        D_f = np.zeros(p.T + 1)
        D_f[0] = p.initial_foreign_debt_ratio * D[0]
        for t in range(0, p.T):
            D_f[t + 1] = (D_f[t] / growth[t + 1]) + (
                p.zeta_D[t] * (D[t + 1] - (D[t] / growth[t + 1]))
            )
        D_d = D[: p.T] - D_f[: p.T]
        new_borrowing = (
            D[1 : p.T + 1] * np.exp(p.g_y) * (1 + p.g_n[: p.T]) - D[: p.T]
        )
        debt_service = r_gov[: p.T] * D[: p.T]
        new_borrowing_f = (
            D_f[1 : p.T + 1] * np.exp(p.g_y) * (1 + p.g_n[: p.T]) - D_f[: p.T]
        )

    return (
        D,
        G,
        D_d,
        D_f[: p.T],
        r_gov[: p.T],
        new_borrowing,
        debt_service,
        new_borrowing_f,
    )


def get_D_ss(r_gov, Y, p):
    r"""
    Calculate the steady-state values of government spending and debt

    .. math::
        \begin{split}
            \bar{D} &= \alpha_D \bar{Y}\\
            \bar{D_d} &= \bar{D} - \bar{D}^{f}\\
            \bar{D_f} &= \zeta_{D}\bar{D} \\
            \overline{\text{new borrowing}} &=
            (e^{g_{y}}(1 + \bar{g}_n) - 1)\bar{D}\\
            \overline{\text{debt service}} &= \bar{r}_{gov}\bar{D} \\
            \overline{\text{new foreign borrowing}} &=
            (e^{g_{y}}(1 + \bar{g}_n) - 1)\bar{D_f}\\
        \end{split}

    Args:
        r_gov (scalar): steady-state interest rate on government debt
        Y (scalar): steady-state GDP
        p (OG-Core Specifications object): model parameters

    Returns:
        (tuple): steady-state fiscal variables:

            * D (scalar): steady-state government debt
            * D_d (scalar): steady-state domestic held government debt
            * D_f (scalar): steady-state foreign held government debt
            * new_borrowing: steady-state new borrowing
            * debt_service: steady-state debt service costs
            * new_borrowing_f: steady-state borrowing from foreigners

    """
    if p.budget_balance:
        D = 0.0
    else:
        D = p.debt_ratio_ss * Y
    debt_service = r_gov * D
    new_borrowing = D * ((1 + p.g_n_ss) * np.exp(p.g_y) - 1)
    D_f = p.zeta_D[-1] * D
    D_d = D - D_f
    new_borrowing_f = D_f * (np.exp(p.g_y) * (1 + p.g_n_ss) - 1)

    return D, D_d, D_f, new_borrowing, debt_service, new_borrowing_f


def get_G_ss(
    Y,
    total_tax_revenue,
    agg_pension_outlays,
    TR,
    UBI_outlays,
    I_g,
    foreign_aid,
    new_borrowing,
    debt_service,
    p,
    fdc_fund_revenue=0.0,
    p_g=1.0,
    p_Ig=1.0,
):
    r"""
    Calculate the steady-state values of government spending.

    .. math::
            p_g\bar{G} = \bar{Rev} + \bar{\Psi} - \bar{\Phi} + \overline{FA}
            + \bar{D}\bigl[(1 + \bar{g}_n)e^{g_y} - (1 + \bar{r}_{gov})\bigr]
            - p_{I_g}\bar{I}_g - \bar{TR} - \overline{UBI}

    Args:
        Y (scalar): aggregate output
        total_tax_revenue (scalar): steady-state tax revenue
        agg_pension_outlays (scalar): steady-state pension outlays
        TR (scalar): steady-state transfer spending
        UBI_outlays (scalar): steady-state total UBI outlays
        I_g (scalar): steady-state public infrastructure investment
        foreign_aid (scalar): steady-state foreign aid payments to the
            domestic government
        new_borrowing (scalar): steady-state amount of new borrowing
        debt_service (scalar): steady-state debt service costs
        p (OG-Core Specifications object): model parameters
        fdc_fund_revenue (scalar): net payment from the funded
            defined contribution (FDC) fund to the government,
            $\bar{\Psi} - \bar{\Phi}$ (not tax revenue). The fund holds
            no reserve in the steady state, so this equals the spread
            $\bar{\Pi}$ it earns on the balances it owes households
            (``aggregates.get_fdc_spread``): FDC fund revenue
            $\bar{\Psi}$ paid to the government when the spread is
            positive, or a transfer $\bar{\Phi}$ from the government
            when it is negative
        p_g (scalar): price of the government consumption good
            (one, the default, when the numeraire good supplies all
            of it)
        p_Ig (scalar): price of the public infrastructure investment
            good (one, the default, when the numeraire good supplies
            all of it)

    Returns:
        G (scalar): steady-state quantity of the government
            consumption good

    """
    if p.budget_balance:
        # alpha_G is a share of GDP in value
        G = p.alpha_G[-1] * Y / p_g
    else:
        G = (
            total_tax_revenue
            + fdc_fund_revenue
            + new_borrowing
            + foreign_aid
            - (
                agg_pension_outlays
                + TR
                + debt_service
                + UBI_outlays
                + p_Ig * I_g
            )
        ) / p_g

    return G


def get_debt_service_f(r_p, D_f):
    r"""
    Function to compute foreign debt service payments.

    .. math::
        \text{Foreign debt service}_{t} = r_{p,t} * D^{f}_{t}

    Args:

    Returns:
        debt_service_f (array_like): foreign debt service payment amount

    """
    debt_service_f = r_p * D_f

    return debt_service_f


def get_TR(
    Y,
    TR,
    G,
    total_tax_revenue,
    agg_pension_outlays,
    UBI_outlays,
    I_g,
    foreign_aid,
    p,
    method,
    fdc_fund_revenue=0.0,
    p_g=1.0,
    p_Ig=1.0,
):
    r"""
    Function to compute aggregate transfers.  Note that this excludes
    transfer spending through the public pension system.

    .. math::
        TR^{'}_{t}=
        \begin{cases}
            Revenue,& \text{if balanced budget} \\
            TR^{baseline}, & \text{if baseline spending}\\
            \alpha_{T,t}Y_{t},   & \text{otherwise}
        \end{cases}

    Args:
        Y (array_like): aggregate output
        TR (array_like): aggregate government transfers
        G (array_like): total government spending
        total_tax_revenue (array_like): total tax revenue net of
            government pension benefits
        agg_pension_outlays (array_like): total government pension
            outlays
        UBI_outlays (array_like): total universal basic income (UBI) outlays
        I_g (array_like): public infrastructure investment
        foreign_aid (array_like): foreign aid payments to the domestic
            government
        p (OG-Core Specifications object): model parameters
        method (str): whether doing SS or TP calculation
        fdc_fund_revenue (array_like): net payment from the funded
            defined contribution (FDC) fund to the government,
            $\Psi_t - \Phi_t$ (not tax revenue). In the steady state
            (and on the time path from period ``tG1`` on) the fund
            holds no reserve, so this equals the spread $\Pi_t$ it
            earns on the balances it owes households
            (``aggregates.get_fdc_spread``), paid to the government if
            positive and covered by it if negative. Before ``tG1`` the
            fund keeps the spread as a reserve and pays only any
            amount above its ceiling; at the end of period ``tG1 - 1``
            it pays its whole reserve to the government (or the
            government covers its deficit)
        p_g (array_like): price of the government consumption good
            (one, the default, when the numeraire good supplies all
            of it)
        p_Ig (array_like): price of the public infrastructure
            investment good (one, the default, when the numeraire good
            supplies all of it)

    Returns:
        new_TR (array_like): new value of aggregate government transfers

    """
    if p.budget_balance:
        new_TR = (
            total_tax_revenue
            + fdc_fund_revenue
            + foreign_aid
            - agg_pension_outlays
            - p_g * G
            - UBI_outlays
            - p_Ig * I_g
        )
    elif p.baseline_spending:
        new_TR = p.alpha_bs_T[-1] * TR
    else:
        if method == "SS":
            new_TR = p.alpha_T[-1] * Y
        else:  # time path case
            new_TR = p.alpha_T[: p.T] * Y[: p.T]

    return new_TR


def get_r_gov(r, DY_ratio, p, method, t=0):
    r"""
    Determine the interest rate on government debt

    .. math::
        r_{gov,t} = \max\{(1-\tau_{d,t}r_{t} - \mu_d
        + \beta_1 \frac{D_t}{Y_t}
        + \beta_2 \left(\frac{D_t}{Y_t}\right)^2, \underline{r}_{gov}\}

    Args:
        r (array_like): interest rate on private capital debt over the
            time path or in the steady state
        DY_ratio (array_like): ratio of government debt to GDP
        p (OG-Core Specifications object): model parameters
        method (str): either 'scalar' for one period or 'TPI' for
            transition path
        t (int): time period index, used only if method is 'scalar'

    Returns:
        r_gov (array_like): interest rate on government debt over the
            time path or in the steady-state

    """
    if method == "scalar":
        r_gov = np.maximum(
            p.r_gov_scale[t] * r
            - p.r_gov_shift[t]
            + p.r_gov_DY * DY_ratio
            + p.r_gov_DY2 * DY_ratio**2,
            p.r_gov_floor,
        )
    else:
        r_gov = np.maximum(
            p.r_gov_scale[: p.T] * r[: p.T]
            - p.r_gov_shift[: p.T]
            + p.r_gov_DY * DY_ratio[: p.T]
            + p.r_gov_DY2 * DY_ratio[: p.T] ** 2,
            p.r_gov_floor,
        )

    return r_gov


def get_I_g(Y, Ig_baseline, p, method="SS", p_Ig=1.0):
    r"""
    Find investment in public capital

    .. math::
        I_{g,t} =
        \begin{cases}
            \alpha_{bs,I,t}I_{g,t}^{baseline}, & \text{if baseline spending}\\
            \alpha_{I,t}Y_{t}/p_{I_g,t}, & \text{otherwise}
        \end{cases}

    Args:
        Y (array_like): aggregate output
        Ig_baseline (array_like): public infrastructure investment in
            the baseline simulation, used only if baseline_spending=True
        p (OG-Core Specifications object): model parameters
        method (str): either 'SS' for steady-state or 'TPI' for transition path
        p_Ig (scalar or array_like): price of the public infrastructure
            investment good, $p_{I_g,t}$ (one, the default, when
            the numeraire good supplies all of it); alpha_I is a share
            of GDP in value, so the quantity invested is that value over
            this price

    Returns
        I_g (array_like): quantity of investment in public capital
    """
    if p.baseline_spending:
        if method == "SS":
            I_g = p.alpha_bs_I[-1] * Ig_baseline
        else:
            I_g = p.alpha_bs_I[: p.T] * Ig_baseline[: p.T]
    else:
        if method == "SS":
            I_g = p.alpha_I[-1] * Y / p_Ig
        else:
            p_Ig = np.asarray(p_Ig)
            if p_Ig.ndim > 0:
                p_Ig = p_Ig[: p.T]
            I_g = p.alpha_I[: p.T] * Y[: p.T] / p_Ig

    return I_g


def get_foreign_aid(Y, FA_baseline, p, method="SS"):
    r"""
    Find foreign aid payments to the domestic government.

    .. math::
        FA_{t} =
        \begin{cases}
            \alpha_{bs,FA,t}FA_{t}^{baseline}, & \text{if baseline spending}\\
            \alpha_{FA,t}Y_{t}, & \text{otherwise}
        \end{cases}

    Args:
        Y (array_like): aggregate output
        FA_baseline (array_like): foreign aid payments in the baseline
            simulation, used only if baseline_spending=True
        p (OG-Core Specifications object): model parameters
        method (str): either 'SS' for steady-state or 'TPI' for transition path

    Returns
        foreign_aid (array_like): foreign aid payments to the domestic
            government
    """
    if p.baseline_spending:
        if method == "SS":
            foreign_aid = p.alpha_bs_FA[-1] * FA_baseline
        else:
            foreign_aid = p.alpha_bs_FA[: p.T] * FA_baseline[: p.T]
    else:
        if method == "SS":
            foreign_aid = p.alpha_FA[-1] * Y
        else:
            foreign_aid = p.alpha_FA[: p.T] * Y[: p.T]

    return foreign_aid


def get_K_g(K_g0, I_g, p, method):
    r"""
    Law of motion for the government capital stock

    .. math::
        K_{g,t+1} = \frac{(1 - \delta_g)K_{g,t} + (1 - \phi_g)I_{g,t}}
            {(1 + \tilde{g}_{n,t+1})e^{g_y}}

    where :math:`\phi_g` (``infra_investment_leakage_rate``) is the fraction
    of infrastructure investment lost to leakage. When :math:`\phi_g = 0`,
    there is no leakage and the formula reduces to the baseline.

    Args:
        K_g0 (scalar): initial stock of public capital
        I_g (array_like): government infrastructure investment
        p (ParamTools object): model parameters
        method (str): either 'SS' for steady-state or 'TPI' for transition path

    Returns
        K_g (array_like): stock of public capital

    """
    phi_g = p.infra_investment_leakage_rate
    if method == "TPI":
        K_g = np.zeros(p.T)
        K_g[0] = K_g0
        for t in range(p.T - 1):  # TODO: numba jit this
            growth = (1 + p.g_n[t]) * np.exp(p.g_y)
            K_g[t + 1] = (
                (1 - p.delta_g) * K_g[t] + (1 - phi_g) * I_g[t]
            ) / growth
    else:  # SS
        growth = (1 + p.g_n_ss) * np.exp(p.g_y)
        K_g = (1 - phi_g) * I_g / (growth - (1 - p.delta_g))

    return K_g
