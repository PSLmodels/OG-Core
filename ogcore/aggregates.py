"""
-------------------------------------------------------------------------------
Functions to compute economic aggregates.
-------------------------------------------------------------------------------
"""

# Packages
import numpy as np
from ogcore import tax, pensions

"""
-------------------------------------------------------------------------------
    Functions
-------------------------------------------------------------------------------
"""


def get_io_prices(p_m, p, method):
    r"""
    Prices of the composite goods made from industry outputs with the
    fixed coefficients of the input-output matrix: the consumption
    goods, the government consumption good, and the public
    infrastructure investment good.

    .. math::
        p_{i,t} = \sum_{m=1}^{M}\pi_{i,m}p_{m,t}, \quad
        p_{g,t} = \sum_{m=1}^{M}\pi_{I+1,m}p_{m,t}, \quad
        p_{I_g,t} = \sum_{m=1}^{M}\pi_{I+2,m}p_{m,t}

    The government goods are priced with industry prices relative to
    the numeraire (``numeraire_price``). At a solution the numeraire's
    price is one, so this changes nothing there, but when the numeraire
    good supplies all of a government good it makes that good's price
    exactly one, whatever the current solver guess of the prices.

    Args:
        p_m (array_like): industry prices, length M for the steady
            state or T x M (or (T + S) x M) for the time path
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' for the steady state or 'TPI' for the time
            path

    Returns:
        (tuple): composite prices:

            * p_i (array_like): consumption good prices, length I or
              T x I
            * p_g (scalar or array_like): price of the government
              consumption good
            * p_Ig (scalar or array_like): price of the public
              infrastructure investment good

    """
    p_m = np.asarray(p_m)
    if method == "SS":
        # government goods are priced relative to the numeraire, so that
        # their price is exactly one when the numeraire good supplies all
        # of them, even at a solver guess where its price is not one
        p_rel = p_m / numeraire_price(p_m, p, "SS")
        return (
            np.dot(p.io_matrix, p_m),
            np.dot(p.io_matrix_g, p_rel),
            np.dot(p.io_matrix_Ig, p_rel),
        )
    if method == "TPI":
        p_rel = p_m / numeraire_price(p_m, p, "TPI")[:, None]
        return (
            (p.io_matrix[np.newaxis, :, :] * p_m[:, np.newaxis, :]).sum(
                axis=2
            ),
            (p.io_matrix_g[np.newaxis, :] * p_rel).sum(axis=1),
            (p.io_matrix_Ig[np.newaxis, :] * p_rel).sum(axis=1),
        )
    raise ValueError("method must be 'SS' or 'TPI'")


def numeraire_price(p_m, p, method):
    r"""
    Price of the numeraire at industry prices ``p_m``: industry M's
    output, or, when several industries make the private capital good
    (row I + 3 of the input-output matrix), the capital good, a fixed
    bundle of industries' output whose price is

    .. math::
        \sum_{m=1}^{M}\pi_{I+3,m}p_{m,t}

    Args:
        p_m (array_like): industry prices, length M for the steady
            state or T x M (or (T + S) x M) for the time path
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' for the steady state or 'TPI' for the time
            path

    Returns:
        price (scalar or array_like): price of the numeraire, a scalar
            for the steady state or one value per period
    """
    p_m = np.asarray(p_m)
    if p.K_from_industries:
        if method == "SS":
            return np.dot(p.io_matrix_K, p_m)
        return (p_m * p.io_matrix_K[np.newaxis, :]).sum(axis=1)
    return p_m[-1] if method == "SS" else p_m[:, -1]


def get_L(n, p, method):
    r"""
    Calculate aggregate labor supply.

    .. math::
        L_{t} = \sum_{s=E}^{E+S}\sum_{j=0}^{J}\omega_{s,t}\lambda_{j}n_{j,s,t}

    Args:
        n (Numpy array): labor supply of households
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'

    Returns:
        L (array_like): aggregate labor supply

    """
    if method == "SS":
        # NOTE: avoid np.squeeze on p.e[-1, :, :] here — for J=1 it collapses
        # the J axis to a 1-D array, and the subsequent multiplication against
        # the (S, J) weight broadcasts into an (S, S) outer product, producing
        # a labor aggregate S times too large. p.e[-1, :, :] is already (S, J).
        L_presum = p.e[-1, :, :] * p.omega_SS * n
        L = L_presum.sum()
    elif method == "TPI":
        L_presum = n * (p.e * p.omega[: p.T, :, :])
        L = L_presum.sum(1).sum(1)
    return L


def get_N(n, p, method):
    r"""
    Calculate aggregate hours worked.

    Unlike aggregate labor supply :math:`L`, this measure does not weight
    hours by the effective-labor-units profile :math:`e_{j,s,t}`, so it
    reports raw hours rather than productivity-adjusted labor:

    .. math::
        N_{t} = \sum_{s=E}^{E+S}\sum_{j=0}^{J}\omega_{s,t}\lambda_{j}n_{j,s,t}

    Args:
        n (Numpy array): labor supply of households
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'

    Returns:
        N (array_like): aggregate hours worked

    """
    if method == "SS":
        # p.omega_SS is the (S, J) population weight and already carries the
        # lambda_j type shares (its columns sum to lambdas), so no separate
        # lambda multiplication is needed, mirroring get_L.
        N_presum = p.omega_SS * n
        N = N_presum.sum()
    elif method == "TPI":
        N_presum = n * p.omega[: p.T, :, :]
        N = N_presum.sum(1).sum(1)
    return N


def get_I(b_splus1, K_p1, K, p, method):
    r"""
    Calculate aggregate investment.

    .. math::
        I_{t} = (1 + g_{n,t+1})e^{g_{y}}(K_{t+1} - \sum_{s=E}^{E+S}
        \sum_{j=0}^{J}\omega_{s+1,t}i_{s+1,t}\lambda_{j}b_{j,s+1,t+1} \
        (1+ g_{n,t+1})) - (1 - \delta)K_{t}

    Args:
        b_splus1 (Numpy array): savings of households
        K_p1 (array_like): aggregate capital, one period ahead
        K (array_like): aggregate capital
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI', also compute total investment (not net of immigrants)

    Returns:
        aggI (array_like): aggregate investment

    """
    if method == "SS":
        omega_extended = np.append(
            p.omega_SS[1:, :], np.zeros((1, p.J)), axis=0
        )
        imm_extended = np.append(
            p.imm_rates[-1, 1:, :], np.zeros((1, p.J)), axis=0
        )
        part2 = ((b_splus1 * omega_extended * imm_extended).sum()) / (
            1 + p.g_n_ss
        )
        aggI = (1 + p.g_n_ss) * np.exp(p.g_y) * (K_p1 - part2) - (
            1.0 - p.delta
        ) * K
    elif method == "TPI":
        omega_shift = np.append(
            p.omega[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
        )
        imm_shift = np.append(
            p.imm_rates[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
        )
        part2 = ((b_splus1 * imm_shift * omega_shift).sum(1).sum(1)) / (
            1 + np.squeeze(np.hstack((p.g_n[: p.T - 1], p.g_n_ss)))
        )
        aggI = (
            1 + np.squeeze(np.hstack((p.g_n[: p.T - 1], p.g_n_ss)))
        ) * np.exp(p.g_y) * (K_p1 - part2) - (1.0 - p.delta) * K
    elif method == "total_ss":
        aggI = ((1 + p.g_n_ss) * np.exp(p.g_y) - 1 + p.delta) * K
    elif method == "total_tpi":
        aggI = (1 + p.g_n[: p.T]) * np.exp(p.g_y) * K_p1 - (1.0 - p.delta) * K

    return aggI


def get_B(b, p, method, preTP):
    r"""
    Calculate aggregate savings

    .. math::
        \hat{B}_{t} = \frac{1}{1 + \tilde{g}_{n,t}}
        \sum_{s=E+2}^{E+S+1}\sum_{j=1}^{J}
        \Bigl(\hat{\omega}_{s-1,t-1}\lambda_{j}\hat{b}_{j,s,t} +
        i_{s,t}\hat{\omega}_{s,t-1}\lambda_{j}\hat{b}_{j,s,t}\Bigr)
        \quad\forall t

    Args:
        b (Numpy array): savings of households
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        preTP (bool): whether calculation is for the pre-time path
            period amount of savings.  If True, then need to use
            `omega_S_preTP`.

    Returns:
        B (array_like): aggregate supply of savings

    """
    if method == "SS":
        if preTP:
            part1 = b * p.omega_S_preTP
            omega_extended = np.append(
                p.omega_S_preTP[1:, :], np.zeros((1, p.J)), axis=0
            )
            imm_extended = np.append(
                p.imm_rates_preTP[1:, :], np.zeros((1, p.J)), axis=0
            )
            pop_growth_rate = p.g_n_preTP
        else:
            part1 = b * p.omega_SS
            omega_extended = np.append(
                p.omega_SS[1:, :], np.zeros((1, p.J)), axis=0
            )
            imm_extended = np.append(
                p.imm_rates[-1, 1:, :], np.zeros((1, p.J)), axis=0
            )
            pop_growth_rate = p.g_n_ss
        part2 = b * omega_extended * imm_extended
        B_presum = part1 + part2
        B = B_presum.sum()
        B /= 1.0 + pop_growth_rate
    elif method == "TPI":
        part1 = b * p.omega[: p.T, :, :]
        omega_shift = np.append(
            p.omega[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
        )
        imm_shift = np.append(
            p.imm_rates[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
        )
        part2 = b * omega_shift * imm_shift
        B_presum = part1 + part2
        B = B_presum.sum(1).sum(1)
        B /= 1.0 + np.hstack((p.g_n[: p.T - 1], p.g_n_ss))
    return B


def get_F(fdc, p, method):
    r"""
    Calculation of the assets of the funded defined contribution (FDC)
    fund, the end-of-period account holdings $\hat{h}$ of every
    household, aggregated like household savings in ``get_B`` and, like
    the savings b_{s+1} there, put in the next period's detrended units
    by the factor e^{-g_y}. The
    holdings of those who die count until they are bequeathed (before
    retirement) or shared among the survivors (after retirement), and
    immigrants arrive with the holdings per survivor of their age,
    $\hat{x}$ (``pensions.fdc_survivor_claims``):

    .. math::
        \hat{F}_{t} = \frac{1}{1 + g_{n,t}}\sum_{s=E}^{E+S}\sum_{j=0}^{J}
        \left(\omega_{s-1,t-1}\lambda_{j}e^{-g_y}\hat{h}_{j,s-1,t-1} +
        i_{s,t-1}\omega_{s,t-1}\lambda_{j}\hat{x}_{j,s-1,t-1}\right)

    Args:
        fdc (pensions.FDCLifetime or None): the accounts by age and
            lifetime income group, None when the pillar is off
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' (with ``fdc`` a ``pensions.FDCLifetime``
            by age and group) or 'TPI' (with ``fdc`` a
            ``pensions.FDCPath``, giving the assets in periods 1 to T
            from the holdings chosen in periods 0 to T - 1)

    Returns:
        F (scalar or Numpy array): FDC fund assets, 0.0 when the
            pillar is off
    """
    if fdc is None:
        return 0.0
    return _fdc_owed_terms(fdc, p, method).sum(axis=(-2, -1))


def _fdc_owed_terms(fdc, p, method):
    """
    Terms of ``get_F`` by the age s - 1 at which the holdings were
    carried out of the previous period: the balances owed to households
    of age s at the start of the period, before its return. S x J in
    the steady state; T x S x J on the time path, where row t holds the
    balances owed in period t + 1 from the holdings chosen in period t.
    """
    if method == "TPI":
        # fdc is a pensions.FDCPath; the holdings chosen in period t
        # are the fund's assets in period t + 1
        omega_shift = np.append(
            p.omega[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
        )
        imm_shift = np.append(
            p.imm_rates[: p.T, 1:, :], np.zeros((p.T, 1, p.J)), axis=1
        )
        terms = (
            fdc.holdings * np.exp(-p.g_y) * p.omega[: p.T, :, :]
            + fdc.claims * omega_shift * imm_shift
        )
        growth = 1.0 + np.hstack((p.g_n[: p.T - 1], p.g_n_ss))
        return terms / growth.reshape(p.T, 1, 1)
    if method != "SS":
        raise ValueError(f"method must be 'SS' or 'TPI', got {method!r}")
    claims = pensions.fdc_survivor_claims(fdc, p.rho[-1, :, :], p)
    omega_extended = np.append(p.omega_SS[1:, :], np.zeros((1, p.J)), axis=0)
    imm_extended = np.append(
        p.imm_rates[-1, 1:, :], np.zeros((1, p.J)), axis=0
    )
    terms = (
        fdc.holdings * np.exp(-p.g_y) * p.omega_SS
        + claims * omega_extended * imm_extended
    )
    return terms / (1.0 + p.g_n_ss)


def get_fdc_payroll_transfer(fdc, p, method):
    r"""
    Contributions to funded defined contribution (FDC) accounts that
    the government pays to the FDC fund, when ``p.fdc_from_payroll`` is
    true. Households then pay only the payroll tax and the government
    credits their accounts out of its revenue:

    .. math::
        \hat{X}^{fdc}_{t} = \sum_{s=E+1}^{E+S}\sum_{j=1}^{J}
        \hat{\omega}_{j,s,t}\hat{C}_{j,s,t}

    where $\hat{C}_{j,s,t}$ is the contribution credited to the
    account of the household of group j and age s in period t.

    Args:
        fdc (pensions.FDCLifetime, pensions.FDCPath, or None): the
            accounts, None when the pillar is off
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' (with ``fdc`` a ``pensions.FDCLifetime``
            by age and group) or 'TPI' (with ``fdc`` a
            ``pensions.FDCPath``)

    Returns:
        X (scalar or Numpy array): the government's payment to the
            fund, a scalar in the steady state and length T on the
            time path; 0.0 when the pillar is off or households pay
            the contributions
    """
    if fdc is None or not getattr(p, "fdc_from_payroll", False):
        return 0.0
    if method == "TPI":
        return (fdc.contrib * p.omega[: p.T, :, :]).sum(axis=(1, 2))
    if method != "SS":
        raise ValueError(f"method must be 'SS' or 'TPI', got {method!r}")
    return (fdc.contrib * p.omega_SS).sum()


def get_fdc_spread(fdc, p, method):
    r"""
    Spread the funded defined contribution (FDC) fund earns on the
    balances it owes households. The fund invests the owed balances
    $\hat{F}_t$ in the household portfolio, which earns $r_{p,t}$, but
    credits the accounts (including those bequeathed by members who die
    before retirement) only $r_{fdc} = r_{p} - r_{fdc\_wedge}$. The
    difference goes to the FDC fund reserve or, once the budget closure
    rule begins and in the steady state, to the government budget
    (``get_fdc_fund_reserves``):

    .. math::
        \hat{\Pi}_{t} = \sum_{s=E+1}^{E+S}\sum_{j=0}^{J}
        r_{fdc\_wedge,s,t}\,\hat{f}_{j,s,t}

    where $\hat{f}_{j,s,t}$ are the terms of ``get_F`` owed to members
    of age s and $r_{fdc\_wedge,s,t}$ is the wedge on the return of
    age s in period t.

    Args:
        fdc (pensions.FDCLifetime, pensions.FDCPath, or None): the
            accounts, None when the pillar is off
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' (with ``fdc`` a ``pensions.FDCLifetime``)
            or 'TPI' (with ``fdc`` a ``pensions.FDCPath``, giving the
            spread in periods 1 to T, like ``get_F``)

    Returns:
        spread (scalar or Numpy array): the spread, 0.0 when the pillar
            is off (negative when ``r_fdc_wedge`` is negative)
    """
    if fdc is None:
        return 0.0
    terms = _fdc_owed_terms(fdc, p, method)
    if method == "TPI":
        # holdings carried out of age s - 1 in period t earn the return
        # of age s in period t + 1
        wedge_arr = pensions.fdc_wedge_path(p)
        rows = np.minimum(np.arange(1, p.T + 1), wedge_arr.shape[0] - 1)
        wedge_next = np.append(wedge_arr[rows, 1:], np.zeros((p.T, 1)), axis=1)
        return (wedge_next[:, :, None] * terms).sum(axis=(1, 2))
    # holdings carried out of age s - 1 earn the return of age s
    wedge_next = np.append(pensions.fdc_wedge_ss(p)[1:], 0.0)
    return float((wedge_next[:, None] * terms).sum())


def get_fdc_fund_reserves(r_p, spread, Y, p, method, Z0=0.0):
    r"""
    Reserve $\hat{Z}$ of the funded defined contribution (FDC) fund,
    the assets it holds beyond the balances owed to households, the
    FDC fund revenue $\hat{\Psi}$ it pays to the government, and the
    transfer $\hat{\Phi}$ it receives from the government.

    The fund keeps the spread $\hat{\Pi}$ (``get_fdc_spread``) as a
    reserve only temporarily. On the time path the reserve starts from
    ``Z0``, is invested in the household portfolio, earns $r_p$, and
    accumulates the spread until the budget closure rule begins in
    period ``tG1``. It has no floor, so a negative spread runs a
    deficit, and any reserve above ``fdc_fund_reserve_max_GDPratio``
    times GDP is paid to the government. At the end of period
    ``tG1 - 1`` the whole balance is paid to the government (or the
    deficit covered by the government), and from then on the reserve
    is zero and the spread goes to the government budget each period:

    .. math::
        (1 + g_{n,t+1})e^{g_y}\hat{Z}_{t+1} = (1 + r_{p,t})\hat{Z}_{t}
        + \hat{\Pi}_{t} - \hat{\Psi}_{t} + \hat{\Phi}_{t},
        \quad \hat{Z}_{t+1} \leq \bar{z}\hat{Y}_{t+1}
        \text{ for } t + 1 < t_{G1},
        \quad \hat{Z}_{t+1} = 0 \text{ for } t + 1 \geq t_{G1}

    with $\hat{\Psi}_{t}, \hat{\Phi}_{t} \geq 0$. Before ``tG1`` the
    fund pays only what exceeds the ceiling, so $\hat{\Phi}_{t} = 0$.
    The steady state has no reserve, and the spread is paid to the
    government (or, if negative, covered by it) each period:
    $\hat{Z} = 0$, $\hat{\Psi} - \hat{\Phi} = \hat{\Pi}$.

    Args:
        r_p (scalar or Numpy array): household portfolio return, in the
            steady state or in periods 0 to T - 1
        spread (scalar or Numpy array): spread on the owed balances,
            $\hat{\Pi}$, in the steady state or in periods 0 to T - 1
        Y (scalar or Numpy array): GDP, in the steady state or in
            periods 0 to T - 1 (periods after the path take the last
            value)
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' or 'TPI'
        Z0 (scalar): reserve at the beginning of period 0 (time path
            only)

    Returns:
        (tuple): FDC fund reserve quantities, scalars in the steady
        state and length T arrays on the time path

            * Z (scalar or Numpy array): FDC fund reserve $\hat{Z}$ at
              the beginning of the period (negative for a deficit)
            * revenue (scalar or Numpy array): FDC fund revenue paid to
              the government, $\hat{\Psi} \geq 0$
            * transfer (scalar or Numpy array): transfer from the
              government to the fund, $\hat{\Phi} \geq 0$
    """
    if method == "SS":
        spread = float(np.squeeze(spread))
        return 0.0, max(spread, 0.0), max(-spread, 0.0)
    if method != "TPI":
        raise ValueError(f"method must be 'SS' or 'TPI', got {method!r}")
    T = p.T
    r_p = np.asarray(r_p, dtype=float).ravel()[:T]
    spread = np.broadcast_to(np.asarray(spread, dtype=float).ravel(), (T,))
    Y = np.asarray(Y, dtype=float).ravel()[:T]
    Y_next = np.append(Y[1:], Y[-1])
    growth = (1.0 + np.hstack((p.g_n[: T - 1], p.g_n_ss))) * np.exp(p.g_y)
    Z = np.zeros(T + 1)
    Z[0] = float(np.squeeze(Z0))
    net_payment = np.zeros(T)
    for t in range(T):
        # end-of-period reserve before any payment, in next-period units
        Z_free = ((1.0 + r_p[t]) * Z[t] + spread[t]) / growth[t]
        if t + 1 >= p.tG1:
            # the budget closure rule has begun: the whole balance goes
            # to the government (or the deficit is covered by it)
            Z[t + 1] = 0.0
        else:
            # no floor; reserves above the ceiling go to the government
            Z_max = max(p.fdc_fund_reserve_max_GDPratio * Y_next[t], 0.0)
            Z[t + 1] = min(Z_free, Z_max)
        # positive to the government, negative from it
        net_payment[t] = growth[t] * (Z_free - Z[t + 1])
    revenue = np.maximum(net_payment, 0.0)
    transfer = np.maximum(-net_payment, 0.0)
    return Z[:T], revenue, transfer


def get_BQ(r, b_splus1, j, p, method, preTP):
    r"""
    Calculation of aggregate bequests.  If `use_zeta` is False, then
    computes aggregate bequests within each lifetime income group.

    .. math::
        BQ_{t} = \sum_{s=E}^{E+S}\sum_{j=0}^{J}\rho_{s}\omega_{s,t}
        \lambda_{j}b_{j,s+1,1}

    Args:
        r (array_like): the real interest rate
        b_splus1 (numpy array): household savings one period ahead
        j (int): index of lifetime income group
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on SS or
            TPI
        preTP (bool): whether calculation is for the pre-time path
            period amount of savings.  If True, then need to use
            `omega_S_preTP`.

    Returns:
        BQ (array_like): aggregate bequests, overall or by lifetime
            income group, depending on `use_zeta` value.

    """
    if method == "SS":
        if preTP:
            omega = p.omega_S_preTP
            pop_growth_rate = p.g_n_preTP
            rho = p.rho_preTP
        else:
            omega = p.omega_SS
            pop_growth_rate = p.g_n_ss
            rho = p.rho[-1, :]
        if j is not None:
            BQ_presum = omega[:, j] * rho[:, j] * b_splus1
        else:
            BQ_presum = omega * rho * b_splus1
        BQ = BQ_presum.sum(0)
        BQ *= (1.0 + r) / (1.0 + pop_growth_rate)
    elif method == "TPI":
        pop = np.append(
            p.omega_S_preTP.reshape(1, p.S, p.J),
            p.omega[: p.T - 1, :, :],
            axis=0,
        )
        rho = np.append(
            p.rho_preTP.reshape(1, p.S, p.J), p.rho[: p.T - 1, :, :], axis=0
        )

        if j is not None:
            BQ_presum = b_splus1 * pop[:, :, j] * rho[:, :, j]
            BQ = BQ_presum.sum(1)
            BQ *= (1.0 + r) / (1.0 + np.append(p.g_n_preTP, p.g_n[: p.T - 1]))
        else:
            BQ_presum = b_splus1 * pop * rho
            BQ = BQ_presum.sum(1)
            BQ *= np.tile(
                np.reshape(
                    (1.0 + r)
                    / (1.0 + np.append(p.g_n_preTP, p.g_n[: p.T - 1])),
                    (p.T, 1),
                ),
                (1, p.J),
            )
    if p.use_zeta:
        if method == "SS":
            BQ = BQ.sum()
        else:
            if not j:
                BQ = BQ.sum(1)
    return BQ


def get_RM(Y, p, method):
    r"""
    Calculation of aggregate remittances.

    .. math::
        \hat{RM}_{t} = \begin{cases}
            \alpha_{RM,1}\hat{Y}_t \quad\text{for}\quad t=1 \\
            \frac{(1+g_{RM,t})}{e^{g_y}(1+\tilde{g}_{n,t})}\hat{RM}_{t-1}
            \quad\text{for}\quad 2\leq t\leq T_{G1} \\
            \rho_{RM}\alpha_{RM,T}\hat{Y}_t
            + (1-\rho_{RM})\frac{(1+g_{RM,t})}{e^{g_y}(1+\tilde{g}_{n,t})}
            \hat{RM}_{t-1} \quad\text{for}\quad T_{G1}< t<T_{G2} \\
            \alpha_{RM,T}\hat{Y}_t \quad\text{for}\quad t\geq T_{G2}
        \end{cases}

    Args:
        Y (array_like): GDP steady state or time path
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on SS or TPI

    Returns:
        RM (array_like): aggregate remittances

    """
    if method == "SS":
        RM = p.alpha_RM_T * Y
    elif method == "TPI":
        RM = np.zeros_like(Y)
        RM[0] = p.alpha_RM_1 * Y[0]
        for t in range(1, p.tG1):
            RM[t] = (
                (1 + p.g_RM[t]) / (np.exp(p.g_y) * (1 + p.g_n[t - 1]))
            ) * RM[t - 1]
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


def get_C(c, p, method):
    r"""
    Calculation of aggregate consumption.

    Set up to only take one consumption good at a time. This
    function is called in a loop to get consumption for all goods.

    .. math::
        C_{t} = \sum_{s=E}^{E+S}\sum_{j=0}^{J}\omega_{s,t}
        \lambda_{j}c_{j,s,t}

    Args:
        c (Numpy array): consumption of households
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'

    Returns:
        C (array_like): aggregate consumption

    """

    if method == "SS":
        aggC = (c * p.omega_SS).sum(-1).sum(-1)
    elif method == "TPI":
        aggC = (c * p.omega[: p.T, :, :]).sum(-1).sum(-1)
    return aggC


def revenue(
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
    ndc_rates=None,
):
    r"""
    Calculate aggregate tax revenue.

    .. math::
        \begin{split}
            R_{t} &= \sum_{s=E}^{E+S}\sum_{j=0}^{J}\omega_{s,t}\lambda_{j}
        (T_{j,s,t} + \tau^{p}_{t}w_{t}e_{j,s}n_{j,s,t} - \theta_{j}
        w_{t} + \tau^{bq}bq_{j,s,t} + \tau^{c}_{s,t}c_{j,s,t} +
        \tau^{w}_{t}b_{j,s,t}) ... \\
            &\qquad + \sum_{m=1}^{M}\tau^{b}_{m,t}(Y_{m,t}-w_{t}L_{m,t}) -
        \tau^{b}_{m,t}\delta^{\tau}_{m,t}K^{\tau}_{m,t}
        \end{split}

    Args:
        r (array_like): the real interest rate
        w (array_like): the real wage rate
        b (Numpy array): household savings
        n (Numpy array): household labor supply
        bq (Numpy array): household bequests received
        c (Numpy array): household consumption
        Y (array_like): aggregate output
        L (array_like): aggregate labor
        K (array_like): aggregate capital
        p_m (array_like): output prices
        factor (scalar): scaling factor converting model units to
            dollars
        ubi (array_like): universal basic income household distributions
        theta (Numpy array): social security replacement rate for each
            lifetime income group
        etr_params (list): list of parameters of the effective tax rate
            functions
        e (Numpy array): effective labor units
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        ndc_rates (NDCRates): calendar paths of the NDC credited and
            discount rates (``pensions.ndc_rates_path``); None for the
            steady-state rates

    Returns:
        (tuple): aggregate tax revenue and outlay components:

            * total_tax_revenue (array_like): aggregate tax revenue
            * iit_payroll_tax_revenue (array_like): aggregate income and
              payroll tax revenue
            * agg_pension_outlays (array_like): aggregate outlays for gov't
              pensions
            * UBI_outlays (array_like): aggregate universal basic income (UBI)
              outlays
            * bequest_tax_revenue (array_like): aggregate bequest tax revenue
            * wealth_tax_revenue (array_like): aggregate wealth tax revenue
            * cons_tax_revenue (array_like): aggregate consumption tax revenue
            * business_tax_revenue (array_like): aggregate business tax revenue
            * payroll_tax_revenue (array_like): aggregate payroll tax revenue
            * iit_tax_revenue (array_like): aggregate income tax revenue

    """
    inc_pay_tax_liab = tax.income_tax_liab(
        r, w, b, n, factor, 0, None, method, e, etr_params, p
    )
    pension_benefits = pensions.pension_amount(
        r, w, n, ndc_rates, theta, 0, None, False, method, e, factor, p
    )
    bq_tax_liab = tax.bequest_tax_liab(r, b, bq, 0, None, method, p)
    w_tax_liab = tax.wealth_tax_liab(r, b, 0, None, method, p)
    if method == "SS":
        p_i, _, _ = get_io_prices(p_m, p, "SS")
        pop_weights = p.omega_SS
        iit_payroll_tax_revenue = (inc_pay_tax_liab * pop_weights).sum()
        agg_pension_outlays = (pension_benefits * pop_weights).sum()
        UBI_outlays = (ubi * pop_weights).sum()
        wealth_tax_revenue = (w_tax_liab * pop_weights).sum()
        bequest_tax_revenue = (bq_tax_liab * pop_weights).sum()
        cons_tax_revenue = (
            tax.cons_tax_liab(c, p_i, p, method) * pop_weights
        ).sum()
    elif method == "TPI":
        p_i, _, _ = get_io_prices(p_m[: p.T, :], p, "TPI")
        pop_weights = p.omega[: p.T, :, :]
        iit_payroll_tax_revenue = (
            (inc_pay_tax_liab * pop_weights).sum(1).sum(1)
        )
        agg_pension_outlays = (pension_benefits * pop_weights).sum(1).sum(1)
        UBI_outlays = (ubi[: p.T, :, :] * pop_weights).sum(1).sum(1)
        wealth_tax_revenue = (w_tax_liab * pop_weights).sum(1).sum(1)
        bequest_tax_revenue = (bq_tax_liab * pop_weights).sum(1).sum(1)
        cons_tax_revenue = (
            (tax.cons_tax_liab(c, p_i, p, method) * pop_weights).sum(1).sum(1)
        )
    # Payroll tax revenue is already inside iit_payroll_tax_revenue: each
    # household's income_payroll_tax_liab includes T_P = tau_payroll *
    # labor_income (see tax.income_tax_liab). get_payroll_tax_revenue just
    # re-derives that same amount from the aggregate wage bill so the
    # income vs payroll split can be reported; it must NOT be added into
    # the total again (that double-counted payroll revenue -- Issue #1199).
    payroll_tax_revenue = get_payroll_tax_revenue(
        w, n, e, pop_weights, iit_payroll_tax_revenue, p, method
    )
    business_tax_revenue = tax.get_biz_tax(w, Y, L, K, p_m, p, m, method).sum(
        -1
    )
    iit_revenue = iit_payroll_tax_revenue - payroll_tax_revenue

    total_tax_revenue = (
        iit_payroll_tax_revenue
        + wealth_tax_revenue
        + bequest_tax_revenue
        + cons_tax_revenue
        + business_tax_revenue
    )

    return (
        total_tax_revenue,
        iit_payroll_tax_revenue,
        agg_pension_outlays,
        UBI_outlays,
        bequest_tax_revenue,
        wealth_tax_revenue,
        cons_tax_revenue,
        business_tax_revenue,
        payroll_tax_revenue,
        iit_revenue,
    )


def get_payroll_tax_revenue(
    w, n, e, pop_weights, iit_payroll_tax_revenue, p, method
):
    r"""
    Calculate aggregate payroll tax revenue.

    How payroll tax revenue is computed depends on how the user has
    chosen to represent payroll taxes in the model.  If payroll taxes
    are included directly through the ``tau_payroll`` parameter, then
    revenue is the sum across households of the (type-specific) payroll
    tax rate times household labor income:

    .. math::
        PR_{t} = \sum_{s=E}^{E+S}\sum_{j=0}^{J}\omega_{s,j,t}
        \tau^{p}_{j,s,t}w_{t}e_{j,s,t}n_{j,s,t}

    The rate varies by age only when ``pension_regimes`` set it by
    birth cohort (see ``tax.payroll_tax_rate``).

    Otherwise, payroll taxes are assumed to be embedded in the estimated
    income and payroll tax functions (the default), and payroll tax
    revenue is separated out as a fraction ``frac_tax_payroll`` of the
    combined income and payroll tax revenue.  These two calculations are
    identical when ``tau_payroll`` is zero.

    Args:
        w (array_like): the real wage rate
        n (Numpy array): household labor supply (S x J for SS, or
            T x S x J for TPI)
        e (Numpy array): effective labor units (S x J for SS, or
            T x S x J for TPI)
        pop_weights (Numpy array): population weights for each
            household (S x J for SS, or T x S x J for TPI)
        iit_payroll_tax_revenue (array_like): aggregate income and
            payroll tax revenue
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'

    Returns:
        payroll_tax_revenue (array_like): aggregate payroll tax revenue

    """
    if np.any(p.tau_payroll != 0):
        # Payroll taxes are modeled explicitly via tau_payroll, so
        # revenue is the (type-specific) payroll tax rate times
        # household labor income, summed over all households.
        if method == "SS":
            tau_payroll = tax.payroll_tax_rate(p, None, None, "SS").reshape(
                1, p.J
            )
            labor_income = w * e * n
            payroll_tax_revenue = (
                tau_payroll * labor_income * pop_weights
            ).sum()
        else:  # TPI
            tau_payroll = tax.payroll_tax_rate(p, 0, None, "TPI", p.T, 3)
            w = w[: p.T].reshape(p.T, 1, 1)
            labor_income = w * e[: p.T, :, :] * n[: p.T, :, :]
            payroll_tax_revenue = (
                (tau_payroll * labor_income * pop_weights[: p.T, :, :])
                .sum(1)
                .sum(1)
            )
    else:
        # Payroll taxes are embedded in the income and payroll tax
        # functions, so revenue is a fraction of the combined revenue.
        if method == "SS":
            payroll_tax_revenue = (
                p.frac_tax_payroll[-1] * iit_payroll_tax_revenue
            )
        else:  # TPI
            payroll_tax_revenue = (
                p.frac_tax_payroll[: p.T] * iit_payroll_tax_revenue
            )

    return payroll_tax_revenue


def get_r_p(r, r_gov, p_m, K_vec, K_g, D, MPKg_vec, p, method):
    r"""
    Compute the interest rate on the household's portfolio of assets,
    a mix of government debt and private equity.

    .. math::
        r_{p,t} = \frac{r_{gov,t}D_{t} + r_{K,t}K_{t}}{D_{t} + K_{t}}

    Args:
        r (array_like): the real interest rate
        r_gov (array_like): the real interest rate on government debt
        p_m (array_like): good prices
        K_vec (array_like): aggregate capital demand from each industry
        K_g (array_like): aggregate public capital
        D (array_like): aggregate government debt
        MPKg_vec (array_like): marginal product of government capital
            for each industry
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'

    Returns:
        r_p (array_like): the real interest rate on the household portfolio

    """
    if method == "SS":
        tau_b = p.tau_b[-1, :]
        T = 1
    else:
        T = p.T
        tau_b = p.tau_b[: p.T, :].reshape((p.T, p.M))
        K_g = K_g.reshape((p.T, 1))
        r = r.reshape((p.T, 1))
        r_gov = r_gov.reshape((p.T, 1))
        D = D.reshape((p.T, 1))
        p_m = p_m.reshape((p.T, p.M))
        MPKg_vec = MPKg_vec.reshape((p.T, p.M))
        K_vec = K_vec.reshape((p.T, p.M))
    r_K = r + (
        ((1 - tau_b) * p_m * MPKg_vec * K_g).sum(axis=-1).reshape((T, 1))
        / K_vec.sum(axis=-1).reshape((T, 1))
    )
    r_p = ((r_gov * D) + (r_K * K_vec.sum(axis=-1).reshape((T, 1)))) / (
        D + K_vec.sum(axis=-1).reshape((T, 1))
    )

    return np.squeeze(r_p)


def get_C_m(C_vec, p, part="all"):
    r"""
    Demand for each industry's output from household consumption, in
    total or its domestic or imported part, with each good's import
    share :math:`s_i` (``import_shares``).

    .. math::
        \hat{C}^{dom}_{m,t} = \sum_{i=1}^{I}(1 - s_i)\pi_{i,m}\hat{C}_{i,t},
        \quad
        \hat{C}^{imp}_{m,t} = \sum_{i=1}^{I}s_i\pi_{i,m}\hat{C}_{i,t}

    Args:
        C_vec (array_like): consumption of each good, shape (I,) or
            (T, I)
        p (OG-Core Specifications object): model parameters
        part (str): 'all', 'domestic' or 'imported'

    Returns:
        C_m (array_like): demand by industry, shape (M,) or (T, M)

    """
    s = np.asarray(p.import_shares_c, dtype=float)
    weights = {"all": 1.0, "domestic": 1.0 - s, "imported": s}[part]
    return (np.asarray(C_vec, dtype=float) * weights) @ p.io_matrix


def get_imports(C_value, G_value, Ig_value, K_value, p, C_imports=None):
    r"""
    Imports: the import content of each final-demand category, in value.

    .. math::
        IM_t = \sum_{m=1}^{M} p_{m,t}\hat{C}^{imp}_{m,t} + s_G\, p_{g,t} G_t
        + s_{Ig}\, p_{Ig,t} I_{g,t} + s_K\, I_t

    Args:
        C_value (array_like): value of consumption at producer prices
        G_value (array_like): value of government consumption
        Ig_value (array_like): value of public infrastructure investment
        K_value (array_like): value of private investment (domestic and
            foreign-owned)
        p (OG-Core Specifications object): model parameters
        C_imports (array_like or None): value of imported consumption,
            :math:`\sum_m p_{m,t}\hat{C}^{imp}_{m,t}` (``get_C_m``); when
            None, consumption's import share (the same for every good)
            times ``C_value``

    Returns:
        imports (array_like): value of imports

    """
    s = p.import_shares_fd
    if C_imports is None:
        # one import share for every consumption good
        C_imports = p.import_shares_c[0] * C_value
    return C_imports + s[0] * G_value + s[1] * Ig_value + s[2] * K_value


def get_fixed_exports(p, method):
    """
    Exports of each industry's output set outside the balance of
    payments (``fixed_exports``, quantities in model units, for example
    sales under long-term contracts).

    Args:
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' (the last period's values) or 'TPI' (the
            first T periods)

    Returns:
        Xfix (Numpy array): fixed exports by industry, shape (M,) or
            (T, M)

    """
    if method == "SS":
        return np.asarray(p.fixed_exports)[-1, :]
    return np.asarray(p.fixed_exports)[: p.T, :]


def get_exports_by_industry(X, p_m, p, method):
    r"""
    Exports of each industry's output. Exports of total value
    :math:`X_t` are the fixed exports plus balancing exports in the
    composition ``export_shares``.

    .. math::
        X_{m,t} = x_m \frac{X_t - \sum_{m'} p_{m',t} X^{fix}_{m',t}}
        {\sum_{m'} x_{m'} p_{m',t}} + X^{fix}_{m,t}

    Args:
        X (array_like): value of exports, net exports plus imports
        p_m (array_like): industry prices (last axis industries)
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' or 'TPI', for the fixed exports

    Returns:
        X_m (array_like): quantity of each industry's output exported

    """
    p_m = np.asarray(p_m)
    Xfix = get_fixed_exports(p, method)
    p_X = (p_m * p.export_shares).sum(axis=-1)
    X_bal = np.asarray(X) - (p_m * Xfix).sum(axis=-1)
    return (X_bal / p_X)[..., np.newaxis] * p.export_shares + Xfix


def get_balancing_exports(X, p_m, p, method):
    """
    Value of the exports that balance the foreign account: total exports
    less the fixed exports, valued at industry prices.

    Args:
        X (array_like): value of exports, net exports plus imports
        p_m (array_like): industry prices (last axis industries)
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' or 'TPI'

    Returns:
        X_bal (array_like): value of the balancing exports

    """
    Xfix = get_fixed_exports(p, method)
    return np.asarray(X) - (np.asarray(p_m) * Xfix).sum(axis=-1)


def resource_constraint(Y, C, G, I_d, I_g, net_capital_flows, RM, foreign_aid):
    r"""
    Compute the error in the resource constraint.

    .. math::
      \begin{split}
        \text{rc_error} &= \hat{Y}_t - \hat{C}_t -
      \Bigl(e^{g_y}\bigl[1 + \tilde{g}_{n,t+1}\bigr]\hat{K}^d_{t+1} -
      \hat{K}^d_t\Bigr) - \delta\hat{K}_t - \hat{G}_t - \hat{I}_{g,t} ... \\
        &\qquad -\: \hat{\text{net capital outflows}}_t + \hat{RM}_t +
        \hat{\text{foreign aid}}_t
      \end{split}

    Args:
        Y (array_like): aggregate output by industry
        C (array_like): aggregate consumption by industry
        G (array_like): aggregate government spending by industry
        I_d (array_like): private investment demand for each industry
            (domestic, and foreign-owned too when several industries
            make the capital good)
        I_g (array_like): investment in government capital
        net_capital_flows (array_like): net capital outflows met by each
            industry, in its units (net of foreign investment when it is
            counted in I_d)
        RM (array_like): aggregate remittances
        foreign_aid (array_like): foreign aid payments

    Returns:
        rc_error (array_like): error in the resource constraint

    """
    rc_error = Y - C - I_d - I_g - G - net_capital_flows + RM + foreign_aid

    return rc_error


def get_capital_outflows(r, K_f, new_borrowing_f, debt_service_f, p):
    r"""
    Compute net capital outflows for open economy parameterizations

    .. math::
      \text{net capital flows} &= r_{p,t}\hat{K}^f_t ... \\
      &\quad\quad + \Bigl(e^{g_y}\bigl[1 +
      \tilde{g}_{n,t+1}\bigr]\hat{D}^f_{t+1} - \hat{D}^f_t\Bigr) -
      r_{p,t}\hat{D}^f_t \quad\forall t

    Args:
        r (array_like): the real interest rate
        K_f (array_like): aggregate capital that is foreign-owned
        new_borrowing_f (array_like): new borrowing of government debt
            from foreign investors
        debt_service_f (array_like): interest payments on government
            debt owned by foreigners
        p (OG-Core Specifications object): model parameters

    Returns:
        new_flow (array_like): net capital outflows
    """
    net_flow = (r + p.delta) * K_f - new_borrowing_f + debt_service_f

    return net_flow


def get_K_splits(B, K_demand_open, D_d, zeta_K):
    r"""
    Returns total domestic capital as well as amounts of domestic
    capital held by domestic and foreign investors separately.

    .. math::
        \begin{split}
            \hat{K}_{t} &= \hat{K}^{f}_{t} + \hat{K}^{d}_{t}\\
            \hat{K}^{d}_{t} &= \hat{B}_{t} + \hat{D}^{d}_{t}\\
            \hat{K}^{f}_{t} &= \zeta_{D}\left(\hat{K}^{open}_{t} -
                K^{d}_{t}\right)
        \end{split}

    Args:
        B (array_like): aggregate savings by domestic households
        K_demand_open (array_like): capital demand at the world
            interest rate
        D_d (array_like): governmet debt held by domestic households
        zeta_K (array_like): fraction of excess capital demand satisfied
            by foreign investors

    Returns:
        (tuple): series of capital stocks:

            * K (array_like): total capital
            * K_d (array_like): capital held by domestic households
            * K_f (array_like): capital held by foreign households

    """
    K_d = B - D_d
    if np.any(K_d < 0):
        print(
            "K_d has negative elements. Setting them "
            + "positive to prevent NAN."
        )
        K_d = np.fmax(K_d, 0.05 * B)
    K_f = zeta_K * (K_demand_open - B + D_d)
    K = K_f + K_d

    return K, K_d, K_f


def get_ptilde(p_i, tau_c, alpha_c, method="SS"):
    r"""
    Calculate price of composite good.

    .. math::
        \tilde{p}_{t} = \prod_{i=1}^{I} \left(\frac{(1 +
        \tau^{c}_{i,t})p_{i,j}}{\alpha_{i,j}}\right)^{\alpha_{i,j}}

    Args:
        p_i (array_like): prices for consumption good i
        tau_c (array_like): consumption taxes on good i
        alpha_c (array_like): consumption share parameters

    Returns:
        p_tilde (array_like): tax-inclusive price of composite good
    """
    if method == "SS":
        p_tilde = np.prod((((1 + tau_c) * p_i) / alpha_c) ** alpha_c)
    else:  # TPI case
        alpha_c = alpha_c.reshape(1, alpha_c.shape[0])
        p_tilde = np.prod((((1 + tau_c) * p_i) / alpha_c) ** alpha_c, axis=1)

    return p_tilde
