import logging
import numpy as np
from ogcore import aggregates as aggr

logger = logging.getLogger(__name__)

"""
------------------------------------------------------------------------
Firm functions for firms in the steady state and along the transition
path
------------------------------------------------------------------------
"""

# Floor for quantities raised to potentially negative powers in CES.
# Prevents 0^(negative) → inf/NaN when epsilon != 1.
_FLOOR = 1e-12

"""
------------------------------------------------------------------------
    Functions
------------------------------------------------------------------------
"""


def get_Y(K, K_g, L, p, method, m=-1):
    r"""
    Generates aggregate output (GDP) from aggregate capital stock,
    aggregate labor, and CES production function parameters.

    .. math::
        \hat{Y}_t &= F(\hat{K}_t, \hat{K}_{g,t}, \hat{L}_t) \\
        &\equiv Z_t\biggl[
          (\gamma)^\frac{1}{\varepsilon}
          (\hat{K}_t)^\frac{\varepsilon-1}{\varepsilon} +
          (\gamma_{g})^\frac{1}{\varepsilon}
          (\hat{K}_{g,t})^\frac{\varepsilon-1}{\varepsilon} +
          (1-\gamma-\gamma_{g})^\frac{1}{\varepsilon}
          (\hat{L}_t)^\frac{\varepsilon-1}{\varepsilon}
          \biggr]^\frac{\varepsilon}{\varepsilon-1}
          \quad\forall t

    Args:
        K (array_like): aggregate private capital
        K_g (array_like): aggregate government capital
        L (array_like): aggregate labor
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int or None): industry index

    Returns:
        Y (array_like): aggregate output

    """

    if method == "SS":
        if m is not None:
            # Set gamma_g to 0 when K_g=0 and eps=1 to remove K_g
            # from prod func
            if K_g == 0 and p.epsilon[m] <= 1:
                gamma_g = 0
                K_g = 1
            else:
                gamma_g = p.gamma_g[m]
            gamma = p.gamma[m]
            epsilon = p.epsilon[m]
            Z = p.Z[-1, m]
            if epsilon == 1:
                Y = (
                    Z
                    * (K**gamma)
                    * (K_g**gamma_g)
                    * (L ** (1 - gamma - gamma_g))
                )
            else:
                K_f = np.maximum(K, _FLOOR)
                K_g_f = np.maximum(K_g, _FLOOR)
                L_f = np.maximum(L, _FLOOR)
                Y = Z * (
                    (
                        (gamma ** (1 / epsilon))
                        * (K_f ** ((epsilon - 1) / epsilon))
                    )
                    + (
                        (gamma_g ** (1 / epsilon))
                        * (K_g_f ** ((epsilon - 1) / epsilon))
                    )
                    + (
                        ((1 - gamma - gamma_g) ** (1 / epsilon))
                        * (L_f ** ((epsilon - 1) / epsilon))
                    )
                ) ** (epsilon / (epsilon - 1))
        else:
            # Set gamma_g to 0 when K_g=0 and eps=1 to remove K_g
            # from prod func
            if K_g == 0 and np.any(p.epsilon) <= 1:
                gamma_g = p.gamma_g
                gamma_g[p.epsilon <= 1] = 0
                K_g = 1.0
            else:
                gamma_g = p.gamma_g
            gamma = p.gamma
            epsilon = p.epsilon
            Z = p.Z[-1, :]
            K_f = np.maximum(K, _FLOOR)
            K_g_f = np.maximum(K_g, _FLOOR)
            L_f = np.maximum(L, _FLOOR)
            Y = Z * (
                ((gamma ** (1 / epsilon)) * (K_f ** ((epsilon - 1) / epsilon)))
                + (
                    (gamma_g ** (1 / epsilon))
                    * (K_g_f ** ((epsilon - 1) / epsilon))
                )
                + (
                    ((1 - gamma - gamma_g) ** (1 / epsilon))
                    * (L_f ** ((epsilon - 1) / epsilon))
                )
            ) ** (epsilon / (epsilon - 1))
            Y2 = Z * (K**gamma) * (K_g**gamma_g) * (L ** (1 - gamma - gamma_g))
            Y[epsilon == 1] = Y2[epsilon == 1]
    else:  # TPI case
        if m is not None:
            # Set gamma_g to 0 when K_g=0 and eps=1 to remove K_g
            # from prod func
            if np.any(K_g == 0) and p.epsilon[m] == 1:
                gamma_g = 0
                K_g[K_g == 0] = 1.0
            else:
                gamma_g = p.gamma_g[m]
            gamma = p.gamma[m]
            epsilon = p.epsilon[m]
            Z = p.Z[: p.T, m]
            if epsilon == 1:
                Y = (
                    Z
                    * (K**gamma)
                    * (K_g**gamma_g)
                    * (L ** (1 - gamma - gamma_g))
                )
            else:
                K_f = np.maximum(K, _FLOOR)
                K_g_f = np.maximum(K_g, _FLOOR)
                L_f = np.maximum(L, _FLOOR)
                Y = Z * (
                    (
                        (gamma ** (1 / epsilon))
                        * (K_f ** ((epsilon - 1) / epsilon))
                    )
                    + (
                        (gamma_g ** (1 / epsilon))
                        * (K_g_f ** ((epsilon - 1) / epsilon))
                    )
                    + (
                        ((1 - gamma - gamma_g) ** (1 / epsilon))
                        * (L_f ** ((epsilon - 1) / epsilon))
                    )
                ) ** (epsilon / (epsilon - 1))
        else:
            # Set gamma_g to 0 when K_g=0 and eps=1 to remove K_g
            # from prod func
            if np.any(K_g == 0) and np.any(p.epsilon) == 1:
                gamma_g = p.gamma_g
                K_g[K_g == 0] = 1.0
            else:
                gamma_g = p.gamma_g
            gamma = p.gamma
            epsilon = p.epsilon
            Z = p.Z[: p.T, :]
            K_f = np.maximum(K, _FLOOR)
            K_g_f = np.maximum(K_g, _FLOOR)
            L_f = np.maximum(L, _FLOOR)
            Y = Z * (
                ((gamma ** (1 / epsilon)) * (K_f ** ((epsilon - 1) / epsilon)))
                + (
                    (gamma_g ** (1 / epsilon))
                    * (K_g_f ** ((epsilon - 1) / epsilon))
                )
                + (
                    ((1 - gamma - gamma_g) ** (1 / epsilon))
                    * (L_f ** ((epsilon - 1) / epsilon))
                )
            ) ** (epsilon / (epsilon - 1))
            Y2 = Z * (K**gamma) * (K_g**gamma_g) * (L ** (1 - gamma - gamma_g))
            Y[:, epsilon == 1] = Y2[:, epsilon == 1]

    return Y


def get_r(Y, K, p_m, p, method, m=-1):
    r"""
    This function computes the interest rate as a function of Y, K, and
    parameters using the firm's first order condition for capital
    demand.

    .. math::
        r_{t} = (1 - \tau^{corp}_t)Z_t^\frac{\varepsilon-1}{\varepsilon}
        \left[\gamma\frac{Y_t}{K_t}\right]^\frac{1}{\varepsilon} -
        \delta + \tau^{corp}_t\delta^\tau_t + \tau^{inv}_{m,t}

    Args:
        Y (array_like): output of industry m
        K (array_like): capital of industry m
        p_m (array_like): output prices
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int): index of the production industry

    Returns:
        r (array_like): the real interest rate

    """
    if method == "SS":
        delta_tau = p.delta_tau[-1, m]
        tau_b = p.tau_b[-1, m]
        tau_inv = p.inv_tax_credit[-1, m]
        p_mm = p_m[m]
    else:
        delta_tau = p.delta_tau[: p.T, m].reshape(p.T, 1)
        tau_b = p.tau_b[: p.T, m].reshape(p.T, 1)
        tau_inv = p.inv_tax_credit[: p.T, m].reshape(p.T, 1)
        p_mm = p_m[:, m].reshape(p.T, 1)
    MPK = get_MPx(Y, K, p.gamma[m], p, method, m)
    r = (
        (1 - tau_b) * p_mm * MPK
        - p.delta
        + tau_b * delta_tau
        + tau_inv * p.delta
    )

    return r


def get_w(Y, L, p_m, p, method, m=-1):
    r"""
    This function computes the wage as a function of Y, L, and
    parameters using the firm's first order condition for labor demand.

    .. math::
        w_t = Z_t^\frac{\varepsilon-1}{\varepsilon}\left[(1-\gamma-\gamma_g)
        \frac{\hat{Y}_t}{\hat{L}_t}\right]^\frac{1}{\varepsilon}

    Args:
        Y (array_like): output of industry m
        L (array_like): labor of industry m
        p_m (array_like): output prices
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int): index of the production industry

    Returns:
        w (array_like): the real wage rate

    """
    if method == "SS":
        p_mm = p_m[m]
    else:
        p_mm = p_m[:, m].reshape(p.T, 1)
    w = p_mm * get_MPx(Y, L, 1 - p.gamma[m] - p.gamma_g[m], p, method, m)

    return w


def get_KLratio_KLonly(r, p, method, m=-1, p_mm=1.0):
    r"""
    This function solves for the capital-labor ratio given the interest
    rate, r, and parameters when the production function is only a
    function of K and L.  This is used in the get_w_from_r function.

    .. math::
        \frac{K}{L} = \left(\frac{(1-\gamma)^\frac{1}{\varepsilon}}
        {\left[\frac{r_t + \delta - \tau_t^{corp}\delta_t^\tau}
        {(1 - \tau_t^{corp})\gamma^\frac{1}
        {\varepsilon}Z_t}\right]^{\varepsilon-1} -
        \gamma^\frac{1}{\varepsilon}}\right)^\frac{\varepsilon}{\varepsilon-1}

    Args:
        r (array_like): the real interest rate
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int): production industry index
        p_mm (array_like): the industry's price (one for industry M
            when it is the numeraire); the cost of capital in the
            formula is divided by it

    Returns:
        KLratio (array_like): the capital-labor ratio

    """
    if method == "SS":
        Z = p.Z[-1, m]
    else:
        length = r.shape[0]
        Z = p.Z[:length, m]
    gamma = p.gamma[m]
    epsilon = p.epsilon[m]
    if epsilon == 1:
        # Cobb-Douglas case
        # the industry's price times the marginal product of capital
        # equals the cost of capital (p_mm = 1: industry M, numeraire)
        cost_of_capital = get_cost_of_capital(r, p, method, m) / p_mm
        KLratio = ((gamma * Z) / cost_of_capital) ** (1 / (1 - gamma))
    else:
        # General CES case
        cost_of_capital = get_cost_of_capital(r, p, method, m) / p_mm
        bracket = cost_of_capital * (Z * (gamma ** (1 / epsilon))) ** -1
        denom = (bracket ** (epsilon - 1)) - (gamma ** (1 / epsilon))
        # Guard against division by zero while preserving sign
        # (negative denom is valid for some epsilon < 1 cases)
        denom = np.where(
            denom >= 0,
            np.maximum(denom, _FLOOR),
            np.minimum(denom, -_FLOOR),
        )
        KLratio = (((1 - gamma) ** (1 / epsilon)) / denom) ** (
            epsilon / (epsilon - 1)
        )

    return KLratio


def get_KLratio(r, w, p, method, m=-1):
    r"""
    This function solves for the capital-labor ratio given the interest
    rate r wage w and parameters.

    .. math::
        \frac{K}{L} = \left(\frac{\gamma}{1 - \gamma - \gamma_g}\right)
            \left(\frac{w_t}{\frac{r_t + \delta -
            \tau_t^{corp}\delta_t^{\tau}}{1 -
            \tau_t^{corp}}}\right)^\varepsilon

    Args:
        r (array_like): the real interest rate
        w (array_like): the wage rate
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int): production industry index

    Returns:
        KLratio (array_like): the capital-labor ratio

    """
    cost_of_capital = get_cost_of_capital(r, p, method, m)
    KLratio = (p.gamma[m] / (1 - p.gamma[m] - p.gamma_g[m])) * (
        w / cost_of_capital
    ) ** p.epsilon[m]
    return KLratio


def get_MPx(Y, x, share, p, method, m=-1):
    r"""
    Compute the marginal product of x (where x is K, L, or K_g)

    .. math::
        MPx = Z_t^\frac{\varepsilon-1}{\varepsilon}\left[(share)
        \frac{\hat{Y}_t}{\hat{x}_t}\right]^\frac{1}{\varepsilon}

    Args:
        Y (array_like): output
        x (array_like): input to production function
        share (scalar): share of output paid to factor x
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int): production industry index

    Returns:
        MPx (array_like): the marginal product of x
    """
    if method == "SS":
        Z = p.Z[-1, m]
    else:
        Z = p.Z[: p.T, m].reshape(p.T, 1)
        Y = Y[: p.T].reshape(p.T, 1)
        x = x[: p.T].reshape(p.T, 1)
    if np.any(x == 0):
        MPx = np.zeros_like(Y)
    else:
        x_f = np.maximum(x, _FLOOR)
        MPx = Z ** ((p.epsilon[m] - 1) / p.epsilon[m]) * (
            (share * Y) / x_f
        ) ** (1 / p.epsilon[m])

    return MPx


def get_w_from_r(r, p, method, m=-1, p_mm=1.0):
    r"""
    Solve for a wage rate from a given interest rate.  N.B. this is only
    appropriate if the production function only uses capital and labor
    as inputs.  As such, this is not used for determining the domestic
    wage rate due to the presense of public capital in the production
    function.  It is used only to determine the wage rate that affects
    the open economy demand for capital.

    .. math::
        w = (1-\gamma)^\frac{1}{\varepsilon}Z\left[(\gamma)^\frac{1}
        {\varepsilon}\left(\frac{(1-\gamma)^\frac{1}{\varepsilon}}
        {\left[\frac{r + \delta - \tau^{corp}\delta^\tau}{(1 - \tau^{corp})
        \gamma^\frac{1}{\varepsilon}Z}\right]^{\varepsilon-1} -
        \gamma^\frac{1}{\varepsilon}}\right) +
        (1-\gamma)^\frac{1}{\varepsilon}\right]^\frac{1}{\varepsilon-1}

    Args:
        r (array_like): the real interest rate
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int or None): production industry index
        p_mm (array_like): the industry's price (one for industry M
            when it is the numeraire); the wage is p_mm times the
            marginal product of labor at the capital-labor ratio where
            p_mm times the marginal product of capital equals the cost
            of capital

    Returns:
        w (array_like): the real wage rate

    """
    KLratio = get_KLratio_KLonly(r, p, method, m, p_mm)

    if method == "TPI":
        Z = p.Z[: p.T, m]
    else:
        Z = p.Z[-1, m]
    gamma = p.gamma[m]
    epsilon = p.epsilon[m]
    if epsilon == 1:
        # Cobb-Douglas case
        w = (1 - gamma) * Z * (KLratio**gamma)
    else:
        # General CES case
        w = (
            ((1 - gamma) ** (1 / epsilon))
            * Z
            * (
                (
                    (gamma ** (1 / epsilon))
                    * (KLratio ** ((epsilon - 1) / epsilon))
                    + ((1 - gamma) ** (1 / epsilon))
                )
                ** (1 / (epsilon - 1))
            )
        )

    # in units of the numeraire: the industry's price times its MPL
    return p_mm * w


def get_unit_cost_KLonly(w, r, p, method, m=-1):
    r"""
    Price at which industry m breaks even at wage w and interest rate r
    when its production function uses only capital and labor: the cost
    function dual to get_w_from_r, so that
    ``get_w_from_r(r, p, method, m, p_mm=get_unit_cost_KLonly(w, r, p,
    method, m))`` returns w.

    .. math::
        c_{m,t} = \frac{1}{Z_{m,t}}\left[\gamma_m\rho_{m,t}^{1-\varepsilon_m}
        + (1-\gamma_m)w_t^{1-\varepsilon_m}\right]^\frac{1}{1-\varepsilon_m}

    and, in the Cobb-Douglas case,
    :math:`c_{m,t} = \frac{1}{Z_{m,t}}\left(\frac{\rho_{m,t}}{\gamma_m}
    \right)^{\gamma_m}\left(\frac{w_t}{1-\gamma_m}\right)^{1-\gamma_m}`,
    with :math:`\rho_{m,t}` the cost of capital.

    Args:
        w (array_like): the wage rate
        r (array_like): the real interest rate
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' or 'TPI'
        m (int): production industry index

    Returns:
        cost (array_like): the industry's unit cost
    """
    rho = get_cost_of_capital(r, p, method, m)
    if method == "SS":
        Z = p.Z[-1, m]
    else:
        Z = p.Z[: np.asarray(r).shape[0], m]
    gamma = p.gamma[m]
    epsilon = p.epsilon[m]
    if epsilon == 1:
        return ((rho / gamma) ** gamma * (w / (1 - gamma)) ** (1 - gamma)) / Z
    return (
        gamma * rho ** (1 - epsilon) + (1 - gamma) * w ** (1 - epsilon)
    ) ** (1 / (1 - epsilon)) / Z


def get_w_open(world_r, p, method):
    r"""
    Wage consistent with the world interest rate, for the capital demand
    of the open economy: the wage at which the numeraire, made with
    capital and labor at the world interest rate, costs one. The
    numeraire is industry M's output, or, when several industries make
    the private capital good, that good, a fixed bundle of industries'
    output (``io_matrix_K``):

    .. math::
        \sum_{m=1}^{M}\pi_{I+3,m}\,c_m(w^{open}_t, r^*_t) = 1

    with :math:`c_m` the unit cost of get_unit_cost_KLonly. Every
    industry in the bundle enters, so the result does not depend on the
    order of the industries; with industry M as the numeraire it is
    get_w_from_r for industry M.

    Args:
        world_r (array_like): the world interest rate
        p (OG-Core Specifications object): model parameters
        method (str): 'SS' or 'TPI'

    Returns:
        w_open (array_like): the wage at the world interest rate
    """
    weights = np.asarray(p.io_matrix_K, dtype=float)
    if not np.any(weights[:-1] != 0):
        return get_w_from_r(world_r, p, method, m=-1, p_mm=1.0)
    world_r = np.asarray(world_r, dtype=float)
    inds = np.flatnonzero(weights)

    def excess(w):
        cost = sum(
            weights[m] * get_unit_cost_KLonly(w, world_r, p, method, m)
            for m in inds
        )
        return cost - 1.0

    # the bundle's cost rises with the wage: bisect on the log wage
    lo = np.full(world_r.shape, -30.0)
    hi = np.full(world_r.shape, 30.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        above = excess(np.exp(mid)) > 0
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.exp(0.5 * (lo + hi))


def get_K_KLonly(L, r, p, method, m=-1):
    r"""
    Generates vector of aggregate capital when the production function
    uses only K and L as inputs. Use with the open economy options.

    .. math::
        K_{t} = \frac{K_{t}}{L_{t}} \times L_{t}

    Args:
        L (array_like): aggregate labor
        r (array_like): the real interest rate
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int or None): production industry index

    Returns:
        K (array_like): aggregate capital demand

    """
    KLratio = get_KLratio_KLonly(r, p, method, m)
    K = KLratio * L

    return K


def get_L_from_Y(w, Y, p, method):
    r"""
    Find aggregate labor L from output Y and wages w

    .. math::
        L_{t} = \frac{(1 - \gamma - \gamma_g) Z_{t}^{\varepsilon-1}
        Y_{t}}{w_{t}^{\varepsilon}}

    Args:
        w (array_like): the wage rate
        Y (array_like): aggregate output
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'

    Returns:
        L (array_like): firm labor demand

    """
    if method == "SS":
        Z = p.Z[-1]
    else:
        Z = p.Z[: p.T]
    L = ((1 - p.gamma - p.gamma_g) * Z ** (p.epsilon - 1) * Y) / (w**p.epsilon)

    return L


def get_K(r, w, L, p, method, m=-1):
    r"""
    Get K from r, w, L.  For determining capital demand for open
    economy case.

    .. math::
        K_{t} = \frac{K_{t}}{L_{t}} \times L_{t}

    Args:
        r (array_like): the real interest rate
        w (array_like): the wage rate
        L (array_like): aggregate labor
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int or None): production industry index

    Returns:
        K (array_like): aggregate capital demand

    """
    KLratio = get_KLratio(r, w, p, method, m)
    K = KLratio * L

    return K


def get_cost_of_capital(r, p, method, m=-1):
    r"""
    Compute the cost of capital.

    .. math::
        \rho_{m,t} = \frac{r_{t} + \delta_{M,t} - \tau^{b}_{m,t}
        \delta^{\tau}_{m,t} - \tau^{inv}_{m,t}\delta_{M,t}}{1 - \tau^{b}_{m,t}}

    Args:
        r (array_like): the real interest rate
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or 'TPI'
        m (int or None): production industry index

    Returns:
        cost_of_capital (array_like): cost of capital
    """
    if m is None:
        if method == "SS":
            tau_b = p.tau_b[-1, :]
            delta_tau = p.delta_tau[-1, :]
            tau_inv = p.inv_tax_credit[-1, :]
        else:
            tau_b = p.tau_b[: p.T, :]
            delta_tau = p.delta_tau[: p.T, :]
            tau_inv = p.inv_tax_credit[: p.T, :]
            r = r.reshape(p.T, 1)
    else:
        if method == "SS":
            tau_b = p.tau_b[-1, m]
            delta_tau = p.delta_tau[-1, m]
            tau_inv = p.inv_tax_credit[-1, m]
        else:
            tau_b = p.tau_b[: p.T, m]
            delta_tau = p.delta_tau[: p.T, m]
            tau_inv = p.inv_tax_credit[: p.T, m]
            r = r.reshape(p.T)

    cost_of_capital = (r + p.delta - tau_b * delta_tau - tau_inv * p.delta) / (
        1 - tau_b
    )

    return cost_of_capital


def get_pm(w, Y_vec, L_vec, p, method):
    r"""
    Find prices for outputs from each industry.

    .. math::
         p_{m,t}=\frac{w_{t}}{\left((1-\gamma_m-\gamma_{g,m})
        \frac{\hat{Y}_{m,t}}{\hat{L}_{m,t}}\right)^{\varepsilon_m}}

    Args:
        w (array_like): the wage rate
        Y_vec (array_like): output for each industry
        L_vec (array_like): labor demand for each industry
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or 'TPI'

    Returns:
        p_m (array_like): output prices for each industry
    """
    if method == "SS":
        Y = Y_vec.reshape(1, p.M)
        L = L_vec.reshape(1, p.M)
        T = 1
    else:
        Y = Y_vec.reshape((p.T, p.M))
        L = L_vec.reshape((p.T, p.M))
        T = p.T
    p_m = np.zeros((T, p.M))
    for m in range(p.M):  # TODO: try to get rid of this loop
        MPL = get_MPx(
            Y[:, m], L[:, m], 1 - p.gamma[m] - p.gamma_g[m], p, method, m
        ).reshape(T)
        p_m[:, m] = w / MPL
    if method == "SS":
        p_m = p_m.reshape(p.M)
    return p_m


def get_KY_ratio(r, p_m, p, method, m=-1):
    r"""
    Get capital output ratio from FOC for interest rate.

    .. math::
        \frac{\hat{K}_{m,t}}{\hat{Y}_{m,t}}=\gamma_{m}
        \left(\frac{p_{m,t}Z_{m,t}^{\frac{\varepsilon_m-1}
        {\varepsilon_m}}}{\rho_{m,t}}\right)^{\varepsilon_m}

    Args:
        r (array_like): the real interest rate
        p_m (array_like): output prices for each industry
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or 'TPI'

    Returns:
        KY_ratio (array_like): capital output ratio
    """
    cost_of_capital = get_cost_of_capital(r, p, method, m)
    if method == "SS":
        KY_ratio = (
            p.gamma[m]
            * (
                (p_m[m] * p.Z[-1, m] ** ((p.epsilon[m] - 1) / p.epsilon[m]))
                / cost_of_capital
            )
            ** p.epsilon[m]
        )
    else:
        KY_ratio = (
            p.gamma[m]
            * (
                (
                    p_m[:, m]
                    * p.Z[: p.T, m] ** ((p.epsilon[m] - 1) / p.epsilon[m])
                )
                / cost_of_capital
            )
            ** p.epsilon[m]
        )

    return KY_ratio


def solve_L(Y, K, K_g, p, method, m=-1):
    r"""
    Solve for labor supply from the production function

    .. math::
         \hat{L}_{m,t} = \left(\frac{\left(\frac{\hat{Y}_{m,t}}
            {Z_{m,t}}\right)^{\frac{\varepsilon_m-1}{\varepsilon_m}} -
            \gamma_{m}^{\frac{1}{\varepsilon_m}}\hat{K}_{m,t}^
            {\frac{\varepsilon_m-1}{\varepsilon_m}} -
            \gamma_{g,m}^{\frac{1}{\varepsilon_m}}\hat{K}_{g,m,t}^
            {\frac{\varepsilon_m-1}{\varepsilon_m}}}
            {(1-\gamma_m-\gamma_{g,m})^{\frac{1}{\varepsilon_m}}}
            \right)^{\frac{\varepsilon_m}{\varepsilon_m-1}}

    Args:
        Y (array_like): output for each industry
        K_vec (array_like): capital demand for each industry
        K_g (array_like): public capital stock
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or 'TPI'
        m (int or None): index of industry to compute L for (None will
            compute L for all industries)

    Returns:
        L (array_like): labor demand each industry

    """
    gamma = p.gamma[m]
    gamma_g = p.gamma_g[m]
    epsilon = p.epsilon[m]
    if method == "SS":
        Z = p.Z[-1, m]
    else:
        Z = p.Z[: p.T, m]
    try:
        if K_g == 0:
            K_g = 1.0
            gamma_g = 0
    except Exception:
        if np.any(K_g == 0):
            K_g[K_g == 0] = 1.0
            gamma_g = 0
    if epsilon == 1.0:
        L = (Y / (Z * K**gamma * K_g**gamma_g)) ** (1 / (1 - gamma - gamma_g))
    else:
        Y_f = np.maximum(Y, _FLOOR)
        K_f = np.maximum(K, _FLOOR)
        K_g_f = np.maximum(K_g, _FLOOR)
        numer = (
            (Y_f / Z) ** ((epsilon - 1) / epsilon)
            - gamma ** (1 / epsilon) * K_f ** ((epsilon - 1) / epsilon)
            - gamma_g ** (1 / epsilon) * K_g_f ** ((epsilon - 1) / epsilon)
        )
        numer = np.maximum(numer, _FLOOR)
        L = (numer / ((1 - gamma - gamma_g) ** (1 / epsilon))) ** (
            epsilon / (epsilon - 1)
        )

    return L


def get_L_from_KLratio(Y, KLratio, K_g, p, method, m=-1):
    r"""
    Find labor demand from output and the capital-labor ratio, using
    the production function.

    .. math::
        \hat{L}_{m,t} = \left(\frac{\left(\frac{\hat{Y}_{m,t}}
        {Z_{m,t}}\right)^{\frac{\varepsilon_m-1}{\varepsilon_m}} -
        \gamma_{g,m}^{\frac{1}{\varepsilon_m}}\hat{K}_{g,m,t}^
        {\frac{\varepsilon_m-1}{\varepsilon_m}}}
        {\gamma_{m}^{\frac{1}{\varepsilon_m}}
        \left(\frac{\hat{K}_{m,t}}{\hat{L}_{m,t}}\right)^
        {\frac{\varepsilon_m-1}{\varepsilon_m}} +
        (1-\gamma_m-\gamma_{g,m})^{\frac{1}{\varepsilon_m}}}
        \right)^{\frac{\varepsilon_m}{\varepsilon_m-1}}

    Args:
        Y (array_like): output of industry m
        KLratio (array_like): capital-labor ratio of industry m
        K_g (array_like): public capital stock
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        m (int): index of the production industry

    Returns:
        L (array_like): labor demand of industry m
    """
    gamma = p.gamma[m]
    epsilon = p.epsilon[m]
    if method == "SS":
        Z = p.Z[-1, m]
    else:
        Z = p.Z[: p.T, m]
    # public capital drops out of production when there is none
    gamma_g = np.where(np.asarray(K_g) == 0, 0.0, p.gamma_g[m])
    K_g = np.where(np.asarray(K_g) == 0, 1.0, K_g)
    if epsilon == 1:
        L = (Y / (Z * KLratio**gamma * K_g**gamma_g)) ** (1 / (1 - gamma_g))
    else:
        rho = (epsilon - 1) / epsilon
        numer = (np.maximum(Y, _FLOOR) / Z) ** rho - gamma_g ** (
            1 / epsilon
        ) * np.maximum(K_g, _FLOOR) ** rho
        denom = gamma ** (1 / epsilon) * KLratio**rho + (
            1 - gamma - gamma_g
        ) ** (1 / epsilon)
        L = np.maximum(numer / denom, _FLOOR) ** (1 / rho)

    return L


def get_factor_demands(r, w, L, B, D_d, Y_vec, K_g, p, method):
    r"""
    Find capital and labor demand by industry at a given interest rate
    and wage.  Industries :math:`m<M` produce the output demanded of
    them with the capital-labor ratio that minimizes their cost.
    Industry M uses the labor and capital they leave.

    .. math::
        \begin{split}
        \hat{K}_{m,t} &= \frac{\hat{K}_{m,t}}{\hat{L}_{m,t}}
            \hat{L}_{m,t}, \quad \hat{L}_{m,t}\ \text{from
            production,} \quad m<M \\
        \hat{L}_{M,t} &= \hat{L}_t - \sum_{m<M}\hat{L}_{m,t}, \quad
        \hat{K}_{M,t} = \hat{K}_t - \sum_{m<M}\hat{K}_{m,t}
        \end{split}

    Args:
        r (array_like): the real interest rate
        w (array_like): the wage rate
        L (array_like): aggregate labor supply
        B (array_like): domestic savings: household savings and the
            FDC fund's assets, which hold capital and domestic
            government debt
        D_d (array_like): government debt held by domestic households
        Y_vec (array_like): output by industry, industry M's entry is
            replaced
        K_g (array_like): public capital stock
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'

    Returns:
        (tuple): demands by industry and capital stocks:

            * K_vec (array_like): capital demand by industry
            * L_vec (array_like): labor demand by industry
            * Y_vec (array_like): output by industry
            * K (array_like): total capital
            * K_d (array_like): capital held by domestic households
            * K_f (array_like): capital held by foreign households
            * K_demand_open (array_like): capital demand at the world
              interest rate
    """
    if method == "SS":
        world_r = p.world_int_rate[-1]
        zeta_K = p.zeta_K[-1]
    else:
        world_r = p.world_int_rate[: p.T]
        zeta_K = p.zeta_K[: p.T]
    # Find wage rate consistent with open economy interest rate: the wage
    # at which the numeraire costs one at the world interest rate, with
    # every industry that makes it (an approximation: capital and labor
    # only, as in get_w_from_r)
    w_open = get_w_open(world_r, p, method)
    K_vec = np.zeros_like(Y_vec)
    L_vec = np.zeros_like(Y_vec)
    Y_vec = Y_vec.copy()
    K_demand_open = 0.0
    for m in range(p.M - 1):
        KLratio = get_KLratio(r, w, p, method, m)
        L_vec[..., m] = get_L_from_KLratio(
            Y_vec[..., m], KLratio, K_g, p, method, m
        )
        K_vec[..., m] = KLratio * L_vec[..., m]
        K_demand_open = K_demand_open + get_K(
            world_r, w_open, L_vec[..., m], p, method, m
        )
    # Find output, labor demand, capital demand for industry M
    L_vec[..., -1] = np.maximum(0.001, L - L_vec.sum(-1))
    K_demand_open = K_demand_open + get_K(
        world_r, w_open, L_vec[..., -1], p, method, -1
    )
    K, K_d, K_f = aggr.get_K_splits(B, K_demand_open, D_d, zeta_K)
    K_vec[..., -1] = np.maximum(0.001, K - K_vec.sum(-1))
    Y_vec[..., -1] = get_Y(K_vec[..., -1], K_g, L_vec[..., -1], p, method, -1)

    return K_vec, L_vec, Y_vec, K, K_d, K_f, K_demand_open


def solve_w_r(
    r,
    w,
    L,
    B,
    D_d,
    Y_vec,
    K_g,
    p,
    method,
    C_m=None,
    Y_M_other=None,
    p_M=None,
):
    r"""
    Solve for the interest rate and wage at which the labor and
    capital industries :math:`m<M` demand at those prices
    (``get_factor_demands``) leave industry M the labor and capital
    whose marginal products are those prices.  Industry M's first
    order conditions and every industry's capital-labor ratio then
    hold, and the labor and capital markets clear; the outer loop sets
    the prices of industries :math:`m<M` from their first order
    conditions for labor (``get_pm``).

    .. math::
        w_t = p_{M,t}MPL_{M,t}(\hat{K}_{M,t}(r_t, w_t),
        \hat{L}_{M,t}(r_t, w_t)),
        \quad r_t = r_{M,t}(\hat{K}_{M,t}(r_t, w_t),
        \hat{L}_{M,t}(r_t, w_t))

    where :math:`r_{M,t}` is the interest rate from industry M's first
    order condition for capital at its price :math:`p_{M,t}` (one
    unless the capital good is the numeraire).

    If the consumption demand for each industry's output ``C_m`` and
    the other demand for industry M's output ``Y_M_other`` are given,
    consumption is also scaled by :math:`\kappa_t` so that industry
    M's output equals the demand for it:

    .. math::
        \hat{Y}_{m,t} = \hat{Y}^{0}_{m,t} + (\kappa_t - 1)\hat{C}_{m,t},
        \quad m<M, \qquad
        \hat{Y}_{M,t} = \kappa_t\hat{C}_{M,t} + \hat{Y}^{other}_{M,t}

    so that labor and capital beyond what the guessed demand needs are
    used by every industry, as the households who earn the extra income
    would spend it, rather than by industry M alone.  At an equilibrium
    the goods markets clear with households' consumption, so
    :math:`\kappa_t = 1`.

    Each period is solved separately by Newton's method in
    :math:`(r_t, \log w_t)`, and :math:`\kappa_t` if used, starting
    from the guesses and :math:`\kappa_t=1`.  If :math:`\zeta_K=1`
    the interest rate is the world interest rate and industry M's
    capital is what remains of the capital demand at that rate, so its
    capital first order condition is not imposed.  With one industry
    the interest rate and wage do not depend on the other unknowns.

    Args:
        r (array_like): guess of the real interest rate
        w (array_like): guess of the wage rate
        L (array_like): aggregate labor supply
        B (array_like): domestic savings: household savings and the
            FDC fund's assets, which hold capital and domestic
            government debt
        D_d (array_like): government debt held by domestic households
        Y_vec (array_like): output demanded of each industry
        K_g (array_like): public capital stock
        p (OG-Core Specifications object): model parameters
        method (str): adjusts calculation dimensions based on 'SS' or
            'TPI'
        C_m (array_like or None): consumption demand for each
            industry's output (its domestic share, with foreign trade
            by industry), included in ``Y_vec``
        Y_M_other (array_like or None): demand for industry M's output
            other than consumption
        p_M (array_like or None): guess of industry M's price, used in
            its first order conditions and, when the capital good is the
            numeraire, in the wage at the world interest rate (None: one)

    Returns:
        (tuple): prices and demands:

            * r (array_like): the real interest rate
            * w (array_like): the wage rate
            * K_vec, L_vec, Y_vec, K, K_d, K_f, K_demand_open: as
              returned by ``get_factor_demands`` at these prices
    """
    if method == "SS":
        p_m = np.ones(p.M)
        world_r = p.world_int_rate[-1]
        small_open = p.zeta_K[-1] == 1
    else:
        p_m = np.ones((p.T, p.M))
        world_r = p.world_int_rate[: p.T]
        small_open = p.zeta_K[: p.T] == 1
    # industry M's price: its first order conditions give the wage and
    # interest rate in units of the numeraire
    if p_M is not None:
        p_m[..., -1] = p_M
    scale_C = C_m is not None and p.M > 1

    def errors(x):
        r, w, lam = x[0], np.exp(x[1]), x[-1]
        Y_dem = Y_vec
        if scale_C:
            Y_dem = Y_vec + (lam - 1)[..., None] * C_m
        # the wage at the world interest rate is in units of the
        # numeraire: industry M's price enters it only when the capital
        # good is the numeraire
        K_vec, L_vec, Y_vec_r, K, K_d, K_f, K_open = get_factor_demands(
            r,
            w,
            L,
            B,
            D_d,
            Y_dem,
            K_g,
            p,
            method,
        )
        r_M = np.squeeze(
            get_r(Y_vec_r[..., -1], K_vec[..., -1], p_m, p, method, -1)
        )
        w_M = np.squeeze(
            get_w(Y_vec_r[..., -1], L_vec[..., -1], p_m, p, method, -1)
        )
        r_M = np.where(small_open, world_r, r_M)
        e = [r_M - r, np.log(np.maximum(w_M, _FLOOR)) - x[1]]
        if scale_C:
            Y_M = Y_vec_r[..., -1]
            e.append((Y_M - lam * C_m[..., -1] - Y_M_other) / Y_M)
        demands = (K_vec, L_vec, Y_vec_r, K, K_d, K_f, K_open)
        return np.array(e), (r_M, w_M) + demands

    x = [np.asarray(r, dtype=float), np.log(np.asarray(w, dtype=float))]
    if scale_C:
        x.append(np.ones_like(x[0]))
    x = np.array(x)
    e, out = errors(x)
    if p.M == 1 and not scale_C:
        return out
    n = x.shape[0]
    h = 1e-7
    for _ in range(100):
        err = np.abs(e).sum(axis=0)
        if np.max(err) < 1e-12:
            break
        # Jacobian of the errors by finite differences; each period's
        # system is independent of the others
        J = np.empty((n, n) + x.shape[1:])
        for k in range(n):
            x_h = x.copy()
            x_h[k] = x_h[k] + h
            J[:, k] = (errors(x_h)[0] - e) / h
        # move the period axis first to solve each period's system
        J_t = np.moveaxis(J.reshape(n, n, -1), -1, 0)
        e_t = np.moveaxis(e.reshape(n, -1), -1, 0)
        dx = -np.linalg.solve(J_t, e_t[..., None])[..., 0]
        dx = np.moveaxis(dx, 0, -1).reshape(x.shape)
        # halve the step in periods where it does not reduce the error
        step = np.ones_like(x[0])
        for _ in range(30):
            x_new = x + step * dx
            e_new, out_new = errors(x_new)
            worse = ~(np.abs(e_new).sum(axis=0) < err)
            if not np.any(worse):
                break
            step = np.where(worse, step / 2, step)
        x, e, out = x_new, e_new, out_new
    err = np.abs(e).sum(axis=0)
    if not np.all(np.isfinite(err)):
        logger.warning(
            "The interest rate and wage of the firm block are not finite "
            f"in {int(np.sum(~np.isfinite(err)))} period(s)"
        )
    elif np.max(err) > 1e-8:
        logger.warning(
            "The interest rate and wage of the firm block did not solve "
            f"in every period: largest error {np.max(err):.2e}"
        )

    return out


def adj_cost(K, Kp1, p, method):
    r"""
    Firm capital adjstment costs

    ..math::
        \Psi(K_{t}, K_{t+1}) = \frac{\psi}{2}\biggr(
          \frac{\biggr(\frac{I_{t}}{K_{t}}-\mu\biggl)^{2}}
          {\frac{I_{t}}{K_{t}}}\biggl)

    Args:
        K (array-like): Current period capital stock
        Kp1 (array-like): One-period ahead capital stock
        p (OG-USA Parameters class object): Model parameters
        method (str): 'SS' or 'TPI'

    Returns
        Psi (array-like): Capital adjustment costs per unit of investment
    """
    if method == "SS":
        ac_method = "total_ss"
    else:
        ac_method = "total_tpi"
    Inv = aggr.get_I(None, Kp1, K, p, ac_method)

    Psi = ((p.psi / 2) * (Inv / K - p.mu) ** 2) / (Inv / K)

    return Psi
