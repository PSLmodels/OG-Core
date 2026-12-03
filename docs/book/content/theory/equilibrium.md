(Chap_Eqm)=
# Equilibrium

The equilibrium for the `OG-Core` model is broadly characterized as the solution to the model for all possible periods from the current period $t=1$ to infinity $t=\infty$. However, the solution algorithm for the equilibrium makes it useful to divide the equilibrium definition into two sub-definitions.

The first equilibrium definition we characterize is the {ref}`SecSSeqlb`. This is really a long-run equilibrium concept. It is where the economy settles down after a large number of periods into the future. The distributions in the economy (e.g., population, wealth, labor supply) have settled down and remain constant from some future period $t=\bar{T}$ for the rest of time $t=\infty$.

The second equilibrium definition we characterize is the {ref}`SecNSSeqlb`. This equilibrium concept is "non-steady-state" because it characterizes equilibrium in all time periods from the current period $t=1$ to the period in which the economy has reached the steady-state $t=\bar{T}$. It is "non-steady-state" because the distributions in the economy (e.g., population, wealth, labor supply) are changing across time periods.

(SecSSeqlb)=
## Stationary Steady-State Equilibirum

In this section, we define the stationary steady-state equilibrium of the `OG-Core` model. Chapters {ref}`Chap_House` through {ref}`Chap_MarkClr` derive the equations that characterize the equilibrium of the model. However, we cannot solve for any equilibrium of the model in the presence of nonstationarity in the variables. Nonstationarity in `OG-Core` comes from productivity growth $g_y$ in the production function {eq}`EqFirmsCESprodfun`, population growth $\tilde{g}_{n,t}$ as described in {eq}`EqPopGrowthTil` the {ref}`Chap_Demog`  chapter, and the potential for unbounded growth in government debt as described in Chapter {ref}`Chap_UnbalGBC`.

We implemented an automatic government budget closure rule using government spending $G_t$ as the instrument that stabilizes the debt-to-GDP ratio at a long-term rate in {eq}`EqUnbalGBCclosure_Gt`. And we showed in Chapter {ref}`Chap_Stnrz` how to stationarize all the other characterizing equations.

We first give a general definition of the steady-state (long-run) equilibrium of the model. We then detail the computational algorithm for solving for the equilibrium in each distinct case of the model. There are three distinct cases or parameterization permutations of the model that have to do with the following specification choices.

* Baseline or reform
* Balanced budget or allow for government deficits/surpluses
* Small open economy or partially/closed economy
* Fixed baseline spending level or not (relevant only for a reform specification)

In all of the specifications of `OG-Core`, we use a two-stage fixed point algorithm to solve for the equilibrium solution. The solution is mathematically characterized by $2JS$ nonlinear equations and $2JS$ unknowns. The most straightforward and simple way to solve these equations would be a multidimensional root finder. However, because each of the equations is highly nonlinear and depends on all of the $2JS$ variables (low sparsity) and because the dimensionality $2JS$ is high, standard root finding methods are not reliable or tractable.

Our approach is to choose the minimum number of macroeconomic variables in an outer loop in order to be able to solve the household's $2JS$ Euler equations in terms of only the $\bar{n}_{j,s}$ and $\bar{b}_{j,s+1}$ variables directly, holding all other variables constant. The household system of Euler equations has a provable root solution and is orders of magnitude more tractable (less nonlinear) to solve holding these outer loop variables constant.

Moreover, with the outer-loop variables held fixed, each cohort's system of $2S$ Euler equations is not only less nonlinear but structurally sparse: every equation involves at most five of the $2S$ unknowns---a household's own age and its immediate neighbors. The root finder normally probes each unknown separately when building each step ($2S = 160$ evaluations of the system when $S = 80$), but with most equations depending on only a handful of unknowns, those affecting no common equation can be probed together, cutting the count to about seven at $S = 80$---a number set by how many neighbors couple, not by $S$. The parameter `use_sparse_FOC_jac` (default `True`) controls this; set it to `False` to use the legacy dense-finite-difference Jacobian on every call. The structure is derived in Appendix {ref}`SecAppDerivHHjac`.

```{figure} ./images/HH_jac_sparsity.png
---
name: FigHHjacSparsity
---
Sparsity pattern of the household equation Jacobian, at $S = 12$. Left: the standard finite-difference solve treats every entry of the $2S\times 2S$ matrix as live ($(2S)^2 = 576$ entries). Right: the actual structure---each Euler equation depends only on a household's own age and its immediate neighbors, leaving most entries zero (92 of 576 here; 636 of 25{,}600 at the default $S = 80$).
```

The steady-state solution method for each of the cases above is associated with a solution method that has a subset of the following outer-loop variables $\Bigl\{\bar{r}_p, \bar{r}, \bar{w}, \{\bar{p}_m\}_{m=1}^{M-1}, \bar{Y}, \overline{BQ}, \bar{G}, \overline{TR}, factor\Bigr\}$. Government consumption $\bar{G}$ is included only when industries other than industry $M$ supply government consumption ($\pi_{I+1,m}>0$ for some $m<M$, see {eq}`EqHH_pi`), because its value implied by the government budget constraint must then be consistent with the value used to determine those industries' output. When industry $M$ supplies all of it, $\bar{G}$ does not affect the output of the other industries and is not a solver unknown. For the same reason, foreign-owned capital $\bar{K}^f$ is also an outer-loop variable when industries other than $M$ make private capital goods ($\pi_{I+3,m}>0$ for some $m<M$) and $\bar{\zeta}_K>0$: foreigners' investment is then demand for those industries' output. With foreign trade by industry, the value of exports $\bar{X}$ is an outer-loop variable as well (see {ref}`SecMarkClrTrade`), since it determines the export demand for each industry's output.


(SecEqlbSSdef)=
### Stationary Steady-State Equilibrium Definition

With the stationarized model, we can now define the stationary steady-state equilibrium. This equilibrium will be long-run values of the endogenous variables that are constant over time. In a perfect foresight model, the steady-state equilibrium is the state of the economy at which the model settles after a finite amount of time, regardless of the initial condition of the model. Once the model arrives at the steady-state, it stays there indefinitely unless it receives some type of shock or stimulus.

These stationary values have all the components of growth, from productivity growth and population growth, removed as defined in {numref}`TabStnrzStatVars`. This is possible because the productivity growth rate $g_y$ and population growth rate series $\tilde{g}_{n,t}$ are exogenous. We can transform the stationary equilibrium values of the variables back to their nonstationary values by reversing the identities in {numref}`TabStnrzStatVars`.

We define a stationary steady-state equilibrium as the following.

```{admonition} **Definition: Stationary steady-state equilibrium**
:class: note
A non-autarkic stationary steady-state equilibrium in the `OG-Core` model is defined as constant allocations of stationary household labor supply $n_{j,s,t}=\bar{n}_{j,s}$ and savings $\hat{b}_{j,s+1,t+1}=\bar{b}_{j,s+1}$ for all $j$, $t$, and $E+1\leq s\leq E+S$, and constant prices $\hat{w}_t=\bar{w}$, $r_t=\bar{r}$,  $r_{p,t}=\bar{r}_p$, $\{p_{m,t}\}_{m=1}^M = \{\bar{p}_m\}_{m=1}^M$, and $p_t=\bar{p}$ for all $t$ such that the following conditions hold:
1. The population has reached its stationary steady-state distribution $\hat{\omega}_{s,t} = \bar{\omega}_s$ for all $s$ and $t$ as characterized in Section {ref}`SecDemogPopSSTP`,
2. households optimize according to {eq}`EqStnrz_eul_n`, {eq}`EqStnrz_eul_b`, {eq}`EqStnrz_eul_bS`, and {eq}`EqStnrz_cmDem2`,
3. firms in each industry optimize according to {eq}`EqStnrzFOC_L` and {eq}`EqStnrzFOC_K`,
4. government activity behaves according to {eq}`EqUnbalGBC_rate_wedge`, {eq}`EqStnrzGovBC`, {eq}`EqStnrz_rate_p`, and {eq}`EqStnrzClosureRule_Gt`, and
5. markets clear according to {eq}`EqStnrzMarkClrLab`, {eq}`EqStnrz_DtDdDf`, {eq}`EqStnrz_KtKdKf`, {eq}`EqStnrzMarkClrGoods_Mm1`, {eq}`EqStnrzMarkClrGoods_M` (or {eq}`EqStnrzMarkClrGoods_Mm1_K` and {eq}`EqStnrzMarkClrGoods_M_K` with the capital-goods row of the input-output matrix), and {eq}`EqStnrzMarkClrBQ`.

```


(SecEqlbSSsoln)=
### Steady-state solution method

The default specification of the model is the baseline specification (`baseline = True`) in which the government can run deficits and surpluses (`budget_balance = False`), in which the economy is a large partially open economy [$\zeta_D,\zeta_K\in(0,1)$], and in which baseline government spending $G$ and transfers $TR$ are not held at baseline levels (`baseline_spending = False`).  We describe the algorithm for this model configuration below and follow that with a description of how it is modified for alternative configurations.

The computational algorithm for solving for the steady-state follows the steps below.

1. Use the techniques from Section {ref}`SecDemogPopSSTP` to solve for the steady-state population distribution vector $\boldsymbol{\bar{\omega}}$ and steady-state growth rate $\bar{g}_n$ of the exogenous population process.

2. Choose an initial guess for the values of the steady-state interest rate (the after-tax marginal product of capital) $\bar{r}^i$, wage rate $\bar{w}^i$, portfolio rate of return $\bar{r}_p^i$, output prices $\{\bar{p}_m^i\}_{m=1}^{M-1}$ (prices are normalized so that the numeraire costs one: $\bar{p}_M=1$ by default, or $\sum_{m=1}^M\pi_{I+3,m}\bar{p}_m=1$ when several industries make the capital good), GDP $\bar{Y}^i$, total bequests $\overline{BQ}^{\,i}$, government consumption $\bar{G}^i$ (when industries other than $M$ supply it), total household transfers $\overline{TR}^{\,i}$, and income multiplier $factor^i$, where superscript $i$ is the iteration number. Thus, for the default baseline specification, the tuple of general-equilibrium variables is $\Bigl\{\bar{r}_p^i, \bar{r}^i, \bar{w}^i, \{\bar{p}_m^i\}_{m=1}^{M-1}, \bar{Y}^i, \overline{BQ}^i, \overline{TR}^i, factor^i\Bigr\}$, with $\bar{G}^i$ added when industries other than $M$ supply government consumption.

    1. Given $\{\bar{p}_m^i\}_{m=1}^{M-1}$, find the prices of consumption goods $\{\bar{p}_i\}_{i=1}^I$ using {eq}`EqHH_pi2`. The two optional government rows of the input-output matrix $\Pi$ similarly determine the price of government consumption, $\bar{p}_g=\sum_{m=1}^M \pi_{I+1,m}\bar{p}_m$, and the price of infrastructure investment, $\bar{p}_{I_g}=\sum_{m=1}^M \pi_{I+2,m}\bar{p}_m$.
    2. From the prices of consumption goods, determine the price of the composite consumption good, $\bar{p}$, using equation {eq}`EqCompPnorm2`.
    3. Using {eq}`Eq_tr` with $\overline{TR}^{\,i}$, find transfers to each household, $\overline{tr}_{j,s}$
    4. Use {eq}`EqStnrzTfer` to get aggregate GDP $\overline{Y}$ from steady-state transfers $\overline{TR}^i$.
    5. With $\overline{Y}$, use {eq}`EqHH_AggrRemitStnrz` to get $\overline{RM}$ and use {eq}`EqHH_IndRemitRecStnrz` to get $\overline{rm}_{j,s}$.
    6. Using the bequest transfer process, {eq}`Eq_bq` and aggregate bequests, $\overline{BQ}^{\,i}$, find $bq_{j,s}$
    7. Given values $\bar{p}^i$, $\bar{r}_{p}^i$, $\bar{w}^i$ $\overline{bq}_{j,s}$, $\overline{rm}_{j,s}$, $\overline{tr}_{j,s}$, and $factor^i$, solve for the steady-state household labor supply $\bar{n}_{j,s}$ and savings $\bar{b}_{j,s+1}$ decisions for all $j$ and $E+1\leq s\leq E+S$.

        1. Each of the $j\in 1,2,...J$ sets of $2S$ steady-state Euler equations can be solved separately. `OG-Core` parallelizes this process using the maximum number of processors possible (up to $J$ processors). Solve each system of Euler equations using a multivariate root-finder to solve the $2S$ necessary conditions of the household given by the following steady-state versions of stationarized household Euler equations {eq}`EqStnrz_eul_n`, {eq}`EqStnrz_eul_b`, and {eq}`EqStnrz_eul_bS` simultaneously for each $j$, where steady-state composite consumption $\bar{c}_{j,s}$ is given by the budget constraint {eq}`EqStnrzHHBC`.

        ```{math}
        :label: EqSS_HHBC
        \begin{aligned}
          \bar{c}_{j,s} &= \Bigl[(1 + \bar{r}_{p}^i)\bar{b}_{j,s} + \bar{w}^i e_{j,s}\bar{n}_{j,s} - \sum_{i=1}^I\left(1 + \tau_i^c\right)\bar{p}_i \bar{c}_{min,i} - e^{g_y}\bar{b}_{j,s+1} ... \\
          &\qquad + \overline{bq}_{j,s} + \overline{rm}_{j,s} + \overline{tr}_{j,s} + \overline{ubi}_{j,s} + \overline{pension}_{j,s} - \overline{tax}_{j,s}\Bigr] / \bar{p}  \\
          &\qquad\qquad\forall j\quad\text{and}\quad E+1\leq s\leq E+S \quad\text{where}\quad \bar{b}_{j,E+1}=0
        \end{aligned}
        ```

        ```{math}
        :label: EqSS_HHeul_n
          \frac{\bar{w}^i e_{j,s}}{\bar{p}}\bigl(1 - \tau^{mtrx}_{s}\bigr)(\bar{c}_{j,s})^{-\sigma} = \chi^n_{s}\biggl(\frac{b}{\tilde{l}}\biggr)\biggl(\frac{\bar{n}_{j,s}}{\tilde{l}}\biggr)^{\upsilon-1}\Biggl[1 - \biggl(\frac{\bar{n}_{j,s}}{\tilde{l}}\biggr)^\upsilon\Biggr]^{\frac{1-\upsilon}{\upsilon}} \\
          \qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\forall j \quad\text{and}\quad E+1\leq s\leq E+S \\
        ```

        ```{math}
        :label: EqSS_HHeul_b
        \begin{aligned}
          \frac{(\bar{c}_{j,s})^{-\sigma}}{\bar{p}} &= e^{-\sigma g_y}\Biggl[\chi^b_j\rho_s(\bar{b}_{j,s+1})^{-\sigma} ... \\
          &\quad\quad\quad + \beta_j\bigl(1 - \rho_s\bigr)\left(\frac{1 + \bar{r}_{p}^i\bigl[1 - \tau^{mtry}_{s+1}\bigr] - \tau^{mtrw}}{\bar{p}}\right)(\bar{c}_{j,s+1})^{-\sigma}\Biggr] \\
          &\qquad\qquad\qquad\qquad\qquad\qquad\forall j \quad\text{and}\quad E+1\leq s\leq E+S-1 \\
        \end{aligned}
        ```

        ```{math}
        :label: EqSS_HHeul_bS
          \frac{(\bar{c}_{j,E+S})^{-\sigma}}{\bar{p}} = e^{-\sigma g_y}\chi^b_j(\bar{b}_{j,E+S+1})^{-\sigma} \quad\forall j
        ```
    8. Determine from the quantity of the composite consumption good consumed by each household, $\bar{c}_{j,s}$, use equation {eq}`EqStnrz_cmDem2` to determine consumption of each output good, $\bar{c}_{m,j,s}$
    9. Using $\bar{c}_{m,j,s}$ in {eq}`EqCmt`, solve for aggregate consumption of each output good, $\bar{C}_{m}$
    10. Given values for $\bar{n}_{j,s}$ and $\bar{b}_{j,s+1}$ for all $j$ and $s$, solve for steady-state labor supply, $\bar{L}$, savings, $\bar{B}$
        1. Use $\bar{n}_{j,s}$ and the steady-state version of the stationarized labor market clearing equation {eq}`EqStnrzMarkClrLab` to get a value for $\bar{L}^{i}$.

           ```{math}
           :label: EqSS_MarkClrLab
             \bar{L} = \sum_{s=E+1}^{E+S}\sum_{j=1}^{J} \bar{\omega}_{s}\lambda_j e_{j,s}\bar{n}_{j,s}
           ```
        2. Use $\bar{b}_{j,s+1}$ and the steady-state version of the stationarized expression for total savings by domestic households {eq}`EqStnrz_Bt`to solve for $\bar{B}$.

           ```{math}
           :label: EqSS_Bt
             \bar{B} \equiv \frac{1}{1 + \bar{g}_{n}}\sum_{s=E+2}^{E+S+1}\sum_{j=1}^{J}\Bigl(\bar{\omega}_{s-1}\lambda_j\bar{b}_{j,s} + i_s\bar{\omega}_{s}\lambda_j\bar{b}_{j,s}\Bigr)
           ```
    11. Solve for the exogenous government interest rate $\bar{r}_{gov}$ using equation {eq}`EqUnbalGBC_rate_wedge`.
    12. Use {eq}`EqStnrz_DY` to find $\overline{D}$ from $\overline{Y}$
    13. Using $\overline{D}$, we can find foreign investor holdings of debt, $\overline{D}^{f}$ from {eq}`EqMarkClr_zetaD2` and then solve for domestic debt holdings through the debt market clearing condition: $\overline{D}^{d} = \overline{D} - \overline{D}^{f}$
    14. Using $\overline{Y}$, find government infrastructure investment, $\bar{I}_{g}$ from {eq}`EqStnrz_Igt`
    15. Using the law of motion of the stock of infrastructure, {eq}`EqStnrz_Kgmt`, and $\bar{I}_{g}$, solve for $\overline{K}_{g}$
    16. Find output and factor demands for the first $M-1$ industries:
        1. Use the industry resource constraints to determine the output required from each industry. For $1\leq m\leq M-1$,

           ```{math}
           :label: EqSS_Ym_IO
             \bar{Y}_m = \sum_{i=1}^I \pi_{i,m}\bar{C}_i
             + \pi_{I+1,m}\bar{G}
             + \pi_{I+2,m}\bar{I}_g
             + \pi_{I+3,m}\bar{I}_M.
           ```

           Thus, any of the first $M-1$ industries may supply inputs to household consumption, government consumption, infrastructure investment and, with the optional last row of the input-output matrix, private investment $\bar{I}_M$ (domestic and foreign-owned, {eq}`EqStnrzMarkClrGoods_IMt`; otherwise $\pi_{I+3,m}=0$ for $m<M$). The corresponding IO shares may be zero; they are not restricted to industry $M$. With foreign trade by industry, the output required from each industry is instead the domestic share of these demands plus its exports, {eq}`EqMarkClrTrade_Goods`.
        2. At an interest rate $\bar{r}$ and wage $\bar{w}$, the ratio of the firms' FOCs for capital and labor, {eq}`EqStnrzFOC_K` and {eq}`EqStnrzFOC_L`, gives the capital-labor ratio: $\frac{\bar{K}_m}{\bar{L}_m} = \frac{\gamma_m}{1-\gamma_m-\gamma_{g,m}}\left[\frac{\bar{w}\left(1 - \bar{\tau}^{corp}_m\right)}{\bar{r} +\bar{\delta}_M - \bar{\tau}^{corp}_m\bar{\delta}^{\tau}_m - \bar{\tau}^{inv}_m\bar{\delta}_M}\right]^{\varepsilon_m}$
        3. Labor demand can be found from the production function:
           ```{math}
           :label: EqSS_solveL
             \bar{L}_{m} = \left(\frac{\left(\frac{\bar{Y}_m}{\bar{Z}_m}\right)^{\frac{\varepsilon_m-1}{\varepsilon_m}} - \gamma_{g,m}^{\frac{1}{\varepsilon_m}}\bar{K}_{g,m}^{\frac{\varepsilon_m-1}{\varepsilon_m}}}{\gamma_{m}^{\frac{1}{\varepsilon_m}}\left(\frac{\bar{K}_m}{\bar{L}_m}\right)^{\frac{\varepsilon_m-1}{\varepsilon_m}} + (1-\gamma_m-\gamma_{g,m})^{\frac{1}{\varepsilon_m}}}\right)^{\frac{\varepsilon_m}{\varepsilon_m-1}}
           ```
        4. Capital demand can thus be found: $\bar{K}_{m} = \frac{\bar{K}_m}{\bar{L}_m} * \bar{L}_m$
        5. Use the steady-state world interest rate $\bar{r}^*$ and labor demand $\bar{L}_m$ to solve for private capital demand at the world interest rate $\bar{K}_m^{r^*}$ using the steady-state version of {eq}`EqFirmsMPKg_opt`

           ```{math}
           :label: EqSS_MPKg
             \bar{K}_m^{r^*} = \bar{L}_m\left(\frac{\bar{w}}{\frac{\bar{r} + \bar{\delta}_M - \bar{\tau}^{corp}_m\bar{\delta}^{\tau}_m - \bar{\tau}^{inv}_m\bar{\delta}_M}{1 - \bar{\tau}^{corp}_m}}\right)^{\varepsilon_m} \frac{\gamma_m}{(1 - \gamma_m - \gamma_{g,m})}
           ```

    17. Determine factor demands and output for industry $M$:
        1.  $\bar{L}_M = \bar{L} - \sum_{m=1}^{M-1}\bar{L}_{m}$
        2.  Find $\bar{K}_m^{r^*}$ using the steady-state version of {eq}`EqFirmsMPKg_opt`
        3.  Find total capital supply, and the split between that from domestic and foreign households: $\bar{K}$, $\bar{K}^d$, $\bar{K}^f$:
            1.  We then use this to find foreign demand for domestic capital from {eq}`eq_foreign_cap_demand`: $\bar{K}^{f} = \bar{\zeta}_{K}\sum_{m=1}^{M}\bar{K}_m^{r^*}$
            2.  Using $\bar{D}^{d}$ we can then find domestic investors' holdings of private capital as the residual from their total asset holdings: , $\bar{K}^{d} = \bar{B} - \bar{D}^{d}$
            3.  Aggregate capital supply is then determined as $\bar{K} = \bar{K}^{d} + \bar{K}^{f}$.
        4.  $\bar{K}_M = \bar{K} - \sum_{m=1}^{M-1}\bar{K}_{m}$
        5.  Use the factor demands and $\bar{K}_g$ in the production function for industry $M$ to find $\bar{Y}_M$.
        6.  Find the interest rate and wage at which industry $M$'s FOCs {eq}`EqStnrzFOC_K` and {eq}`EqStnrzFOC_L`, at industry $M$'s price $\bar{p}_M$ (one unless the capital good is the numeraire), give back the $\bar{r}$ and $\bar{w}$ used in steps 16 and 17. Starting from $\bar{r}^i$ and $\bar{w}^i$, steps 16 and 17 are repeated by Newton's method in $(\bar{r}, \log\bar{w})$. Industry $M$'s FOCs and every industry's capital-labor ratio then hold, the labor and capital markets clear, and the prices $\bar{p}_m$ found in step 3.6 make every industry's FOCs hold. These are the updated values $\bar{r}^{i'}$ and $\bar{w}^{i'}$. If $\bar{\zeta}_K=1$, the interest rate is the world interest rate and industry $M$'s capital is what remains of the capital demand at that rate, as before, so its capital FOC is not imposed.[^firm_block_note]
    18. Find an updated value for GDP, $\bar{Y}^{i'} = \sum_{m=1}^{M} \bar{p}_m\bar{Y}_m$ using {eq}`EqStnrzNomGDP`.
    19. Find a updated values for $\bar{I}_{g}^{i'}$ and $\bar{K}_g^{i'}$ using  $\bar{Y}^{i'}$ and equations {eq}`EqStnrz_Igt` and {eq}`EqStnrz_Kgmt`
3. Given updated inner-loop values based on the initial guesses for the general-equilibrium variables, solve for updated values $\Bigl\{\bar{r}_p^{i'}, \bar{r}^{i'}, \bar{w}^{i'}, \{\bar{p}_m^{i'}\}_{m=1}^{M-1}, \bar{Y}^{i'}, \overline{BQ}^{i'}, \bar{G}^{i'}, \overline{TR}^{i'}, factor^{i'}\Bigr\}$ using the remaining equations:

    1. The updated rental rate on private capital $\bar{r}^{i'}$ is found in step 2.17.
    2. The updated wage rate $\bar{w}^{i'}$ is found in step 2.17.
    3. Use $\bar{r}^{i'}$ in equation {eq}`EqUnbalGBC_rate_wedge` to get $\bar{r}_{gov}^{i'}$
    4. Use $\bar{K}_g^{i'}$ and $\bar{Y}^{i'}$ in {eq}`EqFirmsMPKg_opt` for each industry $m$ to solve for the value of the marginal product of government capital in each industry, $\overline{MPK}_{g,m}$
    5. Use $\boldsymbol{\overline{MPK}}_g$, $\bar{r}^{i'}$, $\bar{r}_{gov}^{i'}$, $\bar{D}$, and $\bar{K}$ to find the return on the households' investment portfolio $\bar{r}_{p}^{i'}$ using equation {eq}`EqStnrz_rate_p`.
    6. Use $\bar{Y}_m$, $\bar{L}_m$ in {eq}`EqStnrzFOC_L` to solve for the updates vector of prices, $\{\bar{p}_m^{i'}\}_{m=1}^{M-1}$.
    7. Use $\bar{r}_{p}^{i'}$ and $\bar{b}_{j,s}$ in {eq}`EqStnrzMarkClrBQ` to solve for updated aggregate bequests $\overline{BQ}^{i'}$.
    8. Use $\bar{Y}^{i'}$ in the long-run aggregate transfers assumption {eq}`EqStnrzTfer` to get an updated value for total transfers to households $\overline{TR}^{i'}$. Note that this $\bar{Y}^{i'}$ is different from the $\bar{Y}$ derived from the initial guess of aggregate transfers $\overline{TR}^i$ from step 2.4.
    9. Use the government budget constraint {eq}`EqStnrzGovBC`, including expenditures $\bar{p}_g^{i'}\bar{G}$ and $\bar{p}_{I_g}^{i'}\bar{I}_g$, to obtain updated government consumption $\bar{G}^{i'}$.
    10. Use $\bar{r}^{i'}$, $\bar{r}_{p}^{i}$, $\bar{w}^{i'}$, $\bar{n}_{j,s}$, and $\bar{b}_{j,s+1}$ in equation {eq}`EqSS_factor` to get an updated value for the income factor $factor^{i'}$.

        ```{math}
        :label: EqSS_factor
        \begin{aligned}
          factor^{i'} &= \frac{\text{Avg. household income in data}}{\text{Avg. household income in model}} \\
          &= \frac{\text{Avg. household income in data}}{\sum_{s=E+1}^{E+S}\sum_{j=1}^J \lambda_j\bar{\omega}_s\left(\bar{r}_{p}^{i'}\bar{b}_{j,s} + \bar{w}^{i'} e_{j,s}\bar{n}_{j,s}\right)} \quad\forall t
        \end{aligned}
        ```

4. Compare the updated general-equilibrium tuple $\Bigl\{\bar{r}_p^{i'},\bar{r}^{i'},\bar{w}^{i'},\{\bar{p}_m^{i'}\}_{m=1}^{M-1},\bar{Y}^{i'},\overline{BQ}^{i'},\bar{G}^{i'},\overline{TR}^{i'},factor^{i'}\Bigr\}$ with its guessed value. If the tuples are sufficiently close, the fixed point is the steady-state equilibrium. Otherwise, update the guess and repeat steps (2) through (4).

    1. Define a tolerance $toler_{ss,out}$ and a distance metric $\left\lVert\,\cdot\,\right\rVert$ on the space of general-equilibrium tuples. If the distance between the guessed and updated tuples is less-than-or-equal-to the tolerance, the steady-state equilibrium has been found.

       ```{math}
       :label: EqSS_toldistdone
       \begin{aligned}
        & \Biggl\lVert\left(\bar{r}_p^{i'},\bar{r}^{i'},\bar{w}^{i'},\{\bar{p}_m^{i'}\}_{m=1}^{M-1},\bar{Y}^{i'},\overline{BQ}^{i'},\bar{G}^{i'},\overline{TR}^{i'},factor^{i'}\right) ... \\
        &\qquad - \left(\bar{r}_p^{i},\bar{r}^{i},\bar{w}^{i},\{\bar{p}_m^{i}\}_{m=1}^{M-1},\bar{Y}^{i},\overline{BQ}^{i},\bar{G}^{i},\overline{TR}^{i},factor^{i}\right)\Biggr\rVert \leq toler_{ss,out}
       \end{aligned}
       ```

        1. Make sure that steady-state government spending is nonnegative $\bar{G}\geq 0$. If steady-state government spending is negative, that means the government is getting resources to supply the debt from outside the economy each period to stabilize the debt-to-GDP ratio. $\bar{G}<0$ is a good indicator of unsustainable policies.
	      1. Make sure that the industry resource constraints are satisfied, including the input-output demands for government consumption and infrastructure goods. One goods-market condition is redundant, but it provides a useful solution check.
	      2. Make sure that the government budget constraint {eq}`EqStnrzGovBC` binds.
	      3. Make sure that all the $2JS$ household Euler equations are solved to a satisfactory tolerance.

    2. If the distance metric of the original value of the outer-loop variables and the updated values is greater than the tolerance $toler_{ss,out}$, then an updated initial guess for the outer-loop variables is made as a convex combination of the first guess and the updated guess and steps (2) through (4) are repeated.

        1. The distance metric not being satisfied is the following condition.

            ```{math}
            :label: EqSS_toldistrepeat
            \begin{aligned}
              &\Biggl\lVert\left(\bar{r}_p^{i'},\bar{r}^{i'},\bar{w}^{i'},\{\bar{p}_m^{i'}\}_{m=1}^{M-1},\bar{Y}^{i'},\overline{BQ}^{i'},\bar{G}^{i'},\overline{TR}^{i'},factor^{i'}\right) ... \\
              &\qquad - \left(\bar{r}_p^{i},\bar{r}^{i},\bar{w}^{i},\{\bar{p}_m^{i}\}_{m=1}^{M-1},\bar{Y}^{i},\overline{BQ}^{i},\bar{G}^{i},\overline{TR}^{i},factor^{i}\right)\Biggr\rVert > toler_{ss,out}
            \end{aligned}
            ```

        2. If the distance metric is not satisfied {eq}`EqSS_toldistrepeat`, update the full general-equilibrium tuple, including $\bar{Y}$ and $\bar{G}$, and repeat steps (2) through (4). In a damped fixed-point implementation, $\xi_{ss}\in(0,1]$ governs the weight on the implied tuple.

           ```{math}
           :label: EqSS_updateguess
           \begin{aligned}
             & \left(\bar{r}_p^{i+1},\bar{r}^{i+1},\bar{w}^{i+1},\{\bar{p}_m^{i+1}\}_{m=1}^{M-1},\bar{Y}^{i+1},\overline{BQ}^{i+1},\bar{G}^{i+1},\overline{TR}^{i+1},factor^{i+1}\right) = ... \\
             &\qquad \xi_{ss}\left(\bar{r}_p^{i'},\bar{r}^{i'},\bar{w}^{i'},\{\bar{p}_m^{i'}\}_{m=1}^{M-1},\bar{Y}^{i'},\overline{BQ}^{i'},\bar{G}^{i'},\overline{TR}^{i'},factor^{i'}\right) + ... \\
             &\qquad(1-\xi_{ss})\left(\bar{r}_p^{i},\bar{r}^{i},\bar{w}^{i},\{\bar{p}_m^{i}\}_{m=1}^{M-1},\bar{Y}^{i},\overline{BQ}^{i},\bar{G}^{i},\overline{TR}^{i},factor^{i}\right)
           \end{aligned}
           ```

        3. In the default baseline case the outer loop has the variables of the tuple in step 2 (with scalar aggregate bequests), and one more, $\bar{G}$, when industries other than $M$ supply government consumption, another, $\bar{K}^f$, when they make private capital goods and $\bar{\zeta}_K>0$, and another, $\bar{X}$, with foreign trade by industry. We use a multidimensional root finder to set the corresponding errors to zero. Alternative closures omit or replace some elements of this tuple.

Under alternative model configurations, the solution algorithm changes slightly.  For example, when `baseline = False`, one need not solve for the $factor$, as it is determined in the baseline model solution.  When `budget_balance = True`, the guess of $\overline{TR}$ in the outer loop is replaced by the guess of $\bar{Y}$ and transfers are determined a residual from the government budget constraint given revenues and other spending policy.  When `baseline_spending = True`, $\overline{TR}$ is determined from the baseline model solution and not updated in the outer loop described above.  In this case, $\bar{Y}$ becomes an outer loop variable.

(SecSSeqlbResults)=
### Steady-state results: default specification

  [TODO: Update the results in this section.] In this section, we use the baseline calibration described in Chapter {ref}`Chap_Calib`, which includes the baseline tax law from `Tax-Calculator`, to show some steady-state results from `OG-Core`. Figures {numref}`FigSSeqlbHHcons`, {numref}`FigSSeqlbHHlab`, and {numref}`FigSSeqlbHHsave` show the household steady-state variables by age $s$ and lifetime income group $j$.

  ```{figure} ./images/HHcons_SS.png
  ---
  height: 500px
  name: FigSSeqlbHHcons
  ---
  Consumption $c_{j,s}$ by age $s$ and lifetime income group $j$
  ```

  ```{figure} ./images/HHlab_SS.png
  ---
  height: 500px
  name: FigSSeqlbHHlab
  ---
  Labor supply $n_{j,s}$ by age $s$ and lifetime income group $j$
  ```

  ```{figure} ./images/HHsav_SS.png
  ---
  height: 500px
  name: FigSSeqlbHHsave
  ---
  Savings $b_{j,s}$ by age $s$ and lifetime income group $j$
  ```

  {numref}`TabSSeqlbAggrVars` lists the steady-state prices and aggregate variable values along with some of the maximum error values from the characterizing equations.

  ```{list-table} **Steady-state prices, aggregate variables, and maximum errors**
  :header-rows: 1
  :name: TabSSeqlbAggrVars
  * - Variable
    - Value
    - Variable
    - Value
  * - $\bar{r}$
    - 0.630
    - $\bar{w}$
    - 1.148
  * - $\bar{Y}$
    - 0.630
    - $\bar{C}$
    - 0.462
  * - $\bar{I}$
    - 0.144
    - $\bar{K}$
    - 1.810
  * - $\bar{L}$
    - 0.357
    - $\bar{B}$
    - 2.440
  * - $\overline{BQ}$
    - 0.106
    - $factor$
    - 141,580
  * - $\overline{Rev}$
    - 0.096
    - $\overline{TR}$
    - 0.057
  * - $\bar{G}$
    - 0.023
    - $\bar{D}$
    - 0.630
  * - Max. abs. labor supply Euler error
    - 4.57e-13
    - Max. abs. savings Euler error
    - 8.52e-13
  * - Resource constraint error
    - -4.39e-15
    - Serial computation time
    - 1 hr. 25.9 sec.
  ```

  The steady-state computation time does not include any of the exogenous parameter computation processes, the longest of which is the estimation of the baseline tax functions which computation takes 1 hour and 15 minutes.


(SecNSSeqlb)=
## Stationary Non-Steady-State Equilibrium

  In this section, we define the stationary non-steady-state equilibrium of the `OG-Core` model. Chapters {ref}`Chap_House` through {ref}`Chap_MarkClr` derive the equations that characterize the equilibrium of the model in their non-stationarized form. And chapter {ref}`Chap_Stnrz` derives the stationarized versions of the characterizing equations. The steady-state equilibrium definition in Section {ref}`SecEqlbSSdef` defines the long-run equilibrium where the economy settles down after many periods. The non-steady-state equilibrium in this section describes the equilibrium in all periods from the current period to the steady-state. We will need the steady-state solution from Section {ref}`SecSSeqlb` to solve for the non-steady-state equilibrium transition path.


(SecEqlbNSSdef)=
### Stationary Non-Steady-State Equilibrium Definition

  We define a stationary non-steady-state equilibrium as the following.

  ```{admonition} **Definition: Stationary Non-steady-state functional equilibrium**
  :class: note
  A non-autarkic non-steady-state functional equilibrium in the `OG-Core` model is defined as stationary allocation functions of the state $\bigl\{n_{j,s,t} = \phi_{j,s}\bigl(\boldsymbol{\hat{\Gamma}}_t\bigr)\bigr\}_{s=E+1}^{E+S}$ and $\bigl\{\hat{b}_{j,s+1,t+1}=\psi_{j,s}\bigl(\boldsymbol{\hat{\Gamma}}_t\bigr)\bigr\}_{s=E+1}^{E+S}$ for all $j$ and $t$ and stationary price functions $\hat{w}(\boldsymbol{\hat{\Gamma}}_t)$, $r(\boldsymbol{\hat{\Gamma}}_t)$, and $\boldsymbol{p}(\boldsymbol{\hat{\Gamma}}_t)$  for all $t$ such that:

  1. Households have symmetric beliefs $\Omega(\cdot)$ about the evolution of the distribution of savings as characterized in {eq}`EqBeliefs`, and those beliefs about the future distribution of savings equal the realized outcome (rational expectations),

  $$
    \boldsymbol{\hat{\Gamma}}_{t+u} = \boldsymbol{\hat{\Gamma}}^e_{t+u} = \Omega^u\left(\boldsymbol{\hat{\Gamma}}_t\right) \quad\forall t,\quad u\geq 1
  $$

  2. Households optimize according to {eq}`EqStnrz_eul_n`, {eq}`EqStnrz_eul_b`, and {eq}`EqStnrz_eul_bS`,
  3. Firms optimize according to {eq}`EqStnrzFOC_L` and {eq}`EqStnrzFOC_K`,
  4. Government activity behaves according to {eq}`EqUnbalGBC_rate_wedge`, {eq}`EqStnrzGovBC`, {eq}`EqStnrz_rate_p`, and {eq}`EqStnrzClosureRule_Gt`, and
  5. Markets clear according to {eq}`EqStnrzMarkClrGoods_Mm1` (or {eq}`EqStnrzMarkClrGoods_Mm1_K` with the capital-goods row of the input-output matrix), {eq}`EqStnrzMarkClrLab`, {eq}`EqStnrz_DtDdDf`, {eq}`EqStnrz_KtKdKf`, and {eq}`EqStnrzMarkClrBQ`.

  ```


(SecEqlbNSSsoln)=
### Stationary non-steady-state solution method

This section describes the computational algorithm for the solution method for the stationary non-steady-state equilibrium described in the {ref}`SecEqlbNSSdef`. The default specification of the model is the baseline specification (`baseline = True`) in which the government can run deficits and surpluses (`budget_balance = False`), in which the economy is a large partially open economy [$\zeta_D,\zeta_K\in(0,1)$], and in which baseline government spending $G_t$ and transfers $TR_t$ are not held constant until the closure rule (`baseline_spending = False`). We describe the algorithm for this model configuration below and follow that with a description of how it is modified for alternative configurations.

The computational algorithm for the non-steady-state solution follows similar steps to the steady-state solution described in Section {ref}`SecEqlbSSsoln`. The general-equilibrium iteration tracks time paths $\Bigl\{r_{p,t}, r_t, w_t, \{p_{m,t}\}_{m=1}^{M-1}, BQ_t, G_t, TR_t\Bigr\}_{t=1}^T$. The household inner loop takes the price, bequest, and transfer paths as given, while the fiscal block updates $G_t$ from the government budget constraint. When industries other than $M$ supply government consumption, the guessed path of $G_t$ enters their output demand through the government-consumption row of the input-output matrix, so the algorithm also requires the path of $G_t$ to converge. We iterate between these steps until all of these paths reach a fixed point.

We call this solution algorithm the time path iteration (TPI) method or transition path iteration. This method was originally outlined in a series of papers between 1981 and 1985 [^citation_note] and in the seminal book {cite}`AuerbachKotlikoff:1987` [Chapter 4] for the perfect foresight case and in {cite}`NishiyamaSmetters:2007` Appendix II and {cite}`EvansPhillips:2014`[Sec. 3.1] for the stochastic case. The intuition for the TPI solution method is that the economy is infinitely lived, even though the agents that make up the economy are not. Rather than recursively solving for equilibrium policy functions by iterating on individual value functions, one must recursively solve for the policy functions by iterating on the entire transition path of the endogenous objects in the economy (see {cite}`StokeyLucas1989` [Chapter 17]).

The key assumption is that the economy will reach the steady-state equilibrium $\boldsymbol{\bar{\Gamma}}$ described in {ref}`SecEqlbSSdef` in a finite number of periods $T<\infty$ regardless of the initial state $\boldsymbol{\hat{\Gamma}}_1$. The first step in solving for the non-steady-state equilibrium transition path is to solve for the steady-state using the method described in Section {ref}`SecEqlbSSsoln`. After solving for the steady-state, one must then find a fixed point over the entire time path or transition path of endogenous objects that satisfies the characterizing equilibrium equations in every period.

The stationary non-steady state (transition path) solution algorithm has following steps.

1. Use the techniques from Section {ref}`SecDemogPopSSTP` to solve for the transition path of the stationarized population distribution matrix $\{\hat{\omega}_{s,t}\}_{s,t=E+1,1}^{E+S,T}$ and population growth rate vector $\{\tilde{g}_{n,t}\}_{t=1}^T$ of the exogenous population process.

2. Compute the steady-state solution $\{\bar{n}_{j,s},\bar{b}_{j,s+1}\}_{s=E+1}^{E+S}$ corresponding to {ref}`SecEqlbSSdef` with the {ref}`SecEqlbSSsoln`.

3. Given the initial state of the economy $\boldsymbol{\hat{\Gamma}}_1$ and steady-state solutions $\{\bar{n}_{j,s},\bar{b}_{j,s+1}\}_{s=E+1}^{E+S}$, initialize transition paths $\Bigl\{\boldsymbol{r}_p^i, \boldsymbol{r}^i, \boldsymbol{\hat{w}}^i, \{\boldsymbol{p}_m^i\}_{m=1}^{M-1}, \boldsymbol{\hat{BQ}}^i, \boldsymbol{\hat{G}}^i, \boldsymbol{\hat{TR}}^i\Bigr\}$. These paths equal their steady-state values for all $t\geq T$. We also make an initial guess for government debt in each period, $\boldsymbol{\hat{D}}^i$, which is useful on the first pass through the time path iteration algorithm.

    1. If the economy is assumed to reach the steady state by period $T$, then we must be able to solve for every cohort's decisions in period $T$ including the decisions of agents in their first period of economically relevant life $s=E+S$. This means we need to guess time paths for the outer-loop variables that extend to period $t=T+S$. However, the values of the time path of outer-loop variables for every period $t\geq T$ are simply equal to the steady-state values.
4. Using {eq}`Eq_tr` with $\boldsymbol{\hat{TR}}^{\,i}$, find transfers to each household $\hat{tr}_{j,s,t}$.
5. Using the bequest transfer process, {eq}`Eq_bq` and aggregate bequests, $\boldsymbol{\hat{BQ}}^{\,i}$, find bequests received by each household $\hat{bq}_{j,s,t}$.
6. Given time path guesses for $\boldsymbol{r}_p^i$, $\boldsymbol{\hat{w}}^i$, and $\{\boldsymbol{p}_m^i\}_{m=1}^{M-1}$, and the transition paths of household received bequests $\hat{bq}_{j,s,t}$ and government transfers to households $\hat{tr}_{j,s,t}$, we can solve for each household's lifetime decisions $\{n_{j,s,t},\hat{b}_{j,s+1,t+1}\}_{s=E+1}^{E+S}$ for all $j$, $E+1\leq s \leq E+S$, and $1\leq t\leq T+S-1$.
   1. Given the prices of production goods $\{\boldsymbol{p}_m^i\}_{m=1}^{M-1}$, find the transition paths of consumption-good prices $p_{i,t}$ using {eq}`EqHH_pi2`. The optional government rows of $\Pi$ give $p_{g,t}=\sum_{m=1}^M \pi_{I+1,m}p_{m,t}$ and $p_{I_g,t}=\sum_{m=1}^M \pi_{I+2,m}p_{m,t}$.
   2. From price of consumption goods $p_{i,t}$, determine the price of the composite consmpution good, $p_t$ using equation {eq}`EqCompPnorm2`
   3. The household problem can be solved with a multivariate root finder solving the $2S$ equations and unknowns at once for each $j$ and $1\leq t\leq T+S-1$. The root finder uses $2S$ household Euler equations  {eq}`EqStnrz_eul_n`, {eq}`EqStnrz_eul_b`, and {eq}`EqStnrz_eul_bS` to solve for each household's $2S$ lifetime decisions. The household decision rules for each type and birth cohort are solved separately.
   4. After solving the first iteration of time path iteration, subsequent initial values for the $J$, $2S$ root finding problems are based on the solution in the prior iteration. This speeds up computation further and makes the initial guess for the highly nonlinear system of equations start closer to the solution value.
7. Use the quantity of the composite consumption good consumed by each household, $\hat{c}_{j,s,t}$ and equation {eq}`EqStnrz_cmDem2` to determine consumption of each output good, $\hat{c}_{m,j,s,t}$.
8. Using $\hat{c}_{m,j,s,t}$ in {eq}`EqCmt`, solve for aggregate consumption of each output good, $\hat{C}_{m,t}$
9.  Given values for $n_{j,s,t}$ and $\hat{b}_{j,s+1,t+1}$ for all $j$, $s$, and $t$, solve for aggregate labor supply, $\hat{L}_t$, and savings, $B_t$ in each period
    1.  Use $n_{j,s,t}$ and the stationarized labor market clearing equation {eq}`EqStnrzMarkClrLab` to get a value for $\hat{L}_t^{i}$.
    2.   Use $\hat{b}_{j,s+1,t+1}$ and the stationarized expression for total savings by domestic households {eq}`EqStnrz_Bt`to solve for $\hat{B}_t^i$.
10. Solve for the exogenous government interest rate $r_{gov,t}^{i}$ using equation {eq}`EqUnbalGBC_rate_wedge`.
11. Use {eq}`EqStnrzTfer` to find $\hat{Y}_t^i$ from the guess of $\hat{TR}_t^i$
12. Using the path of output from each industry, $\hat{Y}_{m,t}$, and the household savings and labor supply decisions, $\{n_{j,s,t},\hat{b}_{j,s+1,t+1}\}_{s=E+1}^{E+S}$, compute the path of stationarizaed total tax revenue, $\hat{Revenue}_{t}^{i}$.
13. Using the long-run debt-to-GDP ratio, the path of GDP, $\hat{Y}_t^i$, the path of total tax revenue, $\hat{Revenue}_{t}^{i}$, government transfers, $\hat{TR}_t^i$, infrastructure investment, $\hat{I}_{g,t}^i$, and Equation {eq}`EqUnbalGBCclosure_Gt`, find the path of stationarized government debt, $\hat{D}_{t}^{i'}$ for all $t$.
14. Using $\hat{D}_t^i$, we can find foreign investor holdings of debt, $\hat{D}_t^{f,i}$ from {eq}`EqMarkClr_zetaD2` and then solve for domestic debt holdings through the debt market clearing condition: $\hat{D}_t^{d,i} = \bar{D}_t^i - \bar{D}_t^{f,i}$
15. Using $\hat{Y}_t^i$, find government infrastructure investment, $\hat{I}_{g,t}$ from {eq}`EqStnrz_Igt`
16. Using the law of motion of the stock of infrastructure, {eq}`EqStnrz_Kgmt`, and $\hat{I}_{g,t}$, solve for $\hat{K}_{g,t}^{i}$
17. Find output and factor demands for the first $M-1$ industries:
    1. Use the industry resource constraints to determine required output. For $1\leq m\leq M-1$,

       ```{math}
       :label: EqTPI_Ym_IO
         \hat{Y}_{m,t}=\sum_{i=1}^I \pi_{i,m}\hat{C}_{i,t}
         +\pi_{I+1,m}\hat{G}_t
         +\pi_{I+2,m}\hat{I}_{g,t}
         +\pi_{I+3,m}\hat{I}_{M,t}.
       ```

       Hence the first $M-1$ industries, as well as industry $M$, may produce inputs used for government consumption, infrastructure investment and, with the optional last row of the input-output matrix, private investment $\hat{I}_{M,t}$ (domestic and foreign-owned, {eq}`EqStnrzMarkClrGoods_IMt`; otherwise $\pi_{I+3,m}=0$ for $m<M$). With foreign trade by industry, the output required from each industry is instead the domestic share of these demands plus its exports, {eq}`EqMarkClrTrade_Goods`.
    2. At an interest rate $r_t$ and wage $\hat{w}_t$, the ratio of the firms' FOCs for capital and labor gives the capital-labor ratio: $\frac{\hat{K}_{m,t}}{\hat{L}_{m,t}} = \frac{\gamma_m}{1-\gamma_m-\gamma_{g,m}}\left[\frac{\hat{w}_t(1-\tau^{corp}_{m,t})}{r_t + \delta_{M,t} - \tau^{corp}_{m,t}\delta^{\tau}_{m,t} - \tau^{inv}_{m,t}\delta_{M,t}}\right]^{\varepsilon_m}$
    3. Labor demand can be found from the production function:

      ```{math}
      :label: EqTPI_solveL
        \hat{L}_{m,t} = \left(\frac{\left(\frac{\hat{Y}_{m,t}}{Z_{m,t}}\right)^{\frac{\varepsilon_m-1}{\varepsilon_m}} - \gamma_{g,m}^{\frac{1}{\varepsilon_m}}\hat{K}_{g,m,t}^{\frac{\varepsilon_m-1}{\varepsilon_m}}}{\gamma_{m}^{\frac{1}{\varepsilon_m}}\left(\frac{\hat{K}_{m,t}}{\hat{L}_{m,t}}\right)^{\frac{\varepsilon_m-1}{\varepsilon_m}} + (1-\gamma_m-\gamma_{g,m})^{\frac{1}{\varepsilon_m}}}\right)^{\frac{\varepsilon_m}{\varepsilon_m-1}}
      ```

    4. Capital demand can thus be found: $\hat{K}_{m,t} = \frac{\hat{K}_{m,t}}{\hat{L}_{m,t}} * \hat{L}_{m,t}$

    5. Use the interest rate $r_t^*$ and labor demand $\hat{L}_{m,t}$ to solve for private capital demand at the world interest rate $\hat{K}_{m,t}^{r^*}$ using {eq}`EqFirmsMPKg_opt`

      ```{math}
      :label: EqTP_MPKg
        \hat{K}_{m,t}^{r^*} = \hat{L}_{m,t}\left(\frac{\hat{w}_t}{\frac{r_t + \delta_{M,t} - \tau^{corp}_{m,t}\delta^{\tau}_{m,t} - \tau^{inv}_{m,t}\delta_{M,t}}{1 - \bar{\tau}_{m,t}^b}}\right)^{\varepsilon_m} \frac{\gamma_m}{(1 - \gamma_m - \gamma_{g,m})}
      ```

18. Determine factor demands and output for industry $M$:
     1. $\hat{L}_{M,t} = \hat{L}_t - \sum_{m=1}^{M-1}\hat{L}_{m,t}$
     2. Find $\hat{K}_{m,t}^{r^*}$ using {eq}`EqFirmsMPKg_opt`
     3. Find total capital supply, and the split between that from domestic and foreign households: $\hat{K}_t^{i'}$, $\hat{K}_t^d$, $\hat{K}_t^f$:
     4. We then use this to find foreign demand for domestic capital from {eq}`eq_foreign_cap_demand`: $\hat{K}_t^{f} = \zeta_{K,t}\sum_{m=1}^{M}\hat{K}_{m,t}^{r^*}$
     5. Using $\hat{D}_t^{d,i}$ we can then find domestic investors' holdings of private capital as the residual from their total asset holdings: , $\hat{K}_t^{d,i} = \hat{B}_t^i - \hat{D}_t^{d,i}$
     6. Aggregate capital supply is then determined as $\hat{K}_t^{i'} = \hat{K}_t^{d,i} + \hat{K}_t^{f,i}$.
     7. $\hat{K}_{M,t} = \hat{K}_t^{i'} - \sum_{m=1}^{M-1}\hat{K}_{m,t}$
     8. Use the factor demands and $\hat{K}_{g,t}$ in the production function for industry $M$ to find $\hat{Y}_{M,t}$
     9. Find the interest rate and wage at which industry $M$'s FOCs {eq}`EqStnrzFOC_K` and {eq}`EqStnrzFOC_L`, at industry $M$'s price $p_{M,t}$ (one unless the capital good is the numeraire), give back the $r_t$ and $\hat{w}_t$ used in steps 17 and 18, together with a scale $\kappa_t$ of consumption: industries $m<M$ produce the output in {eq}`EqTPI_Ym_IO` with consumption scaled, $\hat{Y}_{m,t}+(\kappa_t-1)\hat{C}_{m,t}$, and industry $M$'s output must equal the demand for it, $\hat{Y}_{M,t}=\kappa_t\hat{C}_{M,t}+\hat{Y}^{other}_{M,t}$, where $\hat{Y}^{other}_{M,t}$ is the rest of the demand for industry $M$'s output in the resource constraint: domestic investment, industry $M$'s shares of government consumption and infrastructure investment, and net capital outflows (which include foreign investment), less remittances and foreign aid (with the capital-goods row, as in {eq}`EqStnrzMarkClrGoods_M_K`; with foreign trade by industry, as in {eq}`EqMarkClrTrade_Goods`, where $\kappa_t$ scales the domestic share of consumption). Its path is an outer-loop guess, which starts at the steady state and is updated with the other outer-loop variables from the value each iteration implies; its distance from that value counts toward convergence (step 22). So are the paths of foreign-owned capital $\hat{K}^f_t$ and of exports $\hat{X}_t$ when they are steady-state unknowns. Starting from $r_t^i$, $\hat{w}_t^i$ and $\kappa_t=1$, steps 17 and 18 are repeated by Newton's method in $(r_t, \log\hat{w}_t, \kappa_t)$, each period separately. Industry $M$'s FOCs and every industry's capital-labor ratio then hold, and the labor and capital markets clear; the prices $p_{m,t}$ found in step 21.6 make every industry's FOCs hold. If $\zeta_{K,t}=1$, the interest rate is the world interest rate and industry $M$'s capital is what remains of the capital demand at that rate, as before. These are the updated values $r_t^{i'}$ and $\hat{w}_t^{i'}$. At the equilibrium the goods markets clear with the households' consumption, so $\kappa_t=1$; during the iteration, labor and capital beyond what the guessed demand needs are used by every industry, as the households who earn the extra income would spend it.[^static_eq_note]
19. Find an updated path for GDP, $\hat{Y}_t^{i'} = \sum_{m=1}^{M} p_{m,t} \hat{Y}_{m,t}$
20. Find a updated path for $\hat{I}_{g,t}$ and $\hat{K}_{g,t}$ using  $\hat{Y}_t^{i'}$, equations {eq}`EqStnrz_Igt` and {eq}`EqStnrz_Kgmt`
21. Given updated inner-loop values, solve for updated general-equilibrium paths $\{r_{p,t}^{i'}, r_t^{i'}, \hat{w}_t^{i'}, \boldsymbol{p}_t^{i'}, \hat{BQ}_t^{i'}, \hat{G}_t^{i'}, \hat{TR}_t^{i'}\}$ using the remaining equations (for all periods $t$ in the transition path):

    1. The updated rental rate on private capital $r_t^{i'}$ is found in step 18.
    2. The updated wage rate $\hat{w}_t^{i'}$ is found in step 18.
    3. Use $r_t^{i'}$ in equations {eq}`EqUnbalGBC_rate_wedge` to get $r_{gov,t}^{i'}$
    4. Use $\hat{K}_{g,t}^{i'}$ and $\hat{Y}_t^{i''}$ in in {eq}`EqFirmsMPKg_opt` for each industry $m$ to solve for the value of the marginal product of government capital in each industry, $MPK_{g,m,t}^{i'}$
    5. Use $\boldsymbol{MPK}_{g,t}^{i'}$, $r_t^{i'}$, $r_{gov,t}^{i'}$, $\hat{D}_t^{i'}$, and $\hat{K}_t^{i'}$ to find the return on the households' investment portfolio, $r_{p,t}^{i'}$
    6. Use $\hat{Y}_{m,t}$, $\hat{L}_{m,t}$ in {eq}`EqStnrzFOC_L` to solve for the updates vector of prices, $\boldsymbol{p}_t^{i'}$
    7. Use $r_{p,t}^{i'}$ and $\hat{b}_{j,s,t}$ in {eq}`EqStnrzMarkClrBQ` to solve for updated aggregate bequests $\hat{BQ}_t^{i'}$.
    8. Use $\hat{Y}_t^{i'}$ in the aggregate transfers assumption {eq}`EqStnrzTfer` to get an updated value for total transfers to households $\hat{TR}_t^{i'}$.
    9. Use the government budget constraint, with the expenditure terms $p_{g,t}^{i}\hat{G}_t$ and $p_{I_g,t}^{i}\hat{I}_{g,t}$ at the current price guesses, to update government consumption and debt along the transition path.

22.  The updated values for the outer loop variables are then used to compute the percentage differences between the initial and implied values:
     1. $error_{r_p} = max\left\{\frac{r_{p,t}^{i'} - r_{p,t}^i}{r_{p,t}^i}\right\}_{t=0}^{T}$
     2. $error_r = max\left\{\frac{r_{t}^{i'} - r_{t}^i}{r_{t}^i}\right\}_{t=0}^{T}$
     3. $error_w = max\left\{\frac{\hat{w}_{t}^{i'} - \hat{w}_{t}^i}{\hat{w}_{t}^i}\right\}_{t=0}^{T}$
     4. $error_p = max\left\{\frac{\boldsymbol{p}_{t}^{i'} - \boldsymbol{p}_{t}^i}{\boldsymbol{p}_{t}^i}\right\}_{t=0}^{T}$
     5. $error_{bq} =  max\left\{\frac{\hat{BQ}_{t}^{\,i'} - \hat{BQ}_{t}^{\,i}}{\hat{BQ}_{t}^{\,i}}\right\}_{t=0}^{T}$
     6. $error_{tr} = \left\{\frac{\hat{TR}_{t}^{\,i'} - \hat{TR}_{t}^{\,i}}{\hat{TR}_{t}^{\,i}}\right\}_{t=0}^{T}$
     7. $error_G = \left\{\frac{|\hat{G}_{t}^{\,i'}-\hat{G}_{t}^{\,i}|}{\max\left(|\hat{G}_{t}^{\,i'}|,|\hat{G}_{t}^{\,i}|,1\right)}\right\}_{t=0}^{T}$
     8. $error_{Y^{other}} = max\left\{\frac{|\hat{Y}_{M,t}^{other,i'} - \hat{Y}_{M,t}^{other,i}|}{\max(|\hat{Y}_{M,t}^{other,i'}|, |\hat{Y}_{M,t}^{other,i}|, 1)}\right\}_{t=0}^{T}$
     9. $error_{K^f} = max\left\{\frac{|\hat{K}_{t}^{f,i'} - \hat{K}_{t}^{f,i}|}{\max(|\hat{K}_{t}^{f,i'}|, |\hat{K}_{t}^{f,i}|, 1)}\right\}_{t=0}^{T}$
     10. $error_X = max\left\{\frac{|\hat{X}_{t}^{i'} - \hat{X}_{t}^{i}|}{\max(|\hat{X}_{t}^{i'}|, |\hat{X}_{t}^{i}|, 1)}\right\}_{t=0}^{T}$

     The error $error_G$ is used only when industries other than $M$ supply government consumption, $error_{Y^{other}}$, for the guess in step 18.9, only with several industries, $error_{K^f}$ only when industries other than $M$ make private capital goods and foreigners hold capital, and $error_X$ only with foreign trade by industry.

23. If the maximum absolute error among the general-equilibrium paths, including $error_G$, $error_{Y^{other}}$, $error_{K^f}$ and $error_X$ when they are used, is greater than the small positive tolerance $toler_{tpi,out}$, update the iterated paths and repeat steps (3) through (23).

When industries other than $M$ supply government consumption, the guessed path of $G_t$ is updated with the other paths: by the damped update shown below, or together with them under an accelerated update. So are the guessed paths of $\hat{Y}^{other}_{M,t}$, $\hat{K}^f_t$ and $\hat{X}_t$ when they are used.

  $$
   \begin{aligned}
   &\left[\boldsymbol{r}_p^{i+1}, \boldsymbol{r}^{i+1}, \boldsymbol{\hat{w}}^{i+1}, \{\boldsymbol{p}_m^{i+1}\}_{m=1}^{M-1}, \boldsymbol{\hat{BQ}}^{i+1},\boldsymbol{\hat{TR}}^{i+1}\right] = \\
   &\qquad \xi_{tpi}\left[\boldsymbol{r}_p^{i'}, \boldsymbol{r}^{i'}, \boldsymbol{\hat{w}}^{i'}, \{\boldsymbol{p}_m^{i'}\}_{m=1}^{M-1}, \boldsymbol{\hat{BQ}}^{i'},\boldsymbol{\hat{TR}}^{i'}\right] ... \\
   &\qquad + (1-\xi_{tpi})\left[\boldsymbol{r}_p^{i}, \boldsymbol{r}^{i}, \boldsymbol{\hat{w}}^{i}, \{\boldsymbol{p}_m^{i}\}_{m=1}^{M-1}, \boldsymbol{\hat{BQ}}^{i},\boldsymbol{\hat{TR}}^{i}\right]
   \end{aligned}
  $$

24. If the maximum absolute error among the general-equilibrium paths, including $error_G$, $error_{Y^{other}}$, $error_{K^f}$ and $error_X$ when they are used, is less-than-or-equal-to $toler_{tpi,out}$ in every period, then the non-steady-state equilibrium has been found.

    1. Make sure that every industry resource constraint, including the input-output demands for government consumption and infrastructure goods, is satisfied in each period. With several industries, the firm block imposes industry $M$'s condition at the guessed $\hat{Y}^{other}_{M,t}$, so this checks that the guess has converged and $\kappa_t=1$.
    2. Make sure that the government budget constraint {eq}`EqStnrzGovBC` binds in every period.
    3. Make sure that all the $(T+S)\times2JS$ household Euler equations are solved to a satisfactory tolerance in every period.

Under alternative model configurations, the solution algorithm changes slightly.  When `budget_balance = True`, the guess of $\boldsymbol{\hat{TR}}$ in the outer loop is replaced by the guess of $\boldsymbol{\hat{Y}}$ and transfers are determined a residual from the government budget constraint given revenues and other spending policy.  When `baseline_spending = True`, $\boldsymbol{\hat{TR}}$ is determined from the baseline model solution and not updated in the outer loop described above.  In this case $\boldsymbol{\hat{Y}}$ becomes variable that is updates in the outer loop.


(SecNSSeqlbResults)=
### Baseline Non-steady-state Results

[TODO: Add baseline non-steady-state results here.]


(SecEqlbFootnotes)=
## Footnotes

  This section contains the footnotes for this chapter.

  [^citation_note]: See {cite}`AuerbachEtAl:1981,AuerbachEtAl:1983`, {cite}`AuerbachKotlikoff:1983a,AuerbachKotlikoff:1983b,AuerbachKotlikoff:1983c`, and {cite}`AuerbachKotlikoff:1985`.

  [^firm_block_note]: Industry $M$ uses the labor and capital the other industries leave. If the other industries' demands did not respond to the wage and interest rate, an error in aggregate labor or capital during the iteration would fall entirely on industry $M$, and its factor prices, and so all prices, would move by about the inverse of industry $M$'s share of labor or capital. Solving for the interest rate and wage together with every industry's factor demands keeps them consistent with every industry's FOCs, so such an error no longer moves them by the inverse of industry $M$'s share. It is the same equilibrium, since at a solution every industry's FOCs give the same interest rate and wage.

  [^static_eq_note]: On the transition path the firm block also scales consumption. Without it, the outputs of industries $m<M$ are fixed at the guessed demand within an iteration, so industry $M$'s output alone takes up any difference between the labor and capital households supply and the demand at the guessed prices, which makes the transition path diverge when industry $M$ is small. The steady state does not scale consumption: its outer-loop variables are solved together by a root finder rather than by damped iteration.
