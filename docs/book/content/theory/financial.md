
(Chap_FinInt)=
# Financial Intermediary

  Domestic household wealth $W^d_{t}=B_{t}$ and foreign ownership of domestic assets $W^f_{t}$, both in terms of the numeraire good, are invested in a financial intermediary. This intermediary purchases a portfolio of government bonds and private capital in accordance with the domestic and foreign investor demand for these assets and then returns a single portfolio rate of return to all investors.

  Foreign demand for government bonds is specified in section {ref}`SecMarkClrMktClr_G` of the {ref}`Chap_MarkClr` chapter:

  ```{math}
  :label: EqMarkClr_zetaD2
    D^{f}_{t+1} = D^{f}_{t} + \zeta_{D, t}(D_{t+1} - D_{t}) \quad\forall t
  ```

  This leaves domestic investors to buy up the residual amount of government debt:

  ```{math}
  :label: EqMarkClr_DomesticDebt
    D^{d}_{t} = D_{t} - D^{f}_{t} \quad\forall t
  ```

  We assume that debt dominates the capital markets, such that domestic investor demand for capital, $K^{d}_{t}$ is given as:

  ```{math}
  :label: eq_domestic_cap_demand
    K^{d}_{t} = B_{t} - D^{d}_{t} \quad\forall t
  ```

  Foreign demand for capital is given in {ref}`SecMarkClrMktClr_K`, where $K^{f}_{t}$ is an exogenous fraction of excess capital demand at the world interest rate:

  ```{math}
  :label: eq_foreign_cap_demand
    K^{f}_t = \zeta_{K, t}ED^{K,r^*}_t \quad\forall t
  ```

  The total amount invested in the financial intermediary is thus:

  ```{math}

  \begin{aligned}
  W_{t} & = W^d_{t} + W^f_{t} \\
      & = D^d_t + K^d_t  + D^f_t + K^f_t \\
      & = D_t + K_t
  \end{aligned}
  ```

  Interest rates on private capital through the financial intermediary and on government bonds differ. The return on the portfolio of assets held in the financial intermediary is the weighted average of these two rates of return. As derived in {eq}`EqFirms_rKt` of Section {ref}`EqFirmsPosProfits`, the presence of public infrastructure in the production function means that the returns to private factors of production ($r_t$ and $w_t$) exhibit decreasing returns to scale.[^MoorePecoraro] It is assumed that competition ensures a zero profit condition among firms and the returns to public infrastructure through the returns of firms are captured by the financial intermediary and returned to share holders. The return on capital is therefore the sum of the (after-tax) returns to private and public capital.

  ```{math}
  :label: eq_rK
    r_{K,t}  = r_{t} + \frac{\sum_{m=1}^M(1 - \tau^{corp}_{m,t})p_{m,t}MPK_{g,m,t}K_{g,m,t}}{\sum_{m=1}^M K_{m,t}} \quad\forall t
  ```

  The return on the portfolio of assets held by the financial intermediary is thus a weighted average of the return to government debt $r_{gov,t}$ from {eq}`EqUnbalGBC_rate_wedge` and the adjusted return on private capital $r_{K,t}$ from {eq}`eq_rK`.

  ```{math}
  :label: eq_portfolio_return
    r_{p,t} = \frac{r_{gov,t}D_{t} + r_{K,t}K_{t}}{D_{t} + K_{t}} \quad\forall t \quad\text{where}\quad K_t \equiv \sum_{m=1}^M K_{m,t}
  ```

  By default foreign owners of domestic capital $K^f_t$ earn this same return. With `foreign_capital_paid_world_rate` set to true, they are paid instead the world interest rate $r^*_t$, the return at which they supply capital in the open-economy block ({ref}`Chap_SmOpEcn`), and the rest of the income goes to the other assets, so that the return on the portfolio of domestic capital and all government debt is

  ```{math}
  :label: eq_portfolio_return_world
    r_{p,t} = \frac{r_{gov,t}D_{t} + r_{K,t}K_{t} - r^*_t K^f_t}{D_{t} + K_{t} - K^f_t} \quad\forall t
  ```

  Foreign owners of capital are then paid $r^*_t K^f_t$ in the goods market clearing condition {eq}`EqMarkClrGoods_M`. Foreign holders of government bonds $D^f_t$ still earn $r_{p,t}$. With a nearly closed capital account the difference is small; with $\zeta_K$ close to one, foreign capital can be large relative to domestic wealth and the domestic return correspondingly high.


(SecFinfootnotes)=
## Footnotes

  This section contains the footnotes for this chapter.

  [^MoorePecoraro]: See also {cite}`MoorePecoraro:2021` for a similar treatment of government infrastructure investment, positive profits, and returns to the owners of capital.
