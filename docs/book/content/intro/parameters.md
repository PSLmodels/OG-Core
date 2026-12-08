Model parameters
=================

This section contains documentation of the models parameters in a format
that is easy to search and print.
The model parameters are grouped here roughly in line with the
organization of the theory in the `OG-Core` documentation.



## Household Parameters

### Behavioral Assumptions

####  `frisch`  
_Description:_ Frisch elasticity of labor supply.  
_Notes:_ See Altonji (JPE, 1986) and Peterman (Econ Inquiry, 2016) for estimates of the Frisch elasticity.  
_Value Type:_ float  
_Valid Range:_ min = 0.2 and max = 0.62  
_Out-of-Range Action:_ error  


####  `beta_annual`  
_Description:_ Annual rate of time preference for households.  
_Notes:_ Default value from Carroll (JME, 2009).  Allows for each type to have a different value.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.9999  
_Out-of-Range Action:_ error  


####  `sigma`  
_Description:_ Coefficient of relative risk aversion in household utility function.  
_Notes:_ Default value from Attanasio, Banks, Meghir and Weber (JEBS, 1999).  
_Value Type:_ float  
_Valid Range:_ min = 1.0 and max = 2.0  
_Out-of-Range Action:_ error  


####  `alpha_c`  
_Description:_ Share parameters for each good in the composite consumption good.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `c_min`  
_Description:_ Minimum consumption levels for each good in the composite consumption good.  
_Notes:_ Enter this value in model units.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 100.0  
_Out-of-Range Action:_ error  


####  `chi_b`  
_Description:_ Household utility weight on bequests.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 10000.0  
_Out-of-Range Action:_ error  


####  `chi_n`  
_Description:_ Household utility weight on on disutility of labor supply.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 10000.0  
_Out-of-Range Action:_ error  


### Endowments

####  `e`  
_Description:_ Effective labor hours matrix.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 9e+99  
_Out-of-Range Action:_ error  


####  `ltilde`  
_Description:_ Total time endowment of household.  
_Notes:_ Can be normalized to 1.0 without loss of generality.  
_Value Type:_ float  
_Valid Range:_ min = 0.01 and max = 5.0  
_Out-of-Range Action:_ error  


####  `alpha_RM_1`  
_Description:_ Exogenous ratio of aggregate remittances to GDP in current period (t=1).  
_Value Type:_ float  
_Valid Range:_ min = -0.05 and max = 0.4  
_Out-of-Range Action:_ error  


####  `alpha_RM_T`  
_Description:_ Exogenous ratio of aggregate remittances to GDP in the long run/steady state (t>T).  
_Value Type:_ float  
_Valid Range:_ min = -0.05 and max = 0.4  
_Out-of-Range Action:_ error  


####  `g_RM`  
_Description:_ Growth rate of aggregate remittances between periods tG1 and tG2  
_Value Type:_ float  
_Valid Range:_ min = -0.02 and max = 0.15  
_Out-of-Range Action:_ error  


####  `initial_hhwealth_dist`  
_Description:_ Shape of the distribution of household wealth across ages and lifetime income groups in the initial period of the transition path.  
_Notes:_ An S x J matrix proportional to the wealth held by households in each age and lifetime income group at the start of the transition path, normalized so that its elements sum to one; it sets only the shape of the initial distribution, whose level is set so that aggregate household wealth matches its initial value. When null (the default), the shape is that of the steady-state distribution of savings. Should be calibrated from household wealth data by age and lifetime income group; shapes far from the steady state can leave the oldest cohorts without enough wealth to solve their remaining lifetimes.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `initial_wealth_ratio`  
_Description:_ Aggregate household wealth to GDP ratio in the initial period of the transition path.  
_Notes:_ When null (the default), aggregate household wealth in the initial period is the level implied by the steady-state distribution of savings. Otherwise the time path solution sets initial aggregate household wealth to this ratio times initial GDP, scaling the initial distribution of wealth up or down. Should be calibrated from total household wealth over GDP in the model start year.  
_Value Type:_ float  
_Valid Range:_ min = 0.8 and max = 7.0  
_Out-of-Range Action:_ error  


####  `eta_RM`  
_Description:_ Matrix that allocates aggregate remittances across households.  
_Notes:_ This SxJ matrix gives the fraction of total aggregate remittances going to each age s and ability type j.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `zeta`  
_Description:_ Matrix that describes the bequest distribution process.  
_Notes:_ This SxJ matrix gives the fraction of total aggregate bequests going to each age s and ability type j.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `use_zeta`  
_Description:_ Indicator variable for whether or not to use the zeta matrix to distribute bequests.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


### Model Dimensions

####  `S`  
_Description:_ Maximum number of periods of economic life of model agent.  
_Value Type:_ int  
_Valid Range:_ min = 3 and max = 80  
_Out-of-Range Action:_ error  


####  `J`  
_Description:_ Number of different labor productivity types of agents.  
_Value Type:_ int  
_Valid Range:_ min = 1 and max = 100  
_Out-of-Range Action:_ error  


####  `T`  
_Description:_ Number of periods until it is assumed that the model reaches its steady state.  
_Value Type:_ int  
_Valid Range:_ min = 3 and max = 1000  
_Out-of-Range Action:_ error  


####  `I`  
_Description:_ Number of different consumption goods.  
_Value Type:_ int  
_Valid Range:_ min = 1 and max = 50  
_Out-of-Range Action:_ error  


####  `lambdas`  
_Description:_ Fraction of population of each labor productivity type.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `starting_age`  
_Description:_ Age at which households become economically active.  
_Value Type:_ int  
_Valid Range:_ min = 0 and max = ending_age  
_Out-of-Range Action:_ error  


####  `ending_age`  
_Description:_ Maximum age a household can live until.  
_Value Type:_ int  
_Valid Range:_ min = starting_age and max = 120  
_Out-of-Range Action:_ error  


## Firm Parameters

### Capital Accumulation

####  `delta_annual`  
_Description:_ Annual rate of economic depreciation of capital.  
_Notes:_ Approximately the value from Kehoe calibration exercise: http://www.econ.umn.edu/~tkehoe/classes/calibration-04.pdf.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


### Model Dimensions

####  `M`  
_Description:_ Number of different production industries.  
_Value Type:_ int  
_Valid Range:_ min = 1 and max = 50  
_Out-of-Range Action:_ error  


### Production Function

####  `gamma`  
_Description:_ Capital's share of output in firm production function.  
_Notes:_ Historical value in U.S. is about 0.33, but Elsby, Hobijn, and Sahin (BPEA, 2013) find capital's share is increasing, so default value is above this.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `gamma_g`  
_Description:_ Public capital's share of output in firm production function.  
_Value Type:_ float  


####  `epsilon`  
_Description:_ Elasticity of substitution among private capital, public capital, and labor in firm production function.  
_Notes:_ If epsilon=1, then production function is Cobb-Douglas.  If epsilon=0, then production function is perfect substitutes.  
_Value Type:_ float  
_Valid Range:_ min = 0.2 and max = 10.0  
_Out-of-Range Action:_ error  


####  `io_matrix`  
_Description:_ Input-output matrix used to map production outputs into consumption goods using a fixed coefficient model.  This matrix has dimensions I x M, where I is the number of distinct consumption goods and M is the number of distinct production goods.  The sum each row of this matrix must be 1.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `Z`  
_Description:_ Total factor productivity in firm production function.  Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 5.0  
_Out-of-Range Action:_ error  


## Government Parameters

####  `delta_g_annual`  
_Description:_ Annual rate of economic depreciation of public capital.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


## Fiscal Policy Parameters

### Fiscal Closure Rules

####  `tG1`  
_Description:_ Number of model periods until budget closure rule kicks in.  
_Notes:_ It may make sense for this tG1 to exceed the length of the budget window one is looking at.  But it must also not be too late into the time path that a steady-state won't be reached by time T.  
_Value Type:_ int  
_Valid Range:_ min = 0 and max = tG2  
_Out-of-Range Action:_ error  


####  `tG2`  
_Description:_ Number of model periods until budget closure ends and budgetary variables jump to steady-state values.  
_Notes:_ The number of periods until the closure rule ends must not exceed T, the time at which the model is assumed to reach the steady-state.  
_Value Type:_ int  
_Valid Range:_ min = tG1 and max = T  
_Out-of-Range Action:_ error  


####  `rho_G`  
_Description:_ Speed of convergence to a stable government budget deficit for periods [tG1, tG2-1].  
_Notes:_ Lower rho_G => slower convergence.  
_Value Type:_ float  
_Valid Range:_ min = 0.01 and max = 0.9  
_Out-of-Range Action:_ error  


####  `debt_ratio_ss`  
_Description:_ Debt to GDP ratio to be achieved in the steady state.  
_Notes:_ Note that depending upon the tax policy parameters, some debt to GDP ratios may not be achievable with positive government spending.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 5.0  
_Out-of-Range Action:_ error  


### Fiscal Policy Parameters

####  `alpha_FA`  
_Description:_ Foreign aid payments to domestic government as a share of GDP. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered. Not used when baseline_spending=True, in which case foreign aid is the baseline level of foreign aid scaled by alpha_bs_FA.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


### Government Pension Parameters

####  `retirement_age`  
_Description:_ Age at which agents can collect public pension benefits. A single value. The retirement age belongs to a birth cohort, so changes along the time path are entered through pension_regimes.  
_Notes:_ Internally expanded to the array retire of retirement periods by model period and age, which the household problem, the aggregates, and the steady state (final period) all read. pension_regimes is a list of dicts, each with a calendar year, an optional max_age_at_start, and the new values of the parameters it sets (retirement_age, the defined benefit and notional defined contribution parameters, fdc_tau, the earnings cutoff factors db_earn_cap_factor, dc_earn_cap_factor, and fdc_earn_floor_factor, and the FDC return wedge r_fdc_wedge), applied in order.  
_Value Type:_ int  
_Valid Range:_ min = 0 and max = 100  
_Out-of-Range Action:_ error  


####  `pension_system`  
_Description:_ Pension system.  
_Value Type:_ str  
_Valid Choices:_['US-Style Social Security', 'Defined Benefits', 'Notional Defined Contribution', 'Points System', 'Hybrid DB-NDC', 'Hybrid DB-FDC']  


####  `pension_earn_cap`  
_Description:_ Whether the labor income that earns a pension benefit is capped under the Defined Benefits and Notional Defined Contribution systems. When true, under the Defined Benefits system only labor income up to db_earn_cap_factor in period t times avg_labor_inc_t1_model_units (average labor income in the first model period) enters the benefit, and under the Notional Defined Contribution system only labor income up to dc_earn_cap_factor in period t times avg_labor_inc_t1_model_units is credited to the notional account. When true, funded defined contribution (FDC) contributions are also paid only on labor income up to dc_earn_cap_factor in period t times avg_labor_inc_t1_model_units. When true, the payroll tax tau_payroll is also paid only on labor income up to db_earn_cap_factor in period t times avg_labor_inc_t1_model_units under the 'Defined Benefits', 'Hybrid DB-NDC', and 'Hybrid DB-FDC' systems, and up to dc_earn_cap_factor in period t times avg_labor_inc_t1_model_units under the 'Notional Defined Contribution' system. When false, all labor income enters the benefit, all labor income is subject to tau_payroll, and all labor income above the FDC floor (fdc_earn_floor_factor) is subject to FDC contributions.  
_Notes:_ Used when pension_system is 'Defined Benefits' or 'Notional Defined Contribution', and for the funded defined contribution pillar under any pension_system other than 'Hybrid DB-FDC'; the 'Hybrid DB-NDC' and 'Hybrid DB-FDC' systems always apply their cutoffs. These are the same cutoffs, set and indexed in the same way, that bound the defined benefit and notional defined contribution bands of the hybrid system. The cutoff that applies to any labor income is the one in effect in the period in which it was earned. The payroll tax cap applies only when this is true, including under the hybrid systems, and never under 'US-Style Social Security' or 'Points System'. The contribution rates tau_payroll, tau_p, and fdc_tau are statutory rates: with a cap c, the contribution on labor income y above the cap is the statutory rate times c, an effective rate of the statutory rate times c / y, and the marginal rate is zero. The corners of the capped bases are smoothed by pension_cap_smooth_width so that the marginal rate in the labor first order condition is continuous.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `pension_cap_smooth_width`  
_Description:_ The payroll tax (tau_payroll, with pension_earn_cap true) and the funded defined contribution pillar (fdc_tau) are paid on labor income in a band with a cap and, for the funded pillar, a floor, so the exact marginal contribution rate jumps between the statutory rate and zero at each cutoff. A positive value replaces each corner of the band with a softplus whose scale is this share of the cutoff, so the contribution and the marginal contribution rate in the labor first order condition are continuous. The smoothed contribution differs from the exact one by at most this share times the cutoff times log 2, at the cutoff. Zero gives the exact kinks.  
_Notes:_ Used only when a contribution base has a cutoff: tau_payroll positive with pension_earn_cap true under 'Defined Benefits', 'Notional Defined Contribution', 'Hybrid DB-NDC', or 'Hybrid DB-FDC'; or fdc_tau positive with a positive fdc_earn_floor_factor, with pension_earn_cap true, or under 'Hybrid DB-FDC'. The caps on the income that earns a defined benefit or a notional defined contribution benefit are not smoothed, as those benefits do not enter the labor first order condition.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.5  
_Out-of-Range Action:_ error  


####  `pension_FOC_linkage`  
_Description:_ Whether the household's first order condition for labor supply includes the value of the additional pension benefit that an extra unit of labor earns. When false, households choose labor as if their pension benefits did not depend on their earnings, although benefits are still computed from actual earnings. Pension contributions that come out of household income (the funded defined contribution pillar, fdc_tau) enter the labor first order condition regardless of this setting.  
_Notes:_ Currently affects only the funded defined contribution (FDC) pillar, whose accrual term (the value of the annuity bought by a marginal contribution) is included in the labor first order condition only when this is true. The pay-as-you-go systems (US Social Security, Defined Benefits, Notional Defined Contribution, Points System, and the hybrid systems) do not yet include an accrual term in the labor first order condition, so this setting does not affect them.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `tau_p`  
_Description:_ Statutory contribution rate under a notional defined contribution system: the share of labor income credited to the notional account, on the labor income up to dc_earn_cap_factor times avg_labor_inc_t1_model_units with pension_earn_cap true, or in the notional band of the 'Hybrid DB-NDC' system. It is not deducted from household income; payroll taxes are set by tau_payroll or the tax functions.  
_Notes:_ A single base value; changes by birth cohort or calendar year are entered through pension_regimes. Contributions are credited at the rate the household's cohort faced at the age they were made.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `fdc_tau`  
_Description:_ Share of labor income in the funded defined contribution (FDC) earnings band that households pay into individual FDC accounts before the retirement age. Accounts earn the FDC return r_fdc = r_p - r_fdc_wedge (the household portfolio return r_p less the wedge r_fdc_wedge) and, at the retirement age, buy an actuarially fair life annuity. The FDC pillar runs alongside whichever pension_system is selected; a rate of zero (the default) turns it off. Under the 'Hybrid DB-FDC' pension_system, the FDC earnings band is the labor income between db_earn_cap_factor and dc_earn_cap_factor times avg_labor_inc_t1_model_units, and fdc_tau should be positive.  
_Notes:_ A single base value; changes by birth cohort or calendar year are entered through pension_regimes. Contributions are not government revenue and benefits are not government outlays: the accounts are held by a fund outside the government budget. This is the statutory rate on the earnings band; the corners of the band are smoothed by pension_cap_smooth_width, so the marginal contribution rate in the labor first order condition is continuous.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `fdc_earn_floor_factor`  
_Description:_ FDC contributions are paid only on labor income above fdc_earn_floor_factor in period t times avg_labor_inc_t1_model_units (average labor income in the first model period). Setting it to the upper cutoff of another pension system's band makes the FDC pillar cover the earnings above that band. The upper cutoff is the shared dc_earn_cap_factor when pension_earn_cap is true (and there is none otherwise). Under the 'Hybrid DB-FDC' pension_system, the band is set by db_earn_cap_factor and dc_earn_cap_factor instead, and this floor is not used.  
_Notes:_ Only used when fdc_tau is positive and pension_system is not 'Hybrid DB-FDC'. May vary over time: set value for base year, click '+' to add value for next year. All future years not specified are set to last value entered. The cutoff that applies to any labor income is the one the earner's cohort faces in the period in which it was earned. Changes by birth cohort are entered through pension_regimes with a single number, indexed like a single value below. Entered and indexed in the same way as db_earn_cap_factor and dc_earn_cap_factor: a single value is the initial factor of a path indexed to remove trend growth, value / e^(g_y t) in model period t, so the cutoff is fixed in real terms; enter two or more values to supply your own path. With pension_earn_cap true, must be no greater than dc_earn_cap_factor wherever fdc_tau is positive.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 100.0  
_Out-of-Range Action:_ error  


####  `r_fdc_wedge`  
_Description:_ Percentage point wedge between the return households earn on savings r_p and the return earned on funded defined contribution (FDC) account balances, r_fdc = r_p - r_fdc_wedge. A positive value means FDC accounts earn less than household savings (for example, because of fund management fees); a negative value means they earn more.  
_Notes:_ Only used when fdc_tau is positive. May vary over time: set value for base year, click '+' to add value for next year. All future years not specified are set to last value entered. A single value is held constant over the time path (it is not indexed to trend growth). The wedge that applies to an FDC account is the one the account holder's cohort faces in each period. Changes by birth cohort are entered through pension_regimes with a single number. The fund invests the balances it owes in the household portfolio, which earns r_p, so it keeps the spread r_fdc_wedge times those balances: as a reserve (see fdc_fund_reserve_max_GDPratio) on the time path until the budget closure rule begins in period tG1, when the reserve is paid to the government (or its deficit covered), and as FDC fund revenue paid to the government each period after that and in the steady state (a transfer from the government if the wedge is negative).  
_Value Type:_ float  
_Valid Range:_ min = -0.1 and max = 0.1  
_Out-of-Range Action:_ error  


####  `fdc_fund_reserve_max_GDPratio`  
_Description:_ Maximum reserve, as a share of GDP, that the funded defined contribution (FDC) fund may hold beyond the balances it owes households. The fund invests the balances it owes in the household portfolio, which earns r_p, but credits the accounts only r_fdc = r_p - r_fdc_wedge, and keeps the spread as a reserve that also earns r_p. Reserves above this ceiling are paid to the government as FDC fund revenue, which enters the government budget constraint but is not tax revenue. The reserve has no floor: with a negative wedge it runs a deficit.  
_Notes:_ Only used when fdc_tau is positive. The reserve is temporary: on the time path it builds up (or runs a deficit) until the budget closure rule begins in period tG1, when its whole balance is paid to the government (or its deficit covered by the government), and from then on the spread goes to the government budget each period. So the reserve is zero from tG1 on and in the steady state, and this ceiling only applies on the time path before tG1. A value of zero means the fund never holds a reserve.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.8  
_Out-of-Range Action:_ error  


####  `db_earn_cap_factor`  
_Description:_ Labor income up to db_earn_cap_factor in period t times avg_labor_inc_t1_model_units (average labor income in the first model period) earns a defined benefit (computed with the Defined Benefits parameters). Under the Defined Benefits system with pension_earn_cap true, labor income above this cap earns no benefit. Under the hybrid defined benefit and notional defined contribution system, this is the upper cutoff of the defined benefit band and the lower cutoff of the notional defined contribution band, and labor income up to it is subject to the payroll tax tau_payroll. Under the hybrid defined benefit and funded defined contribution system, it is the upper cutoff of the defined benefit band and the lower cutoff of the funded defined contribution (FDC) band.  
_Notes:_ Used when pension_system is 'Hybrid DB-NDC' or 'Hybrid DB-FDC', and when pension_earn_cap is true and pension_system is 'Defined Benefits'. Formerly factor1_db_ndc_hybrid, which is still accepted with a deprecation warning. May vary over time: set value for base year, click '+' to add value for next year. All future years not specified are set to last value entered. The cutoffs that apply to any labor income are those the earner's cohort faces in the period in which it was earned. Changes by birth cohort are entered through pension_regimes with a single number, indexed like a single value below. Under the hybrid systems, must be no greater than dc_earn_cap_factor in every period. A single value is the initial factor of a path indexed to remove trend growth, value / e^(g_y t) in model period t, so the cutoff is fixed in real terms; enter two or more values to supply your own path.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 100.0  
_Out-of-Range Action:_ error  


####  `dc_earn_cap_factor`  
_Description:_ Labor income up to dc_earn_cap_factor in period t times avg_labor_inc_t1_model_units (average labor income in the first model period) is credited to a notional defined contribution account (computed with the Notional Defined Contribution parameters). Under the Notional Defined Contribution system with pension_earn_cap true, labor income above this cap is not credited. Under the hybrid defined benefit and notional defined contribution system, labor income between db_earn_cap_factor and dc_earn_cap_factor times avg_labor_inc_t1_model_units is subject to the contribution rate tau_p and earns a notional defined contribution benefit in addition to the defined benefit, and labor income above dc_earn_cap_factor times avg_labor_inc_t1_model_units earns no benefit. Under the hybrid defined benefit and funded defined contribution system, labor income between db_earn_cap_factor and dc_earn_cap_factor times avg_labor_inc_t1_model_units pays the funded defined contribution (FDC) rate fdc_tau into an individual account, and labor income above it earns no benefit. With pension_earn_cap true, it is also the cap on the labor income on which FDC contributions are paid, under any other pension_system.  
_Notes:_ Used when pension_system is 'Hybrid DB-NDC' or 'Hybrid DB-FDC', when pension_earn_cap is true and pension_system is 'Notional Defined Contribution', and when pension_earn_cap is true and fdc_tau is positive. Formerly factor2_db_ndc_hybrid, which is still accepted with a deprecation warning. May vary over time: set value for base year, click '+' to add value for next year. All future years not specified are set to last value entered. The cutoffs that apply to any labor income are those the earner's cohort faces in the period in which it was earned. Changes by birth cohort are entered through pension_regimes with a single number, indexed like a single value below. Under the hybrid systems, must be at least db_earn_cap_factor in every period. With pension_earn_cap true (and a pension_system other than 'Hybrid DB-FDC'), must be at least fdc_earn_floor_factor wherever fdc_tau is positive. A single value is the initial factor of a path indexed to remove trend growth, value / e^(g_y t) in model period t, so the cutoff is fixed in real terms; enter two or more values to supply your own path.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 100.0  
_Out-of-Range Action:_ error  


####  `avg_labor_inc_t1_model_units`  
_Description:_ Average labor income in the first model period, in model units, taken from an outside model. The earnings cutoffs of the hybrid DB-NDC and DB-FDC pension systems, and the caps applied by pension_earn_cap under the Defined Benefits and Notional Defined Contribution systems, are db_earn_cap_factor and dc_earn_cap_factor times this value, so the cutoffs do not depend on endogenous model variables such as the wage.  
_Notes:_ Used when pension_system is 'Hybrid DB-NDC' or 'Hybrid DB-FDC', when pension_earn_cap is true under 'Defined Benefits' or 'Notional Defined Contribution' or with a funded defined contribution pillar (fdc_tau positive), and to set the lower cutoff of the funded defined contribution earnings band (fdc_earn_floor_factor). Must be expressed in the same (stationarized) model units as labor income w * e * n.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1000.0  
_Out-of-Range Action:_ error  


####  `indR`  
_Description:_ Adjustment for survivor benefits under a notional defined contribution system.  
_Notes:_ indR = 0.0 for no survivor benefits, indR = 0.5 for survivor benefits. A single base value; changes by birth cohort or calendar year are entered through pension_regimes.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `k_ret`  
_Description:_ Adjustment for frequency of pension payments under a notional defined contribution system.  
_Notes:_ k = 0.5 - (6/13n), where n is the number of payments per year. A single base value; changes by birth cohort or calendar year are entered through pension_regimes.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `ndc_growth_rate`  
_Description:_ Growth rate applied to contributions under a notional defined contribution system.  
_Notes:_ The rate credited in each period is the growth realized from the previous period: 'r' the interest rate on household savings, 'Curr GDP' the growth of real GDP, 'wage bill' the growth of total real labor earnings, 'avg wage' the growth of real labor earnings per person, 'LR GDP' the constant long-run real GDP growth rate exp(g_y)(1 + g_n_ss) - 1, and 'exogenous' the user-specified path ndc_growth_rate_exog_annual, which is not tied to any variable in the model. Each contribution compounds at the rates credited in the periods between the contribution and retirement. See also ndc_growth_avg_years.  
_Value Type:_ str  
_Valid Choices:_['r', 'Curr GDP', 'LR GDP', 'wage bill', 'avg wage', 'exogenous']  


####  `ndc_growth_rate_exog_annual`  
_Description:_ Real annual rate credited to notional defined contribution balances in each year when ndc_growth_rate is 'exogenous'. Set value for base year, click '+' to add value for next year. All future years not specified are set to last value entered.  
_Notes:_ Used only when ndc_growth_rate is 'exogenous'. The path is specified by the user and is not tied to any variable in the model. Annual rates are converted to model-period rates, and the steady state uses the last value of the path.  
_Value Type:_ float  
_Valid Range:_ min = -0.1 and max = 0.2  
_Out-of-Range Action:_ error  


####  `ndc_growth_avg_years`  
_Description:_ Number of years over which the growth rate set by ndc_growth_rate is averaged to give the rate credited to notional defined contribution balances in each year.  
_Notes:_ The rate credited in a year is the arithmetic mean of the growth rates of that year and the preceding ndc_growth_avg_years - 1 years, converted to model periods. Years before the transition path use the first period's rate. 1 means no averaging; e.g., Italy credits the 5-year average of GDP growth.  
_Value Type:_ int  
_Valid Range:_ min = 1 and max = 20  
_Out-of-Range Action:_ error  


####  `dir_growth_rate`  
_Description:_ Growth rate used in the conversion coefficient of a notional defined contribution system.  
_Notes:_ Payments in the conversion coefficient are discounted at the chosen rate in the period the household retires, held fixed over its retirement: 'r' the interest rate on household savings, 'Curr GDP' the growth of real GDP, 'wage bill' the growth of total real labor earnings, 'avg wage' the growth of real labor earnings per person, 'LR GDP' the constant long-run real GDP growth rate exp(g_y)(1 + g_n_ss) - 1, and 'exogenous' the user-specified path dir_growth_rate_exog_annual, which is not tied to any variable in the model.  
_Value Type:_ str  
_Valid Choices:_['r', 'Curr GDP', 'LR GDP', 'wage bill', 'avg wage', 'exogenous']  


####  `dir_growth_rate_exog_annual`  
_Description:_ Real annual rate used in the conversion coefficient of a notional defined contribution system in each year when dir_growth_rate is 'exogenous'. Set value for base year, click '+' to add value for next year. All future years not specified are set to last value entered.  
_Notes:_ Used only when dir_growth_rate is 'exogenous'. The path is specified by the user and is not tied to any variable in the model. Annual rates are converted to model-period rates, and the steady state uses the last value of the path.  
_Value Type:_ float  
_Valid Range:_ min = -0.1 and max = 0.2  
_Out-of-Range Action:_ error  


####  `ndc_mortality`  
_Description:_ Mortality rates used to compute the annuity factor in the conversion coefficient of a notional defined contribution system.  
_Notes:_ 'cohort' uses the mortality rates the retiring cohort faces at each age after retirement, 'period' the mortality rates by age in the period of retirement, and 'steady state' the steady-state mortality rates for every cohort. All three are averaged over lifetime income groups with the weights lambdas and coincide in the steady state.  
_Value Type:_ str  
_Valid Choices:_['cohort', 'period', 'steady state']  


####  `alpha_db`  
_Description:_ Replacement rate per year of contribution under a defined benefits system. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ Can be specified to vary by type J and over year T. The rate applied is the one in effect in the period the benefit is paid. To change the rate only for cohorts not yet retired, enter the change through pension_regimes with a max_age_at_start.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `vpoint`  
_Description:_ The value of a point under a points system pension.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `points_growth_rate`  
_Description:_ Growth rate applied to contributions under a points system pension.  
_Notes:_ 'r' uses the model interest rate, 'Curr GDP' the current GDP growth rate, and 'LR GDP' the long-run GDP growth rate.  
_Value Type:_ str  
_Valid Choices:_['r', 'Curr GDP', 'LR GDP']  


####  `yr_contrib`  
_Description:_ Number of years of contributions made to defined benefits pension system.  
_Notes:_ Since there is not exit from the labor force in the model, the number of years of contributions is set exogenously. A single base value; changes by birth cohort or calendar year are entered through pension_regimes.  
_Value Type:_ int  
_Valid Range:_ min = 0 and max = retirement_age  
_Out-of-Range Action:_ error  


####  `avg_earn_num_years`  
_Description:_ Number of years used to compute average earnings for pension benefits.  
_Notes:_ US-style Social Security AIME is computed using average earnings from the highest earnings years for the number of years specified here; the defined benefit system averages the last years before retirement. A single base value; changes by birth cohort or calendar year are entered through pension_regimes.  
_Value Type:_ int  
_Valid Range:_ min = 1 and max = retirement_age  
_Out-of-Range Action:_ error  


####  `AIME_bkt_1`  
_Description:_ Upper bound to the first average index monthly earnings (AIME) bracket.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 9999999999.0  
_Out-of-Range Action:_ error  


####  `AIME_bkt_2`  
_Description:_ Upper bound to the second average index monthly earnings (AIME) bracket.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 9999999999999.9  
_Out-of-Range Action:_ error  


####  `PIA_rate_bkt_1`  
_Description:_ The rate used to determine the primary insurance amount (PIA) in the first bracket for average index monthly earnings (AIME).  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `PIA_rate_bkt_2`  
_Description:_ The rate used to determine the primary insurance amount (PIA) in the second bracket for average index monthly earnings (AIME).  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `PIA_rate_bkt_3`  
_Description:_ The rate used to determine the primary insurance amount (PIA) in the third bracket for average index monthly earnings (AIME).  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `PIA_maxpayment`  
_Description:_ The maximum primary insurance amount (PIA) payment.  
_Value Type:_ float  
_Valid Range:_ min = PIA_minpayment and max = 9999999999999.9  
_Out-of-Range Action:_ error  


####  `PIA_minpayment`  
_Description:_ The minimum primary insurance amount (PIA) payment.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = PIA_maxpayment  
_Out-of-Range Action:_ error  


####  `replacement_rate_adjust`  
_Description:_ Adjustment to the Social Security retirement benefits replacement rate for year t and household type j. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ This parameter varies along the time path and is indexed by the year the benefit is paid. The steady state uses the final value entered, so a permanent adjustment carries into the steady state that the time path converges to. The steady state replacement rate itself can also be adjusted by changing the parameters of the retirement benefits function.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 10.0  
_Out-of-Range Action:_ error  


####  `baseline_theta`  
_Description:_ Flag for use in reform simulations to keep Social Security system replacement rate constant between baseline and reform runs.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


### Spending

####  `alpha_T`  
_Description:_ Exogenous ratio of government transfers to GDP when budget balance is false. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.3  
_Out-of-Range Action:_ error  


####  `alpha_G`  
_Description:_ Exogenous ratio of government spending to GDP when budget balance is false. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.3  
_Out-of-Range Action:_ error  


####  `alpha_I`  
_Description:_ Exogenous fraction of GDP that goes towards government investment in infrastructure (public capital) when balanced budget is false.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.3  
_Out-of-Range Action:_ error  


####  `infra_investment_leakage_rate`  
_Description:_ Fraction of government infrastructure investment lost to leakage (e.g., corruption or other frictions) and treated as deadweight loss. Only (1 - infra_investment_leakage_rate) * I_g enters the public capital stock.  
_Notes:_ A value of 0.0 (default) implies no leakage. A value of 0.2 implies 20% of infrastructure spending is lost before entering the public capital stock.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `alpha_bs_T`  
_Description:_ Proportional adjustment to government transfers relative to baseline amount when baseline_spending is True. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 9.9999e+103  
_Out-of-Range Action:_ error  


####  `alpha_bs_G`  
_Description:_ Proportional adjustment to government consumption expenditures relative to baseline amount when baseline_spending is True. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 9.9999e+103  
_Out-of-Range Action:_ error  


####  `alpha_bs_I`  
_Description:_ Proportional adjustment to infrastructure (public capital) spending relative to baseline amount when baseline_spending is True.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 9.9999e+103  
_Out-of-Range Action:_ error  


####  `alpha_bs_FA`  
_Description:_ Proportional adjustment to foreign aid payments to the domestic government relative to baseline amount when baseline_spending is True. In that case, foreign aid in the reform is this factor times the level of foreign aid in the baseline equilibrium, and alpha_FA is not used.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 9.9999e+103  
_Out-of-Range Action:_ error  


####  `ubi_growthadj`  
_Description:_ Boolean indicator variable for whether or not to growth adjust universal basic income transfer.  
_Notes:_ When this Boolean = True, the ubi_{j,s,t} matrix is stationary because it is multiplied by e^{g_y t} in the nonstationary household budget constraint. When this Boolean = False, the ubi_{j,s,t} is not multiplied by e^{g_y t} and the steady-state value is a matrix of zeros.  
_Value Type:_ bool  


####  `ubi_nom_017`  
_Description:_ Dollar (nominal) amount of universal basic income (UBI) per child age 0 through 17.  
_Notes:_ The universal basic income (UBI) per child ages 0 through 17 can take positive or negative values (e.g., a negative value may be used to implement a head tax).  
_Value Type:_ float  
_Valid Range:_ min = -99000000000.0 and max = 99000000000.0  
_Out-of-Range Action:_ error  


####  `ubi_nom_1864`  
_Description:_ Dollar (nominal) amount of universal basic income (UBI) per adult age 18 to 64.  
_Notes:_ The universal basic income (UBI) per adult age 18 through 64 can take positive or negative values (e.g., a negative value may be used to implement a head tax).  
_Value Type:_ float  
_Valid Range:_ min = -99000000000.0 and max = 99000000000.0  
_Out-of-Range Action:_ error  


####  `ubi_nom_65p`  
_Description:_ Dollar (nominal) amount of universal basic income (UBI) per adult age 65 and over.  
_Notes:_ The universal basic income (UBI) per adult age 65 can take positive or negative values (e.g., a negative value may be used to implement a head tax).  
_Value Type:_ float  
_Valid Range:_ min = -99000000000.0 and max = 99000000000.0  
_Out-of-Range Action:_ error  


####  `ubi_nom_max`  
_Description:_ Maximum dollar (nominal) amount of universal basic income (UBI) per household when all UBI allowances are added up.  
_Notes:_ The maximum dollar (nominal) amount of universal basic income (UBI) per household can range from $0 per year to $40,000 per year ($3,333 per month).  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 40000.0  
_Out-of-Range Action:_ error  


####  `eta`  
_Description:_ Matrix that allocated government transfers across households.  
_Notes:_ This SxJ matrix gives the fraction of total aggregate transfers going to each age s and ability type j.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `budget_balance`  
_Description:_ Flag to balance government budget in each period.  
_Value Type:_ bool  


####  `baseline_spending`  
_Description:_ Flag for use in reform simulations to keep level of government spending and transfers constant between baseline and reform runs.  
_Value Type:_ bool  


### Taxes

####  `cit_rate`  
_Description:_ Corporate income tax rate.  Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ This is the top marginal corporate income tax rate.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.99  
_Out-of-Range Action:_ error  


####  `c_corp_share_of_assets`  
_Description:_ Share of total business assets held in C corporations  
_Notes:_ This affects the effective corporate income tax rate on the representative firm in the model  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `adjustment_factor_for_cit_receipts`  
_Description:_ Adjustment to the statutory CIT rate to match effective rate on corporations  
_Notes:_ This adjustment is necessary to match corporate income tax receipts found in the data.  It is computed as the ratio of the CIT/GDP from US data to CIT/GDP in the model (with this parameter =1)  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 2.0  
_Out-of-Range Action:_ error  


####  `inv_tax_credit`  
_Description:_ Investment tax credit rate.  This credit reduced the cost of new investment by the specified rate.  
_Notes:_ This credit reduced the cost of new investment by the specified rate  
_Value Type:_ float  
_Valid Range:_ min = -1.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `tau_c`  
_Description:_ Consumption tax rate.  Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ This policy parameter represents the effective consumption tax rate from sales taxes, VATs, and excise taxes by consumption good. Tax rates cab vary over time. It is thus a TxI array.  
_Value Type:_ float  
_Valid Range:_ min = -5.0 and max = 5.0  
_Out-of-Range Action:_ error  


####  `delta_tau_annual`  
_Description:_ Annual rate of depreciation of capital for tax purposes.  Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ Cost-of-Capital-Calculator can help to calibrate this parameter.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `h_wealth`  
_Description:_ Numerator in wealth tax function. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Value Type:_ float  
_Valid Range:_ min = 1e-08 and max = 10.0  
_Out-of-Range Action:_ error  


####  `m_wealth`  
_Description:_ Term in denominator in wealth tax function. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ Must be positive to avoid division by zero when computing ETR and MTR for wealth tax  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 10.0  
_Out-of-Range Action:_ error  


####  `p_wealth`  
_Description:_ Scale parameter in wealth tax function. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ Set to 0 to have no wealth tax.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 10.0  
_Out-of-Range Action:_ error  


####  `tau_bq`  
_Description:_ Linear tax rate on bequests. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.99  
_Out-of-Range Action:_ error  


####  `tau_payroll`  
_Description:_ Statutory linear payroll tax rate. With pension_earn_cap true under the 'Defined Benefits', 'Notional Defined Contribution', 'Hybrid DB-NDC', or 'Hybrid DB-FDC' pension_system, it is paid only on labor income up to the pension earnings cap (see pension_earn_cap), so the effective rate above the cap is this rate times the cap divided by labor income and the marginal rate is zero. Otherwise it is paid on all labor income. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ Set to zero as default since tax functions include income and payroll taxes. Can be specified to vary by type J and over year T.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 0.99  
_Out-of-Range Action:_ error  


####  `constant_rates`  
_Description:_ Flag to use linear tax functions.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `zero_taxes`  
_Description:_ Flag to run model without any individual income taxes.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `analytical_mtrs`  
_Description:_ Flag to use analytically derived marginal tax rates in tax functions.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `age_specific`  
_Description:_ Flag to use analytically derived marginal tax rates in tax functions.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `tax_func_type`  
_Description:_ Functional form for individual income tax functions.  
_Value Type:_ str  
_Valid Choices:_['DEP', 'DEP_totalinc', 'GS', 'HSV', 'linear', 'mono', 'mono2D']  


####  `labor_income_tax_noncompliance_rate`  
_Description:_ Labor income tax noncompliance rate, the ratio of taxes paid to taxes owed.  
_Notes:_ Can be specified to vary by type J and over year T  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `capital_income_tax_noncompliance_rate`  
_Description:_ Capital income tax noncompliance rate, the ratio of taxes paid to taxes owed.  
_Notes:_ Can be specified to vary by type J and over year T  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `income_tax_filer`  
_Description:_ Binary indicator for whether lifetime income type j is subject to income taxes. Non-filers (tax_filer[j]=0) are not subject to income taxes but still pay payroll taxes.  
_Notes:_ Specified by time T and lifetime income group J. Defaults to 1.0 (all groups file). Can be set to values between 0 and 1 to represent the share of group j that files.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `wealth_tax_filer`  
_Description:_ Binary indicator for whether lifetime income type j is subject to wealth taxes. Non-filers (wealth_tax_filer[j]=0) are not subject to wealth taxes but still pay payroll taxes.  
_Notes:_ Specified by time T and lifetime income group J. Defaults to 1.0 (all groups file). Can be set to values between 0 and 1 to represent the share of group j that files.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `etr_params`  
_Description:_ Effective tax rate function parameters.  
_Value Type:_ float  
_Valid Range:_ min = -100.0 and max = 10000.0  
_Out-of-Range Action:_ error  


####  `mtrx_params`  
_Description:_ Marginal tax rate on labor income function parameters.  
_Value Type:_ float  
_Valid Range:_ min = -100.0 and max = 10000.0  
_Out-of-Range Action:_ error  


####  `mtry_params`  
_Description:_ Marginal tax rate on capital income function parameters.  
_Value Type:_ float  
_Valid Range:_ min = -100.0 and max = 20000.0  
_Out-of-Range Action:_ error  


####  `frac_tax_payroll`  
_Description:_ Fraction of IIT+Payroll tax revenue that is attributable to payroll taxes.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `initial_debt_ratio`  
_Description:_ Debt to GDP ratio in the initial period.  
_Notes:_ Should be calibrated based on government debt held by the public to GDP in the model start year.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 2.0  
_Out-of-Range Action:_ error  


####  `initial_Kg_ratio`  
_Description:_ Government capital (aka infrastructure) to GDP ratio in the initial period.  
_Notes:_ Should be calibrated based on the value of public infrastructure to GDP in the model start year.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 50.0  
_Out-of-Range Action:_ error  


####  `r_gov_scale`  
_Description:_ Parameter to scale the market interest rate to find interest rate on government debt.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 4.0  
_Out-of-Range Action:_ error  


####  `r_gov_shift`  
_Description:_ Parameter to shift the market interest rate to find interest rate on government debt.  
_Value Type:_ float  
_Valid Range:_ min = -0.3 and max = 0.3  
_Out-of-Range Action:_ error  


####  `r_gov_floor`  
_Description:_ Lower bound applied to the interest rate on government debt after the wedge is computed. The default of 0.0 reproduces the long-standing behavior. Lower it for a sovereign that pays a negative real rate on its debt.  
_Value Type:_ float  
_Valid Range:_ min = -0.3 and max = 0.3  
_Out-of-Range Action:_ error  


####  `r_gov_DY`  
_Description:_ Parameter summarizing the linear effect of the debt to GDP ratio on the government interest rate.  
_Value Type:_ float  
_Valid Range:_ min = -0.3 and max = 0.3  
_Out-of-Range Action:_ error  


####  `r_gov_DY2`  
_Description:_ Parameter summarizing the quadratic effect of the debt to GDP ratio on the government interest rate.  
_Value Type:_ float  
_Valid Range:_ min = -0.3 and max = 0.3  
_Out-of-Range Action:_ error  


## Open Economy Parameters

####  `world_int_rate_annual`  
_Description:_ Exogenous annual world interest rate to be used when modeling a small open economy. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Value Type:_ float  
_Valid Range:_ min = 0.01 and max = 0.08  
_Out-of-Range Action:_ error  


####  `initial_foreign_debt_ratio`  
_Description:_ Share of government debt held by foreigners in model start year.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `zeta_D`  
_Description:_ Share of new debt issues from government that are purchased by foreigners. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ This value is about 0.4 historically for the U.S., set to zero to have closed econ as default.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `zeta_K`  
_Description:_ Share of excess demand for capital that is supplied by foreigners. Set value for base year, click '+' to add value for next year.  All future years not specified are set to last value entered.  
_Notes:_ Set to 0.1 when running large-open verion of US economy, but hard to find data to pin this down.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


## Economic Assumptions

####  `g_y_annual`  
_Description:_ Annual growth rate of labor augmenting technological change.  
_Value Type:_ float  
_Valid Range:_ min = -0.01 and max = 0.08  
_Out-of-Range Action:_ error  


## Demographic Parameters

####  `constant_demographics`  
_Description:_ Use constant demographics.  
_Notes:_ This boolean allows one to use empirical mortality rates, but keep the population distribution constant across periods.  Note that immigration is shut off when this is true.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `omega`  
_Description:_ Population distribution (fraction at each age) over the time path.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `omega_SS`  
_Description:_ Population distribution (fraction at each age) in the steady-state.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `omega_S_preTP`  
_Description:_ Population distribution (fraction at each age) in the period before the transition path begins.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `g_n`  
_Description:_ Population growth rate over the time path.  
_Value Type:_ float  
_Valid Range:_ min = -1.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `g_n_ss`  
_Description:_ Population growth rate in the steady-state.  
_Value Type:_ float  
_Valid Range:_ min = -1.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `g_n_preTP`  
_Description:_ Population growth rate from year before model start to start year.  
_Value Type:_ float  
_Valid Range:_ min = -1.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `imm_rates`  
_Description:_ Immigration rates over the time path.  
_Value Type:_ float  
_Valid Range:_ min = -1.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `imm_rates_preTP`  
_Description:_ Immigration rates in period before model start year.  
_Value Type:_ float  
_Valid Range:_ min = -1.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `rho`  
_Description:_ Age-specific mortality rates.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


####  `rho_preTP`  
_Description:_ Age-specific mortality rates.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 1.0  
_Out-of-Range Action:_ error  


## Model Solution Parameters

####  `use_sparse_FOC_jac`  
_Description:_ Flag to use a sparse (banded) finite-difference Jacobian in the household first order condition root finder. When True (the default), the sparsity pattern of the stacked Euler/labor first order conditions is auto-detected once per problem size and supplied to scipy.optimize.root, which then needs far fewer function evaluations per Jacobian build than the default dense finite differences. The solver falls back to the dense finite-difference Jacobian automatically if the Jacobian is not sparse enough to benefit or if a solve fails. Set to False to use the legacy dense Jacobian on every call.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `nu`  
_Description:_ Parameter for convergence rate of functional iteration.  
_Value Type:_ float  
_Valid Range:_ min = 0.01 and max = 0.5  
_Out-of-Range Action:_ error  


####  `TPI_outer_method`  
_Description:_ Update rule for the transition-path outer loop. 'picard' (default) is the model's historical damped functional iteration x <- (1-nu) x + nu G(x) (see nu), which leaves model solutions unchanged. 'anderson' uses limited-memory Anderson acceleration on the residual history to take larger, better-directed steps, guarded by a trust region anchored to the damped point (TPI_trust_radius).  
_Notes:_ Opt-in solver acceleration. The default ('picard') reproduces the constant-nu behavior exactly.  
_Value Type:_ str  
_Valid Choices:_['picard', 'anderson']  


####  `TPI_anderson_m`  
_Description:_ Number of past iterate/residual differences retained by the Anderson accelerator when TPI_outer_method='anderson'. Ignored otherwise.  
_Value Type:_ int  
_Valid Range:_ min = 1 and max = 50  
_Out-of-Range Action:_ error  


####  `TPI_anderson_beta`  
_Description:_ Mixing weight for the Anderson step when TPI_outer_method='anderson'. beta=1 is undamped; beta<1 adds damping for robustness far from the solution. Ignored otherwise.  
_Value Type:_ float  
_Valid Range:_ min = 0.1 and max = 1.0  
_Out-of-Range Action:_ error  


####  `TPI_trust_radius`  
_Description:_ Initial trust radius for the accelerated TPI step, as a multiple of the damped functional-iteration step length around the always-feasible damped point. Grown after an improving iteration and shrunk (with a reset) after a worsening one. A non-positive value disables the trust region (unguarded accelerator; not recommended). Ignored when TPI_outer_method='picard'.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 100.0  
_Out-of-Range Action:_ error  


####  `TPI_stall_window`  
_Description:_ Number of trailing TPI outer-loop iterations over which the best distance must improve on the best from before the window. When it does not, the loop has stalled (cycling or diverging) and a diagnosis is logged; see TPI_stall_action for whether the loop also stops. A value of 0 disables stall detection.  
_Value Type:_ int  
_Valid Range:_ min = 0 and max = 500  
_Out-of-Range Action:_ error  


####  `TPI_stall_action`  
_Description:_ What to do when stall detection (TPI_stall_window) diagnoses a stalled TPI outer loop. 'warn' (default) logs the diagnosis once and lets the loop continue, leaving model solutions unchanged; 'stop' also ends the loop early, so the run fails through the usual non-convergence checks instead of spending the rest of maxiter.  
_Value Type:_ str  
_Valid Choices:_['warn', 'stop']  


####  `SS_root_method`  
_Description:_ Root finding algorithm for outer loop of the SS solution.  
_Notes:_ Uses scipy.optimize.root, please see scipy documentation for description of methods. Note that some methods may require more arguments than are in the function calls in SS.py and TPI.py and will therefore break without modifications of the source code.  
_Value Type:_ str  
_Valid Choices:_['hybr', 'lm', 'broyden1', 'broyden2', 'anderson', 'linearmixing', 'diagbroyden', 'excitingmixing', 'krylov', 'df-sane']  


####  `FOC_root_method`  
_Description:_ Root finding algorithm for solving household first order conditions.   
_Notes:_ Uses scipy.optimize.root, please see scipy documentation for description of methods. Note that some methods may require more arguments than are in the function calls in SS.py and TPI.py and will therefore break without modifications of the source code.  
_Value Type:_ str  
_Valid Choices:_['hybr', 'lm', 'broyden1', 'broyden2', 'anderson', 'linearmixing', 'diagbroyden', 'excitingmixing', 'krylov', 'df-sane']  


####  `maxiter`  
_Description:_ Max iterations for time path iteration.  
_Value Type:_ int  
_Valid Range:_ min = 2 and max = 500  
_Out-of-Range Action:_ error  


####  `mindist_SS`  
_Description:_ Tolerance for convergence of steady state solution.  
_Value Type:_ float  
_Valid Range:_ min = 1e-13 and max = 0.001  
_Out-of-Range Action:_ error  


####  `mindist_TPI`  
_Description:_ Tolerance for convergence of time path solution.  
_Value Type:_ float  
_Valid Range:_ min = 1e-13 and max = 0.01  
_Out-of-Range Action:_ error  


####  `RC_SS`  
_Description:_ Tolerance for the resource constraint in the steady state solution.  
_Value Type:_ float  
_Valid Range:_ min = 1e-13 and max = 0.001  
_Out-of-Range Action:_ error  


####  `RC_TPI`  
_Description:_ Tolerance for the resource constraint in the time path solution.  
_Value Type:_ float  
_Valid Range:_ min = 1e-13 and max = 0.01  
_Out-of-Range Action:_ error  


####  `reform_use_baseline_solution`  
_Description:_ Whether or not the baseline SS solution is used for starting values when solving the reform.  
_Value Type:_ bool  
_Valid Choices:_[True, False]  


####  `initial_guess_r_SS`  
_Description:_ Initial guess of r for the SS solution.  
_Value Type:_ float  
_Valid Range:_ min = 0.01 and max = 0.25  
_Out-of-Range Action:_ error  


####  `initial_guess_TR_SS`  
_Description:_ Initial guess of TR for the SS solution. This value is in model units and can therefore be any large positive number. We may have to adjust the maximum for this parameter from time to time.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 2.5  
_Out-of-Range Action:_ error  


####  `initial_guess_factor_SS`  
_Description:_ Initial guess of factor for the SS solution.  
_Value Type:_ float  
_Valid Range:_ min = 1.0 and max = 500000  
_Out-of-Range Action:_ error  


####  `initial_guess_b_SS`  
_Description:_ Constant used as the initial guess for the household savings distribution in the steady-state solution when use_zeta is True.  
_Value Type:_ float  
_Valid Range:_ min = 1e-13 and max = 100.0  
_Out-of-Range Action:_ error  


####  `initial_guess_n_SS`  
_Description:_ Constant (as a fraction of the labor endowment ltilde) used as the initial guess for the household labor-supply distribution in the steady-state solution when use_zeta is True.  
_Value Type:_ float  
_Valid Range:_ min = 1e-13 and max = 1.0  
_Out-of-Range Action:_ error  


####  `initial_guess_b_SS_no_zeta`  
_Description:_ Constant used as the initial guess for the household savings distribution in the steady-state solution when use_zeta is False.  
_Value Type:_ float  
_Valid Range:_ min = 1e-13 and max = 100.0  
_Out-of-Range Action:_ error  


####  `initial_guess_n_SS_no_zeta`  
_Description:_ Constant (as a fraction of the labor endowment ltilde) used as the initial guess for the household labor-supply distribution in the steady-state solution when use_zeta is False.  
_Value Type:_ float  
_Valid Range:_ min = 1e-13 and max = 1.0  
_Out-of-Range Action:_ error  


## Other Parameters

####  `start_year`  
_Description:_ Calendar year in which to start model analysis.  
_Notes:_ Calendar year for initial model period  
_Value Type:_ int  
_Valid Range:_ min = 2013 and max = 2101  
_Out-of-Range Action:_ error  


####  `mean_income_data`  
_Description:_ Mean income (in current dollars) from the microdata used for tax function estimation.  
_Value Type:_ float  
_Valid Range:_ min = 0.0 and max = 9.9e+100  
_Out-of-Range Action:_ error  
