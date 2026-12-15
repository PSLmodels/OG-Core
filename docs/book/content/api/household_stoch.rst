.. _household_stoch:

Household Functions with Idiosyncratic Productivity Shocks
==========================================================

**household_stoch.py classes and functions**

ogcore.household_stoch
------------------------------------------

.. automodule:: ogcore.household_stoch

.. currentmodule:: ogcore.household_stoch

Shock process and household conditions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: shock_process
.. autofunction:: rouwenhorst
.. autofunction:: stationary_distribution
.. autofunction:: marg_ut_beq
.. autofunction:: inv_mu_c
.. autofunction:: c_from_n
.. autofunction:: b_from_c_EOL
.. autofunction:: get_cons
.. autofunction:: get_net_taxes
.. autofunction:: c_from_b_splus1
.. autofunction:: FOC_labor
.. autofunction:: get_y
.. autofunction:: BC_residual
.. autofunction:: EOL_system
.. autofunction:: HH_system

Life-cycle policies
~~~~~~~~~~~~~~~~~~~

.. autoclass:: LifecycleInputs
   :members: other_income, select

.. autoclass:: SolverOptions
.. autofunction:: make_asset_grid
.. autofunction:: initial_b_max
.. autofunction:: solve_lifecycle
.. autofunction:: solve_HH
.. autoclass:: SolverDiagnostics
   :members: check, summary

.. autoexception:: HouseholdSolverError

Steady state
~~~~~~~~~~~~

.. autofunction:: solve_all_households_ss
.. autoclass:: HouseholdSolution
   :members: cell_means, b_s

.. autofunction:: household_inputs_ss
.. autofunction:: lifecycle_inputs_ss
.. autofunction:: pension_ss
.. autofunction:: get_ss_distribution
.. autofunction:: refit_asset_grids
.. autofunction:: cell_means
.. autofunction:: mean_effective_labor
.. autofunction:: tax_cell_means
.. autofunction:: tax_rate_cell_means
.. autofunction:: node_inequality
.. autofunction:: inequality_ss
.. autofunction:: euler_errors

Transition path
~~~~~~~~~~~~~~~

.. autofunction:: solve_households_tpi
.. autoclass:: TransitionSolution
   :members: tax_liabilities

.. autofunction:: household_inputs_tpi
.. autofunction:: ss_mean_effective_labor
.. autofunction:: pension_tpi
.. autofunction:: initial_asset_grids
.. autofunction:: initial_distribution_tpi
.. autofunction:: tpi_cohorts
.. autofunction:: lifecycle_inputs_tpi
.. autofunction:: solve_cohorts_tpi
.. autoclass:: TransitionPart
.. autofunction:: combine_transition_solutions
.. autofunction:: inequality_tpi
