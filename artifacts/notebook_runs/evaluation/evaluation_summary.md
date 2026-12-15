### Answers to the project questions

**1. How well can we estimate normal electricity behaviour?** The selected reference improves on the same-time-last-week rule for Office, Lobby, PV. No improvement: Ventilation. Office and Lobby use day-ahead estimates; Ventilation uses past readings and PV uses measured weather. PV daylight error is 8.76 kW.

**2. How well do we detect unusual behaviour?** On the synthetic 2023 cases, accuracy is 91.16%, precision is 89.49%, recall is 78.90% and F1 is 83.86%. PV is harder to detect reliably. Historical alerts still need human review.

**3. What is the combined impact?** Across Office, Ventilation, Lobby and PV, the estimate is **4,985.64 kWh, €598.25 and 1,985.62 kg CO₂**. This is 0.55% of the wider site's grid imports on the same valid intervals. These figures are potential impacts, not measured savings or confirmed avoided emissions.

**4. Where should a manager look first?** Ventilation has the largest share (49.2%); 2023-02 has the largest monthly estimate. The first event to review is Ventilation on 04 Feb 2023 07:00 local time (460.94 kWh, €67.17). The five largest events represent 26.4% of the total. The analysis covers 83.51% of the year on shared valid intervals. Check actual meter layout, operating schedules and confirmed faults. Verify the original price and carbon providers, region and method; wholesale prices are not retail bills and average grid carbon intensity is not marginal avoided emissions. Test on a new unseen period before operational use.

### Next steps
Validate the alerts with a building manager, then extend the work to office cooling and central heating. Thermal energy needs its own units, equipment efficiency and energy source before conversion to electricity, cost or carbon. Use the same rules in the future Python package and dashboard.
