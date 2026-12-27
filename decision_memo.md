# Decision Memo: Adaptive Incident Response

## Business Question

When operational failures occur under incomplete information,
should an organization intervene immediately or spend
resources investigating the incident first?

## Recommendation

Use expected-loss optimization rather than relying exclusively
on root-cause probability.

Conduct additional investigations only when their expected
decision benefit exceeds their financial cost and the
operational cost of delaying intervention.

## Supporting Evidence

Across 5,000 simulated incidents, adaptive optimization
produced lower mean losses in four of five scenarios,
with positive improvements supported by individual approximate
95% confidence intervals in three scenarios.

Under matched assumptions:

- Adaptive optimization reduced mean loss by 11.11%
  relative to immediate optimization.
- It reduced mean loss by 13.75% relative to repairing
  the most probable root cause.
- P95 loss decreased by 13.51% relative to immediate
  optimization.

## Illustrative Incident

Reference data was the most probable root cause.
However, risk checks was the optimal immediate intervention.

Investigating reference data before selecting a repair
reduced the modeled expected loss from 3053.02 to 2499.79,
a net improvement of 553.23 units.

This demonstrates that diagnosis, intervention and
information acquisition are distinct decisions.

## Risks and Limitations

When actual diagnostic accuracy fell from 95% to 75%,
the adaptive policy incurred 2.22% higher mean losses.
The confidence interval included zero, making this result
inconclusive.

Overconfidence in diagnostic reliability may therefore
lead to unnecessary investigations or incorrect repairs.

Before real-world deployment, the model would require
empirical calibration, realistic recovery dynamics and
validation against historical incidents.

## Conclusion

The objective of an incident-response system should not
simply be to identify failures accurately, but to improve
the decisions made under uncertainty.