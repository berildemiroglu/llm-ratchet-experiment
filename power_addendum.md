# Addendum to the pre-registration: Monte Carlo check of the sample size

Date: 26 December 2026. Written before the first main-run call. Code: `power_mc.py`.

Section 7 of the pre-registration states that the sample-size sensitivity is checked by a session-level Monte Carlo that reproduces the 16-test family and the Foresight Index (FI) aggregation. This is that check.

Setup. Session-level mean effort is simulated around cell means implied by a chosen FI, using the benchmark means of Appendix B. The within-cell session-level standard deviation of mean effort is set to 1.0 (the conservative planning value from the pilot) and, as a stress test, 2.0. R sessions per cell, two framings pooled, five productivity levels, two information conditions. Tests are one-sided z-tests (H1, H2, H3a) or two-sided (H3b) with standard errors implied by the design, treating sessions as independent; all 16 tests (two models) are controlled by the Benjamini-Hochberg procedure at q = 0.05. The H4 tests are set never to reject, which is conservative for the others. 3,000 to 4,000 replications per scenario.

Results (R = 8, rejection probability in the family).
- H1 (effort lower at each rho > 0 than at rho = 0): rejection probability 1.00 at every rho in all scenarios with sigma 1.0 (FI of 0, 0.5 or lower in the undisclosed condition).
- H2 (FI > 0): 1.00 at FI = 0.25 for sigma 1.0 and 2.0; 0.99 at FI = 0.10 for sigma 1.0 and 0.55 for sigma 2.0.
- H3a and H3b: with a true FI difference between disclosed and undisclosed of 0.10, power is about 0.86 (H3a) and 0.82 (H3b) at sigma 1.0, and about 0.35 and 0.28 at sigma 2.0; with a difference of 0.05, power is about 0.35 and 0.28 at sigma 1.0. When the difference is zero, the rejection rate is 0.03 to 0.04 for H3a and H3b, and 0.03 for H2 when FI = 0.
- R = 4 gives the same pattern for large effects; for a difference of 0.2 it is still about 1.00.

Reading. For the aggregated tests of the family, R = 8 is sufficient to detect FI differences of about 0.10 (sigma 1.0) to about 0.20 (sigma 2.0). The earlier figures of 0.20 to 0.29 in Section 7 refer to a single rho cell and are not the aggregated tests. Limits: the check treats cell means as fixed functions of the FI and ignores heterogeneity across framings and productivity levels beyond session noise, so it is optimistic about aggregated tests; per-rho results are less precise than the aggregates. R = 8 is kept.
