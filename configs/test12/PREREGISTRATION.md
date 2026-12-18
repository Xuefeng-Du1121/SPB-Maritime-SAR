# Pre-registration: extended test set (test12)

Written and committed before any evaluation on the new dates was run.

## Scenarios

* 12 test scenarios: the two original test dates (22, 23 January 2018) and ten new dates
  (9, 10, 16, 17, 20, 21, 24, 25, 29, 30 January 2018). The new dates do not overlap training
  (1–6), validation (12–13), original test (22–23) or OOD (8, 15, 19, 27) dates.
* Same rule as the original test scenarios: origin 132.0°E, 28.0°N, start 00:00 UTC, 40 × 40 km box,
  3-h mission; simulator configuration, survivor initialization and belief unchanged.
* Inventory `configs/test12/test12-inventory.json`
  (SHA-256 `80901a22f5e3f6f15ac3b7236a1a06bfc9683683d13625666da7b8028d01d047`), built from
  `configs/test12/test12-spec.json` (SHA-256 `168cef4379a71b3bcb7f24dabd196ea1d14c309c36f46cafa9fa48fe21ab00c4`)
  with the same field (SHA-256 prefix `2f9b6572`) and configuration as the frozen inventory.
  The frozen training inventory is not modified. The split audit reports disjoint time and geographic support.
* Order: 22 and 23 January are cases 0 and 1, the new dates follow in date order (cases 2–11).

## Evaluation

* 10 episodes per scenario (120 per seed), seeds `820000 + 1000 * case + repeat`. Cases 0 and 1 therefore
  reproduce the first ten repeats of the existing test records.
* Methods: every method of Table 3, with its existing checkpoints and seeds and its existing evaluator;
  only `--scenario-inventory` and `--episodes-per-scenario` change. No method is retrained.
* Every summary and episode record stores `scenario_inventory_sha256`.
* Integrity check: for every method, cases 0 and 1 must reproduce the existing records of the same
  seeds; otherwise the run is stopped and investigated before any result is used.

## Analysis

* Primary: Succ, All and TTD pooled over the 12 scenarios (per seed: mean over 120 episodes;
  reported: mean ± standard deviation over seeds).
* Paired differences of the trained anchor (θ = 30°) against each deterministic method on the same
  scenario and seed; 95% interval from a cluster bootstrap over the 12 scenarios (2000 resamples),
  as for the OOD table.
* Flow-speed breakdown, descriptive only: scenarios split into quartiles of median box current
  (three per quartile), as for the OOD scenarios.
* Result keys `test12@{method}`.

## Reporting

* All twelve dates are reported; no date is excluded and no other regrouping is made.
* The original 22–23 January results (50 episodes per scenario) remain reported as a separate row.
* The paper states that the test set was extended before the final version, that the dates were fixed
  before evaluation, and gives the inventory SHA-256.
