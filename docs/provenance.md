# Scientific and computational provenance

The reported research campaign uses co-located 2025 Renewables.ninja MERRA-2 inputs (40.0549886 N, 26.9278292 E), fixed 1 kWp PV, tilt 35 degrees, azimuth 180 degrees, 10% losses, inverter enabled; 1 kW normalized Vestas V90 3000 output and 80 m hub height. These are resource simulation assumptions, not a site-specific turbine selection. Annual specific yields: 1612.559 kWh/kWp (PV), 2377.736 kWh/kW (wind); daily 4.42 and 6.51; CF 18.41% and 27.14%. Resource sequences are rotated +3 hours together to preserve all original values under a representative cyclic local-clock year. The first three modeled hours come from the last three UTC hours, explicitly mapped in `resource_time_mapping.csv`.

Hourly synthetic demand (56,565.61257283588 kg/year) and TOU tariff remain unchanged. The independent reconstruction validates the original source CSV timestamps, fractional resource values, the full normalized input byte hash and the synthetic demand generator. The demand/tariff source is `inputs/demand_tariff.csv`; no previous PV/wind profile is needed.

## Immutable implementation

The numerical engine files listed in `results/published/data/run_manifest.json` have exactly the SHA-256 hashes in the original completed research manifest. Internal historical filenames, identifier strings and original source comments are kept solely for provenance, including the original launch/input reconstruction code. The public entry point is `run_pipeline.py`. The original input-preparation script in the engine references a historical prior-profile snapshot; it is retained for hash traceability, not as the public workflow. The new independent input reconstruction uses only current data and reproduces the normalized vectors byte-for-byte. The original historical sizing table is used only to seed the first-stage optimizer via its six design variables; old numerical performance values are not used as research results. Old resource profiles, old executable model and manuscript source are deliberately not in the publication repository.

The original result manifest records Numba acceleration. New experiments on other engines, environments and machines may find slightly different optima or execution times. Results are best-found feasible candidates under finite search budgets, not certified global optima. Full original first-stage reference snapshot (all case logs and original full reference bytes) is not available in the supplied final archive. The final candidate library and exported first-stage optimizer/seed statistics are included; a fresh first-stage reference can be regenerated.

## Code-to-paper mapping

| Evidence | Manuscript use |
|---|---|
| baseline_architecture_summary.csv | Architecture performance, sizes and costs (Tables 2–3, Figures 2–3) |
| hbed_summary.csv, hbed_cost_curves.csv | Baseline H-BED, constraint/GECC sensitivity and technology results (Figures 4–6, Tables 4–7) |
| electricity_price_comparison.csv, critical_price_brackets.csv | Sampled near-parity price bracket; no exact root claimed |
| distance_loss_cost_curves.csv, distance_loss_hbed_brackets.csv | Connection/loss interval sensitivity in supplementary tables |
| matched_budget_benchmark_summary.csv, independent_seed_hbed_summary.csv, warm_seed_hbed_summary.csv | Matched evaluation budget and paired-seed stability |
| baseline_refinement_convergence.csv | Supplementary convergence figure, 12 runs |
| baseline_hourly/ | Six 8,760-hour traces and per-case hashes |
| complete_candidate_library.csv | 384 initial and 180 refinement candidates |
| Full separate raw output archive | 338 distinct final cases, 180 refinement histories, 2,960,880 hourly rows |

Published results: all six baseline architectures feasible; 314 of 338 final case designs feasible, 24 diagnostic. Grid+PV LCOH 9.62 USD/kg, off-grid PV/wind/battery/diesel 12.74 USD/kg. Baseline H-BED 47.69 km for 40,000 USD/km and 73.89 km for 25,000 USD/km. The sampled zero-distance price bracket is 0.21–0.22 USD/kWh. No feasible grid comparator at the 0 or 5 kg operational CO2/kg H2 ceiling; no monetary parity is assigned. These are conditional scenario results, not utility quotes or field validation.

Physical audits recalculate LOHS, hydrogen service, AC and battery balances, cyclic inventory, grid cost and emissions. Full archive verification checks 2,366 per-case file hashes and 180 convergence-history hashes. The prior audit reports are retained as evidence; the new pipeline provides a separate independent audit.
