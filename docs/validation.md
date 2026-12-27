# Distribution verification

The publication inputs and archived reference results originate from the final 2025 MERRA-2 manuscript submission package. The accompanying full research archive is distributed separately. It is not embedded in the compact GitHub-ready repository.

Checks performed during preparation:

- Reconstructed the 8,760-hour resource profiles and hydrogen demand, verified their original values and byte/hash identity.
- Audited the six archived baseline hourly traces and regenerated the ten LaTeX result tables.
- Regenerated the six numerical figure PNGs and compared pixels with the submitted versions: all six matched exactly.
- Verified the full original research archive (338 complete final case traces, 2,960,880 hourly records) and the associated checksums and physical balances. See the actual verification log in `results/published/audit/pipeline_full_archive_verification.txt`.
- Ran the public pipeline from initialization through final selection at reduced smoke-test budgets. The resulting completion status is preserved in `results/published/audit/packaging_smoke_status.json`: 340 initial candidates, 180 refinement runs, 338 physical case audits, 96 nested checks, 642 mappings, completed=true. Smoke outputs are intentionally excluded from this release and are not publication-quality results.
- Exercised checkpoint/resume during a separate six-architecture baseline smoke run. Ran the three automated public-pipeline tests successfully.

The archived full-budget research results were independently validated, not reoptimized in full during preparation. The complete original first-stage reference byte snapshot is unavailable; source and normalized input hashes, final evidence, first-stage exported tables and final physical checks are independently verified. The research command permits a fresh full-budget run without substituting smoke or previously published performance outcomes.
