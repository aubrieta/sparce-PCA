# PC1 confirmation data

Tracked export of all 12 three-seed PC1 confirmations: four public-support
implementations for seeds 7, 17 and 29. These are synthetic fixtures, not patient
records. Each fixture has 24 cells, 12 genes, 29 nonzeros, and 8/8/8 hospital rows.
The runs use 20 power iterations and one additional operator application for the
Rayleigh quotient. Input scale is 0.25; eigenvalues are restored to original units.

- `pc1_results.json`: loadings, eigenvalues, accuracy, stage timers, party memory
  and communication, and source hashes/provenance.
- `pc1_summary.csv`: accuracy and internal-region timing comparisons.
- `pc1_loadings.csv`: all 144 loading coefficients, indexed by seed/variant/gene.

These are single confirmation runs per variant/seed. Observed speedups are
illustrative; no repeated-run confidence intervals are available for PC1.
PC1-region timers include normalization and the final Rayleigh quotient, excluding
startup, input loading, mean preparation and output. Matrix-kernel timers cover
forward and transpose multiplications. Seed-17 process-wall values came from the
old polling clock and must not support wall-speedup claims. Original raw records
remain in ignored results directories; their relative paths and SHA-256 hashes
are retained in the JSON export. Values have the precision printed by MP-SPDZ.
Gene indices identify synthetic matrix columns, not biological gene names.
