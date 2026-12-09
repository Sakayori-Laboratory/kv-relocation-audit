# E6 factorial heatmap contract

- **Analytical question:** how do the three post-E5-selected oracle axes vary
  across the complete frozen E6 3x2x2 grid, and what happens at their declared
  smallest intersection?
- **Supported takeaway:** the three strong one-axis marginal recoveries do not
  compose into the smallest tested intersection. The predeclared product
  diagnostic is `55.2%`,
  while the tiny-cell recovery is `38.0%`
  (residual `-17.2` recovery points).
- **Family and variant:** two-facet 3x2 heatmap. Rows are all/tail-15/tail-5
  token scopes; columns are all/middle layer scopes; facets are K+V and V-only.
- **Scale:** both panels share a linear 0--100% normalized-recovery color scale.
  Raw and full-gold anchors are common to all cells, so recovery is an affine
  transformation of accuracy within this frozen audit.
- **Cell text:** large text is normalized recovery `R`; small text is logical
  overwritten-state fraction. The latter is not a measured or modeled cost.
- **Non-color encoding:** solid orange outlines mark the three selected
  marginals; a dashed charcoal outline marks the frozen tiny intersection.
- **Callout:** reports only the predeclared multiplicative diagnostic, its
  percentile interval, and tiny-cell PF-split EM64. It is not an independence
  theorem or mechanistic factorization model.
- **Inference boundary:** the 18 accuracy-scale DiDs in
  `factorial_interactions.csv` are post-hoc descriptive contrasts with paired,
  seed-stratified percentile intervals and no multiplicity correction. They are
  not the figure's confirmatory claim.
- **Cell-table intervals:** `factorial_cells.csv` preserves the pointwise
  percentile recovery intervals and adds explicit `max_t_recovery_ci95_low`
  and `max_t_recovery_ci95_high` columns for the frozen 12-cell oracle family.
  Those simultaneous intervals are independently reconstructed from the frozen
  bootstrap and reconciled against the original E6 `path_rows.csv`; the raw
  control is outside that family and therefore has blank max-T fields.
- **Population:** the same 90 SmolLM2/WikiText-2 E6 cases, 30 per content-seed
  stratum; greedy EM uses the frozen 30-case subset.
- **State boundary:** all cells are oracle hybrid cache states and may be
  unreachable by an ordinary selective forward. Logical state fraction is not
  recomputation percentage, FLOPs, HBM traffic, latency, or speedup.
- **Output:** a full vector PDF/300-dpi PNG for supplement use, a compact 3:1
  vector PDF/PNG designed for 0.43--0.46 `\textwidth` in the main paper, and
  complete machine-readable cell/interaction CSVs. The compact version removes
  the title/subtitle/footer and delegates those qualifications to its caption;
  it retains both 3x2 grids, common anchors, cell values, and product callout.

## Frozen source bindings

- E6 protocol: `49921ed0c9d9fa3c4160c60db2216dbf222fc6b12210db6eea495e404fe4a8d5`
- Raw manifest: `0ae91a1d029f4eaf5763c41d94c9113c11801ceb0a7c37588b6d67842dcbe9f7`
- Raw completion: `4e7faf41b1c8c09f7635d9e15be133b2b5d15890b8f566fc4388a9a5d017a740`
- Physical 90-case set: `e4b88513bb76910e453430afa8199dab4ec7168868a0632450689e8e976a6465`
- Aggregate analysis: `b22a6ce83ac572bc685ce24d4b523d16c11f7c3b217948a48d39b068548b2c34`
- Aggregate path rows: `59d324fabc61ce3b11a5367a1abcbe6f9d1614d407e05bb81adcc1d2785afb60`
- Aggregate contrast rows: `8bc7e705384ba79e0c1b15328e91189c0ddd0d6cd5c57ae6da91c4193f737537`

## Caption-ready text

**Frozen E6 factorial oracle audit.** Fill and large text show unclipped
normalized raw-to-gold recovery; small text shows the logical fraction of
overwritten K/V state. Both facets share the same 0--100% scale. Solid outlines
mark the three post-E5-selected marginals and the dashed outline marks their
frozen tiny intersection. The right callout is the predeclared multiplicative
composition diagnostic, not an independence or factorization model. All states
are oracle hybrids; logical state fraction is not recomputation, memory traffic,
latency, or a deployable repair cost.
