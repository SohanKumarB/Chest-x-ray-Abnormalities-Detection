# PulmoAI — reported evaluation artifacts

These files were shared by **Siddharth ([siddharthh7t2-ship-it](https://github.com/siddharthh7t2-ship-it/Chest-Xray-Detection), "PulmoAI")**,
a teammate working on the same topic, on 2026-12-31.

`evaluation_results.txt` reports, on a **1,016-image test set**:
99.92% accuracy, 99.95% precision, 99.92% recall, 99.93% F1, confusion matrix
`[[522, 1, 2], [0, 386, 1], [3, 1, 100]]` and per-class classification report
(Normal 525 support, Pneumonia 387, Tuberculosis 104).

**These numbers are reported by the author, not independently verified here.** Caveats:

- The header of `evaluation_results.txt` (99.92/99.93) disagrees with the classification
  report inside it (0.9921), and the accompanying figures show 99.61% (`performance_graph.png`,
  `performance_metrics.png`) vs 99.21% (`performance_line_graph.png`) — i.e. the artifacts
  come from different runs/states and are mutually inconsistent.
- 1,016-image test split and training recipe (1 epoch, frozen ImageNet features) were not
  reproduced by us; the test split is likely drawn from the same sources as the training
  images, and the public TB image pools contain many near-duplicates. Accuracy of this
  magnitude on chest X-rays should be treated as **inflated by leakage**, not as clinical
  performance.
- The strongest defensible number is the Tuberculosis recall: **100/104 ≈ 96.2%**.

If you cite these results, cite the author and these caveats. Do not present them as
independently validated model performance.

Files:
- `evaluation_results.txt` — raw reported metrics
- `confusion_matrix.png` — reported test-set confusion matrix
- `performance_graph.png`, `performance_metrics.png` — bar charts (99.61%)
- `performance_line_graph.png` — line chart (99.21%)
