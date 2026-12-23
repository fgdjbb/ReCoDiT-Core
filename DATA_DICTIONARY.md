# Reading the release

Use [RESULTS_MANIFEST.csv](RESULTS_MANIFEST.csv) for the file inventory and [verification/assets.csv](verification/assets.csv) for volume sizes and hashes. The results directory is distinct from the writable EV2 and study directories in a fresh run. All readers require Python assertions. Read CSV as UTF-8 with a possible byte order mark and quote-aware parsing. Some rational fields are long.

## Keys and units

* Join by the named fields, preserving panel, family, category, K, reference domain, arm, target and method wherever present. A zero-based image index is local to its ordered roster. Use image IDs to join across rosters. A query slot is local to one model and image. Do not pool the two Cascade panels.
* A is the recipient, B the supplier. For SS, SX, XS and XX the **first** letter selects the recipient and the **second** the supplier in the linked pair. S and X identify the smaller and larger rank changes under the frozen pairing rule. K limits per-image admission. Y0 is the unedited recipient AP under the same evaluation convention.
* AP and gains are in points. R or an _R suffix denotes rational AP (integer or numerator/denominator). Parse these with fractions.Fraction. Retain the exact fractions through subtraction and decisions. Other columns include decimal renderings and official floating evaluation, sometimes labelled F. Never substitute a full-detector metric for a conditional baseline. At zero use a strict gain. At positive margins include equality. In grid tables uniform success, uniform failure and mixed outcomes are distinguished from a bound that abstains.
* z starts at zero within the specific catalogue. The empty choice is the anchor. S or batches lists zero-based indices joined by plus or vertical bar. The 697 choices add up to three of sixteen batches to the same anchor. The 37-choice control adds up to two of eight. Large-domain certificate probes have their own order. Use the exhaustive block indices only with the large catalogue.
* Times ending in _s or seconds are historical seconds, and RSS columns state their memory units. Separately timed stages need not sum to end-to-end time. The release does not normalize hardware.

## Main tables and supplementary evidence

| Output | Source under results/ | Check |
|---|---|---|
| Table 3 Car, Table 4, S5.1–3 | study/qr and qr_next, their _scope folders, bridge_DINO.csv and bridge_RT.csv | Query scope, baseline and support. The wider linked edit differs from paired SS. |
| Table 5 and S5.5 | study/assignment*, tie_effects.csv and bike/ | Match integer objectives, frozen and alternative XS, then old_R and new_R gains for the three disjoint segments. |
| Table 6 | fitted/J12_2_CONTRAST_RESULTS.csv, EV1/EV1_MARGIN_COVERAGE.csv, EV2/Grid_697.csv | The rows count different questions. |
| Table 7 and S5.3 | EV2/Grid_697.csv, study/qr*/grid.csv, arms.csv and trajectory.csv.gz | Verify all arm digests and count pass, fail and mixed. Compare qr_repeat/same_box.csv and qr_next/same_box.csv separately. |
| Table 8 and S15 | fitted/J12_2_*COST.csv, study/race_trials.csv and race/ | Prepared costs, trial medians and combinatorial family sizes. |
| S5.4 and S12 | EV1/natural_Car_20.csv, EV1/Certificates, fitted/byday | Replay the fixed 20-choice sample and inspect the vehicle-day witnesses. |
| S13 and S14 | EV2/OfficialProtocolComparison, EV2/NativeEvaluation, EV2/ExactReplay, fitted/EV2_HISTORICAL_HYBRID_RESULTS.csv | Native vs conditional metrics, decision grid, exact extrema, interval widths. |
| S16 | review/coverage.csv, candidates.csv, draw.csv and classification.csv | Main group U0, U1, U2 and X mean system, diagnostic, substitution and excluded. Targeted papers are separate. |

The historical study CSVs are preserved at their reported precision. The Cascade trajectories and pairs were exported from the project-side rerun. Each AP sequence was checked against its historical digest, and the pair array against its support digest. The trajectory columns cat, K, arm and z form a key within each panel. Y0_R and AP_R are exact, gain is a decimal convenience field. In pairs.csv s_A and x_A are recipient slots and s_B and x_B supplier slots. Historical timing and observation records are not replaced by the costs of verification. The algebraic definitions in Tables 1 and 2 are not measured datasets.

## Optional data

* ledger adds per-choice EV1 and EV2 data and detailed EV2 certificate results. events and events1 add the EV2 and EV1 certificate trees. A complete.json file, where present, lists per-arm file hashes. The audit and event arrays encode TP positions and changes, and endpoint streams for ten overlap thresholds. Use the supplied readers and never enable pickle.
* predictions supplies scores.npy and boxes.npy per checkpoint plus joint.npz and native evaluation arrays. Follow the split row order and EV2/Code/freeze.py for the class order, coordinate system and shapes. The numbered raw all-class NPZ blocks are represented by hashes and the inference recipe. This is a projection of the prediction archive.
* For each group above, verification/GROUP.csv maps a path and byte offset to a ZIP entry, its digest, full size and full SHA-256. Some files span volumes. fetch.py reconstructs them. Do not concatenate ZIP files.
* shards holds original AP-only binary records. The volume name identifies family, arm and part. Each member begins at its named choice index. The block table EV2/ExactReplay/LARGE_SHARDS.csv gives half-open ranges and extrema. Each fraction has two big-endian unsigned 16-bit lengths, followed by unsigned big-endian numerator and denominator. No executable serialization is used.
* The fitted summaries have additional conditions. Keep the [notices](THIRD_PARTY_NOTICES.md) and [Regents text](results/fitted/REGENTS.rst) with these data.

## Additional records

The scores1 group restores the EV1 split-specific DINO files under results/EV1/FrozenOutputs. It keeps the exact numeric images (COCO IDs), wh, slots, categories, pred_boxes and class_scores fields. The model ID is in the filename. There are three class scores per query. The full logits and duplicate string field are omitted. Use the supplied natural/challenge reader. The development panels have different eligibility rules.

The trials directory pools historical measurements and comparator checks. Each compressed CSV retains source_file and one-based source_row for the original row order. Empty fields can indicate different original schemas. Process IDs were removed. cost, scost, extra and fold contain timed controls. fcost and dcost include fitted data. api, dverify, closure, dual, scheck, spaced, scales and tail record replay, bound and numerical checks. nested records partitioned reference runs. summaries includes budget, policy, tie and gain records. Use the panel and family to identify the applicable data notices. Historical controls include exploratory methods. A timing result alone provides no guarantee. For Figure 6 use the four named fits from S14_Fig6a.csv. The common and nested rows are separate comparisons.

The working EV2/TransferDecisions/fixed_best_summary.csv and fixed_best_witnesses.csv compare to files of the same name directly under results/EV2. TransferDecisions/differing_certificates.csv follows its original subdirectory. The four native AP comparison files allow for the documented change in the inference source counts. New counts must be 5,456 with zero reused. Timing, RSS and process-specific metadata are not scientific targets. Verification receipts under verification/report are separate from the historical observations.
