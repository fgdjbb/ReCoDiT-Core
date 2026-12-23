# ReCoDiT-Core v1.4.0

**Object-Level Ordinal Diagnostics with Conditional AP Guarantees for Detection Transformers**

For a fixed set of evaluation images and detections, does moving selected queries up or down the score order improve classwise AP for every permitted reference set? ReCoDiT separates replacing a score from transferring its rank. The four arms change the donor and recipient within linked pairs. Bounds on admission and greedy matching propagate to rational AP. Exact paired replay tests attainable outcomes.

[Release and data volumes](https://github.com/fgdjbb/ReCoDiT-Core/releases/tag/v1.4.0) · [Experiment guide](REPRODUCTION.md) · [Data dictionary](DATA_DICTIONARY.md) · [Verification and limitations](REPRODUCTION_VERIFICATION.md) · [Results manifest](RESULTS_MANIFEST.csv)

## First run

Use the manually attached ReCoDiT-Core-v1.4.0.zip and its companion SHA256SUMS.txt. In the download directory run **grep "  ReCoDiT-Core-v1.4.0.zip$" SHA256SUMS.txt | sha256sum -c -** before extracting to an empty directory. The checksum file inside the ZIP covers the extracted tree. The commands below start at the extraction root. Linux and CPython 3.12 were used. Keep assertions enabled. Choose fresh output paths.

~~~bash
sha256sum --quiet -c SHA256SUMS.txt
python3.12 -m venv ../cpu-env
. ../cpu-env/bin/activate
python -m pip install -r requirements.lock
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
mkdir ../synthetic
python core_tests.py ../synthetic
python -c 'from recodit.review_fixture import verify; print(verify(None))'
python verification/rebuild.py ../tables
python verification/plot_evidence.py ../tables/Figure6.pdf
~~~

Expect 23 unit tests, a subset run with 26 input checks, and a two-image fixture. All three choices give 35 AP points and the leaf hull is [35,35]. Table reconstruction uses only the included records. Start with T4.csv and T7B_S5_3.csv. Cascade-DETR panel II has 697 positive Car SS gains but only 608 gains of at least 0.25 points. Compare the rational and floating columns separately. These are finite-family statements.

## Check the measured records without a GPU

The following optional commands restore checksum-pinned data under results/. Keep a separate cache. To work offline, place the relevant release ZIPs in that cache and add --offline to fetch.py. Use the unmodified source tree for verification. Disk usage includes both downloads and restored files.

~~~bash
python verification/fetch.py ledger --cache ../volumes
python verification/verify_tables.py
python verification/check_ev1.py
python verification/fetch.py events --cache ../volumes
python EV2/Code/recheck.py "$PWD"/results/EV2/Certificates/*
python verification/fetch.py events1 --cache ../volumes
python verification/fetch.py predictions --cache ../volumes
python verification/fetch.py shards --cache ../volumes
python verification/shards.py ../volumes
~~~

The ledger group suffices for both verify_tables.py and check_ev1.py. The optional scores1 group supports [EV1 replay from saved predictions](REPRODUCTION.md). The events group supplies EV2 event streams. Run recheck.py **from the repository root with absolute paths** if the working directory changes inside your environment. The final archive check reads the original 4,496 blocks in place. It checks hashes and rational extrema without rerunning matching. For a new exhaustive calculation use verification/replay_shards.py after inference. See [asset sizes and hashes](verification/assets.csv).

## Recompute from external inputs

Obtain [COCO 2017](https://cocodataset.org/#download) train2017.zip, val2017.zip and annotations_trainval2017.zip. Install the additional CPU dependencies and prepare separate CUDA environments for inference. Consult the [model manifest](EV2/EV2_MODEL_PROVENANCE.csv), [input hashes](verification/inputs.json) and [terms](THIRD_PARTY_NOTICES.md) first. Follow [the ordered commands](REPRODUCTION.md) in a fresh writable directory outside the release. These scripts import external model code. Use trusted sources.

| Task | Entry point |
|---|---|
| Rebuild the splits | EV2/Code/prepare_ev1.py and data.py |
| DINO and RT-DETR | EV2/Code/public_run.py both, optionally --all-cells |
| Cascade-DETR panels | study/scripts/qr_eval.py, qr_repeat.py, qr_scope.py, export_cascade.py |
| Classifier swaps | study/scripts/modules.py and bridge.py |
| Bicycle assignments | study/scripts/association.py, pair_ties.py and bike.py |
| Exhaustive large replay | EV2/Code/large.py, large_verify.py and study/scripts/million.py |
| Compare a fresh run | verification/compare_fresh.py |

The [MIT license](LICENSE.md) covers original software. The records and external inputs have [separate conditions](THIRD_PARTY_NOTICES.md). Photographs, raw annotations, weights, full all-class prediction blocks, external implementations and fitted training inputs are excluded. The historical fitted work cannot be reproduced end to end from this release. Project-side tests do not establish independent third-party reproduction.
