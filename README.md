# ReCoDiT v1.3.2

**ReCoDiT: Object-Level Ordinal Diagnostics with Conditional AP Guarantees for Detection Transformers**

ReCoDiT checks whether an AP comparison at fixed candidate boxes holds across a specified family of reference batches. It computes bounds on admission and greedy matching, then propagates them to classwise average precision.

[Download the versioned code](https://github.com/fgdjbb/ReCoDiT-Core/releases/tag/v1.3.2) · [License](LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Reproducing the intervention studies

The [experiment guide](REPRODUCTION.md) lists the input files, command order, resource requirements and checks for each study. Use a fresh writable copy for generated files.

| Study | Entry points |
|---|---|
| Cascade-DETR | study/scripts/qr_eval.py, qr_repeat.py, qr_scope.py |
| DINO and RT-DETR classifier swaps | study/scripts/modules.py, bridge.py |
| Co-optimal Bicycle assignments | study/scripts/association.py, pair_ties.py, bike.py |
| Exhaustive replay | EV2/Code/large.py, large_verify.py, study/scripts/million.py |

The [offline checker](verification/check_inputs.py) expects the pinned [v1.3.1 ZIP](https://github.com/fgdjbb/ReCoDiT-Core/releases/tag/v1.3.1) as its baseline. Use the checksum files below for v1.3.2. The new drivers passed import checks. The experiments were not rerun for this release.

## Scope and verification

The release contains the core implementation, unit tests, a synthetic example and COCO reconstruction scripts. The MIT license applies only to original code the contributors have the right to license. Use the providers' terms for all external materials. Obtain data and model files lawfully and separately.

| Check | Scope |
|---|---|
| Core tests | The project ran the unit tests and the synthetic example. These use no restricted data. |
| Saved experimental results | Project-side checks verified exact replay records against frozen results. These records are withheld. |
| Fresh inference | Project-side runs checked selected reconstruction paths. Full independent training and end-to-end inference across all experiments remain unverified. |

This code release contains no photographs, ground-truth tables, sample rosters, weights, fitted arrays, measured result tables or event ledgers. Some research assets remain restricted by data and model licensing conditions. The historical fitted workflow and offline paper-table checks require separate assets. This release grants no access to them.

## Installation and first run

Extract the release ZIP into an empty directory. The release page includes a SHA-256 checksum for the ZIP. From the extraction root, verify the individual files before running the example.

Use Linux and CPython 3.12 with assertions enabled. Use a clean environment and a fresh output path.

~~~sh
sha256sum --quiet -c SHA256SUMS.txt
python3.12 -m venv ../cpu-env
. ../cpu-env/bin/activate
python -m pip install -r requirements.lock
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
mkdir ../synthetic
python core_tests.py ../synthetic
~~~

Expect 23 unit tests and 26 input checks. The latter command runs a subset of tests and a two-image fixture with three legal choices and exact AP bounds. This establishes basic behavior only. Some v1.3.2 modules reference other modes of the original full distribution. The historical fitted, ledgers and paper table workflows are outside this subset.

## COCO reconstruction

Use a fresh writable copy outside the source tree for each family. Obtain authorized [COCO 2017](https://cocodataset.org/#download) train2017.zip, val2017.zip and annotations_trainval2017.zip. Retain their native paths. Set the COCO2017 environment variable to the absolute directory containing the three ZIPs. The first command below regenerates EV1 membership from the original selection code with local paths adapted. EV2 uses membership only to define the separate unseen panel. Keep generated data outside Git.

~~~sh
export COCO2017=/absolute/path/to/COCO2017
python -m pip install -r EV2/Reproduction/cpu-requirements.txt
cp -R EV2 ../run-rt
cd ../run-rt
mkdir -p ReferenceCatalogues
python Code/prepare_ev1.py
python Code/data.py
sha256sum Assets/EV1_FROZEN_SPLITS.csv EV2_FROZEN_SPLITS.csv
~~~

Expect c4cd83090a10e69e6b929ff6b5fa6eaa7acdd2f672751c81e630065347777f6a and 2d063883b298ef19a0860af6df86be12758ec31a471474bf7cd2769e810f9540. The CPU route also requires the packages listed in Reproduction/cpu-requirements.txt. Install the separate inference environment following Reproduction/requirements.txt and the appropriate PyTorch CUDA distribution. The tested environment used CUDA 12.8, Linux, Python 3.12 and an RTX 5090. These observed versions are not a complete cross-platform lock. Set IP to the absolute inference interpreter. Review the network destinations and [model manifest](EV2/EV2_MODEL_PROVENANCE.csv) before continuing. The scripts can download checkpoints and source archives.

For offline inputs provide Models/rt.zip at lyuwenyu/RT-DETR commit 0e359ab8821311d31108c3956111bf261a556056, Models/R18.pth and Models/R34.pth. For DINO provide Models/dino.zip at IDEA-Research/DINO commit d84a491d41898b3befd8294d1cf2614661fc0953, Models/DINO_0011.pth and Models/DINO_0033.pth. Use upstream commit ZIPs with the original commit comment. The entry checks SHA-256 for required sources and checkpoints. Set TORCH_CUDA_ARCH_LIST for the actual GPU and provide a CUDA toolkit for DINO. The build changes two API calls inside the downloaded copy. Use trusted sources only.

~~~sh
export IP=/absolute/path/to/inference-env/bin/python
python Code/public_run.py RT --sources-only
python Code/public_run.py RT
~~~

The second command performs inference, native evaluation and representative Car K=100 certificates and exact replays at 37 and 697. Inspect FrozenOutputs, NativeEvaluation and Certificates in the disposable directory. Repeat from a new copy with DINO to switch families. The optional both --all-cells route requests additional cells. It needs substantial storage and processing time. No large-domain exhaustive shards or archived acceptance payloads are included. The 65 large-domain probes do not give exhaustive extrema. This subset has no independent full-run acceptance claim.

## Optional check with separately authorized records

For authorized verification with existing RT indices from the same frozen run, use a fresh run directory after rebuilding the splits. Provide the original Assets/index_R18.csv and Assets/index_R34.csv and the matching scores.npy, boxes.npy and joint.npz under FrozenOutputs/R18 and FrozenOutputs/R34. These controlled files are separate. Run

~~~sh
mkdir -p Runtime Pilot Certificates Supports
python Code/gate.py
python Code/panel.py RT Car
python Code/experiment.py RT Car 100 37 val
~~~

The exact.csv rows and events.npz in each of SS, SX, XS and XX are the replay and certificate outputs. Compare full rational AP and ordering hashes, excluding elapsed time. Do not infer independent end-to-end reproduction from a cached check.
