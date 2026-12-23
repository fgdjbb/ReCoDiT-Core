# Recomputing the original experiments

Start with the [CPU installation](README.md). Install additional packages with **python -m pip install -r EV2/Reproduction/cpu-requirements.txt**. The fresh path uses no saved results. Reserve disk space for the original COCO ZIPs, models and tens of GB of working data. Keep a clean, unchanged extraction under RELEASE and export its absolute path.

## Inputs and preparation

Use Bash on Linux and Python 3.12 with assertions enabled. Start in a clean extraction of the **manual v1.4.0 release ZIP**. Check the outer ZIP with its companion SHA256SUMS.txt before extracting. In the extracted directory run the commands below. Set W to a new empty directory outside Git. Set COCO2017 to the directory containing the three unmodified ZIPs from [COCO 2017](https://cocodataset.org/#download) listed in the [README](README.md). Review [third-party terms](THIRD_PARTY_NOTICES.md) before obtaining any inputs.

Use a CPU environment with EV2/Reproduction/cpu-requirements.txt. Set IP to the absolute Python executable of the inference environment described in EV2/Reproduction/requirements.txt and UP to the Python executable for the additional study scripts. For UP use the CPU numerical stack (NumPy 2.3.2, SciPy 1.18.1, Pillow 11.3.0, pycocotools 2.0.11) plus torch 2.8.0+cu128, torchvision 0.23.0+cu128, timm 1.0.27 and the relevant upstream dependencies. The inference pins differ from the study stack. Use compatible CUDA 12.8 tools, a C++ compiler and the appropriate TORCH_CUDA_ARCH_LIST. The original GPU was an RTX 5090. These are observed versions, not a portable installation lock.

~~~bash
set -eu
: "${W:?}" "${COCO2017:?}" "${IP:?}" "${UP:?}"
export RELEASE="$PWD"
export W COCO2017 IP UP EV2_ROOT="$W/EV2" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS.txt
cp -R EV2 study verification "$W/"
cd "$EV2_ROOT"
mkdir -p ReferenceCatalogues "$W"/study/{data,logs,work}
python Code/prepare_ev1.py
python Code/data.py
sha256sum Assets/EV1_FROZEN_SPLITS.csv EV2_FROZEN_SPLITS.csv
python Code/public_run.py both --all-cells
~~~

Compare the split hashes to [inputs.json](verification/inputs.json). The last command can download source code and weights and perform a large computation. Review [model locations, revisions and hashes](EV2/EV2_MODEL_PROVENANCE.csv) first. Use the original 0011 and 0033 DINO checkpoints (epochs 12 and 34) and RT-DETR R18 and R34. The workflow prepares 5,456 images per checkpoint and writes model metadata, outputs, supports and certificates locally. It generates the 65 probes per arm for the large domain. Full enumeration requires a separate step below. The representative Car workflow alone is insufficient for the other studies. Use fresh directories for different runs.

The two split digests begin with c4cd8309 and 2d063883. The train ZIP is checked by selected images through the split. Existing models in Models/ must match the pins. The source ZIP comment and individual files are verified by public_run.py. A positional v1.3.1 archive argument to check_inputs.py is optional and only checks that older release.

~~~bash
python "$W/verification/check_inputs.py" --coco "$COCO2017" --ev2 "$EV2_ROOT"
python "$RELEASE/verification/compare_fresh.py" "$W" representative
~~~

For the representative route drop --all-cells. The equivalent split execution uses public_run.py both, then **from W/EV2** run python ../verification/remaining_cells.py 2 and python Code/decisions.py. Adjust workers for RAM. Each worker can require several GiB. Run the expanded comparison after restoring ledger, events and predictions in RELEASE. The last group includes the four official native arrays. The complete comparison checks 2,504 files.

~~~bash
cd "$EV2_ROOT"
python Code/support_summary.py
python Code/grid_witness.py
python Code/selection_witness.py
python Code/bridge.py
cd "$RELEASE"
for part in ledger events predictions; do python verification/fetch.py "$part" --cache ../volumes; done
python verification/compare_fresh.py "$W" expanded
~~~

## Cascade-DETR · Sections 5.1, 5.2, 5.4, 5.7 and S5.3

Obtain the [upstream ZIP](https://codeload.github.com/SysCV/cascade-detr/zip/709ee71eba5014aa5a76cc70563f15cc418983dc) at study/work/repositories/T07.zip and [COCO checkpoint](https://huggingface.co/mqye/cascade-detr/resolve/5ad9ac3238e3d7afdd43e10790c117e6454e54b0/pretrained_checkpoints/coco.pth) at study/work/qr/coco.pth under W. Create the parent directories first. Check both digests in verification/inputs.json before extracting. The model builder reads the upstream argument parser and imports external code. It uses the DINO archive and compiled deformable attention operator from EV2. Run only with trusted inputs.

~~~bash
cd "$W/study"
python ../verification/check_inputs.py --cascade .
unzip -q work/repositories/T07.zip -d work/repositories/
mv work/repositories/cascade-detr-709ee71eba5014aa5a76cc70563f15cc418983dc work/repositories/T07
"$UP" scripts/qr_eval.py
for offset in 0 256; do "$UP" scripts/qr_repeat.py "$offset"; done
for offset in 0 256; do "$UP" scripts/qr_scope.py "$offset"; done
~~~

Run the two exports after the panel runs. This repeats the original inference and verifies exact trajectories against the immediately preceding arm digests. Compare them to the released results separately.

~~~bash
for offset in 0 256; do "$UP" scripts/export_cascade.py "$offset"; done
python "$RELEASE/verification/compare_fresh.py" "$W" cascade
~~~

Use R50, 300 queries, seed 20261219 and batch size one. The class score and its quality product use identical boxes. The two 256-image panels share 200 development and 256 reference images. Inspect Car at K=100 in data/qr_scope/scope.csv and data/qr_next_scope/scope.csv for the all-query, raw linked and ordinal linked changes (Table 4). Check SS choice 148 against the empty choice in data/qr_repeat/same_box.csv. The second panel and wider edit are exploratory. Budget GPU time for repeated inference and CPU time for matching and 697 choices.

## DINO classifier swap and RT control · Sections 5.1–5.2 and S5.2

~~~bash
cd "$W/study"
python scripts/mini.py
python scripts/mini_all.py
for family in DINO RT; do
  "$UP" scripts/modules.py "$family" 256
  "$UP" scripts/bridge.py "$family"
done
~~~

Seed 20261212. The two mini scripts prepare the original checkpoint comparisons. The hybrid uses the donor's final classification head with recipient boxes and slots. H in the article is C in the scripts. Inspect data/bridge_DINO.csv and data/bridge_RT.csv for SS, SX, XS and XX, with zero to three of 16 batches (697 choices). Compare Car K=100 against Table 4 and Section 5.2. The original hybrid study retained aggregate results without complete candidate traces. Fresh inference cannot recover that missing historical evidence.

## Co-optimal Bicycle assignments · Table 5 and S5.5

~~~bash
cd "$W/study"
python scripts/association.py
python scripts/pair_ties.py
for segment in 0 1 2; do python scripts/bike.py "$segment"; done
python scripts/bike.py total
~~~

The default assignment check targets DINO Bicycle validation. The optional broader historical mode needs separate EV1 records. Compare the integer objectives and membership, then inspect data/tie_effects.csv and data/bike/summary.csv for XS at K=20. Each mapping has 697 choices. Compare rational AP and COCOeval separately at the 0.25-point margin. The three CPU segments can run serially and resume locally. Compare the scoped output using python "$RELEASE/verification/compare_fresh.py" "$W" bicycle. Use the modules group after the classifier runs.

## Complete 32-batch replay · Sections 5.8, S13 and S15

~~~bash
cd "$EV2_ROOT"
date +%s > Runtime/start.epoch
for family in RT DINO; do
  for arm in SS SX XS XX; do
    python Code/large.py "$family" "$arm" "${NREPLAY:-18}"
    test -s "ExactReplay/large/$family/$arm/summary.csv"
  done
done
python Code/large_verify.py
cd "$W/study"
python scripts/million.py probe
for family in RT DINO; do
  for arm in SS SX XS XX; do python scripts/million.py "$family/$arm"; done
done
~~~

For Car K=100 the domain contains 1,149,017 choices per arm (up to six of 32 batches). The scan reads the matching complete.json, audit, event, endpoint and probe files under Certificates. Expect 562 blocks per arm and eight completed summaries before merging. Inspect ExactReplay/LARGE_SHARDS.csv, LARGE_PAIRED_BOUNDS.csv in that directory, and TransferDecisions/LARGE_DECISIONS.csv. The probe step covers a subset. The eight full checks produce data/fullscan_* and compare against locally generated shards. Compare block hashes against results/EV2/ExactReplay/LARGE_SHARDS.csv and use verification/shards.py on the downloaded archives. The optional checker flag --shards verifies only local receipts and file hashes.

Allow many CPU hours and disk space for the inputs, generated arrays, certificates and shards. The scanner uses Linux fork. Adjust NREPLAY to available memory (historically 18 workers, roughly 2–6 GiB peak RSS per worker including shared pages). The merge uses eight workers. Check the 83,200-second time window, 3.5 GiB free-space guard and Runtime/STOP or Runtime/pause_large if interrupted. Inspect the cause before resuming. Keep each partial run with its own inputs.

## CPU route from released predictions

This optional test skips inference. It requires the original COCO ZIPs and CPU dependencies. Set RUN to a new empty absolute directory outside this extraction. From RELEASE, restore the predictions group and run the following commands.

~~~bash
python verification/fetch.py predictions --cache ../volumes
cp -R EV2 "$RUN/"
cd "$RUN/EV2"
mkdir -p ReferenceCatalogues
python Code/prepare_ev1.py
python Code/data.py
python "$RELEASE/verification/from_predictions.py" "$PWD"
python Code/gate.py
python Code/panel.py RT Car
python Code/experiment.py RT Car 100 37 val
python Code/recheck.py Certificates/RT_val_Car_100_37
~~~

The last two steps recompute and audit SS, SX, XS and XX over 37 choices using the staged scores. Any new timing columns depend on the machine. Use separate directories for fresh inference and cached checks.

## Recompute the large scan directly against the released shards

The original enumeration commands above write new binary blocks. A second route uses the study Simple evaluator with the same 32-batch lists and geometry memoization. Use it after the full certificate run. It reads working scores and boxes, the COCO inputs prepared in EV2, the 32-batch certificate endpoints and the released shard volumes. No original matching decisions are loaded. The evaluator computes every AP in a block before reading historical AP for that block. It checks exact integer equality, extrema, stored witnesses and certificate containment. This route does not measure the original large.py runtime or re-execute its additional prefix checks.

~~~bash
cd "$RELEASE"
python verification/fetch.py shards --cache ../volumes
export EV2_ROOT="$W/EV2"
python verification/replay_shards.py ../volumes "$W/scan" --workers 4
~~~

Expect 562 block receipts for each family and arm. Work is parallel within each arm and may take many hours. Start with an empty scan directory. To resume an interrupted run use the same paths and inputs. The completed block log is bound to input, code and reference hashes. The optional --family RT or --family DINO restricts the job. Use a new log directory for any new verification.

## EV1 from archived predictions

To rebuild the natural and challenge comparisons on the CPU, set EV2_ROOT to an absolute working EV2 directory after preparing COCO with Code/prepare_ev1.py and Code/data.py. Run from RELEASE. This route uses historical scores and freshly prepared GT. It recomputes the links, checks the frozen support, reruns admission, greedy matching and AP, and compares all 33,456 rational outputs. No model inference takes place.

~~~bash
python verification/fetch.py ledger --cache ../volumes
python verification/fetch.py scores1 --cache ../volumes
python verification/check_ev1.py
python verification/replay_ev1.py
~~~

The corresponding archive-only command is check_ev1.py. It checks stored fractions, independent replay records and intervals without needing the COCO input files.

## Figure checks and runtime details

To verify the numerical content of Figure 5, export COCO2017, restore events and predictions in RELEASE and run **python verification/check_figure5.py** with EV2_ROOT unset. To check the fresh inference instead, export EV2_ROOT pointing to the completed working directory. The reader compares positions and greedy matches at ten thresholds for image 524108. It emits numbers only. The Figure 6 script plots the released measurements. It does not reproduce the manuscript typography.

[Observed environment](verification/environment.csv) lists installed distribution versions separately for CPU, inference and study. For both GPU environments install compatible CUDA PyTorch and torchvision wheels before the remaining dependencies. Use Python 3.12, CUDA 12.8 and a working build toolchain. Check both environments with python -m pip check. For IP use EV2/Reproduction/requirements.txt and include ninja, cython and wheel. For UP follow the study column, in particular the different NumPy, SciPy and Pillow versions. An observed inventory may contain transitive and platform-specific packages. Do not install the three columns into one environment. Rebuild the operator for your GPU. Some sources may require provider access or a manual download. Place checked inputs at the paths in verification/inputs.json. The DINO and RT source ZIPs are Models/dino.zip and Models/rt.zip in the working EV2 folder.

After restoring ledger, use **python verification/relaxation.py ../decomposition** to recover the 48 EV1 decompositions and the 1,968 margin decisions in S12. Restore events1 as well and add **--records results/EV1** for the independent replay rows and prefix arrays. The enhanced check recomputes AP directly from the prefix curves.

Run Code/grid_witness.py after Code/decisions.py in an all-cell run to build the extended crossing table. decisions.py alone emits only the primary failure schema. That set is empty in EV2. The extended output has ten crossings over the small catalogues and separate panels, six of them on the 697-choice main grid. Code/bridge.py in EV2 reconstructs the 40 canonical-coordinate controls and the five Bottle gate files. It is distinct from study/scripts/bridge.py for the readout swap.
