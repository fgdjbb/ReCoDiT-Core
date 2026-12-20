# Object-level experiments

Version 1.3.2 adds the study drivers and offline checks. It contains no frozen predictions, reference rosters, annotations, weights or replay shards. Keep all generated files outside the repository. The procedures below describe the study protocols. We have checked imports and core unit tests for this release. The full experimental workflow has not been independently reproduced.

## Inputs and preparation

Use Bash on Linux and Python 3.12 with assertions enabled. Start in a clean extraction of the **manual v1.3.2 release ZIP**. Check the outer ZIP with its companion SHA256SUMS.txt before extracting. In the extracted directory run the commands below. Set W to a new empty directory outside Git. Set COCO2017 to the directory containing the three unmodified ZIPs from [COCO 2017](https://cocodataset.org/#download) listed in the [README](README.md). Review [third-party terms](THIRD_PARTY_NOTICES.md) before obtaining any inputs.

Use a CPU environment with EV2/Reproduction/cpu-requirements.txt. Set IP to the absolute Python executable of the inference environment described in EV2/Reproduction/requirements.txt and UP to the Python executable for the additional study scripts. For UP use the CPU numerical stack (NumPy 2.3.2, SciPy 1.18.1, Pillow 11.3.0, pycocotools 2.0.11) plus torch 2.8.0+cu128, torchvision 0.23.0+cu128, timm 1.0.27 and the relevant upstream dependencies. The inference pins differ from the study stack. Use compatible CUDA 12.8 tools, a C++ compiler and the appropriate TORCH_CUDA_ARCH_LIST. The original GPU was an RTX 5090. These are observed versions, not a portable installation lock.

~~~bash
set -eu
: "${W:?}" "${COCO2017:?}" "${IP:?}" "${UP:?}"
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

For optional offline checks, BASE_ZIP must point to the manual [v1.3.1 release ZIP](https://github.com/fgdjbb/ReCoDiT-Core/releases/tag/v1.3.1). The checker verifies this pinned **prior** release and the requested local inputs. To verify v1.3.2 use sha256sum as above. There is no whole-file digest for train2017.zip. The split hash covers selected image hashes and order.

~~~bash
python "$W/verification/check_inputs.py" "$BASE_ZIP" --coco "$COCO2017" --ev2 "$EV2_ROOT"
~~~

## Cascade-DETR · Sections 5.1, 5.2, 5.4 and S5.3

Obtain the [upstream ZIP](https://codeload.github.com/SysCV/cascade-detr/zip/709ee71eba5014aa5a76cc70563f15cc418983dc) at study/work/repositories/T07.zip and [COCO checkpoint](https://huggingface.co/mqye/cascade-detr/resolve/5ad9ac3238e3d7afdd43e10790c117e6454e54b0/pretrained_checkpoints/coco.pth) at study/work/qr/coco.pth under W. Create the parent directories first. Check both digests in verification/inputs.json before extracting. The model builder reads the upstream argument parser and imports external code. It uses the DINO archive and compiled deformable attention operator from EV2. Run only with trusted inputs.

~~~bash
cd "$W/study"
python ../verification/check_inputs.py "$BASE_ZIP" --cascade .
unzip -q work/repositories/T07.zip -d work/repositories/
mv work/repositories/cascade-detr-709ee71eba5014aa5a76cc70563f15cc418983dc work/repositories/T07
"$UP" scripts/qr_eval.py
for offset in 0 256; do "$UP" scripts/qr_repeat.py "$offset"; done
for offset in 0 256; do "$UP" scripts/qr_scope.py "$offset"; done
~~~

Use R50, 300 queries, seed 20261219 and batch size one. The class score and its quality product use identical boxes. The two 256-image panels share 200 development and 256 reference images. Inspect Car at K=100 in data/qr_scope/scope.csv and data/qr_next_scope/scope.csv for the all-query, raw linked and ordinal linked changes (Table 2). Check SS choice 148 against the empty choice in data/qr_repeat/same_box.csv. The second panel and wider edit are exploratory. Budget GPU time for repeated inference and CPU time for matching and 697 choices.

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

Seed 20261212. The two mini scripts prepare the original checkpoint comparisons. The hybrid uses the donor's final classification head with recipient boxes and slots. H in the article is C in the scripts. Inspect data/bridge_DINO.csv and data/bridge_RT.csv for SS, SX, XS and XX, with zero to three of 16 batches (697 choices). Compare Car K=100 against Table 2 and Section 5.2. The original hybrid study retained aggregate results without complete candidate traces. Fresh inference cannot recover that missing historical evidence.

## Co-optimal Bicycle assignments · Table 3 and S5.5

~~~bash
cd "$W/study"
python scripts/association.py
python scripts/pair_ties.py
for segment in 0 1 2; do python scripts/bike.py "$segment"; done
python scripts/bike.py total
~~~

The default assignment check targets DINO Bicycle validation. The optional broader historical mode needs separate EV1 records. Compare the integer objectives and membership, then inspect data/tie_effects.csv and data/bike/summary.csv for XS at K=20. Each mapping has 697 choices. Compare rational AP and COCOeval separately at the 0.25-point margin. The three CPU segments can run serially and resume locally. Treat all outputs, including edges.csv, as controlled records.

## Complete 32-batch replay · Sections 5.5, S13 and S15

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

For Car K=100 the domain contains 1,149,017 choices per arm (up to six of 32 batches). The scan reads the matching complete.json, audit, event, endpoint and probe files under Certificates. Expect 562 blocks per arm and eight completed summaries before merging. Inspect ExactReplay/LARGE_SHARDS.csv, LARGE_PAIRED_BOUNDS.csv in that directory, and TransferDecisions/LARGE_DECISIONS.csv. The probe step covers a subset. The eight full checks produce data/fullscan_* and compare against locally generated shards. Comparing to the original run would require access to its withheld records. The optional checker flag --shards verifies only local receipts and file hashes.

Allow many CPU hours and disk space for the inputs, generated arrays, certificates and shards. The scanner uses Linux fork. Adjust NREPLAY to available memory (historically 18 workers, roughly 2–6 GiB peak RSS per worker including shared pages). The merge uses eight workers. Check the 83,200-second time window, 3.5 GiB free-space guard and Runtime/STOP or Runtime/pause_large if interrupted. Inspect the cause before resuming. Keep each partial run with its own inputs.
