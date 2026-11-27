#!/bin/bash
# Phase 1 on CPU: syntactic feature extraction (Section IV-B, Tables II-III, Fig. 3)
# and the prompt sets / data package used by the GPU pipeline.
# Usage: bash scripts/run_phase1.sh /path/to/CUB_200_2011 /path/to/text_c10
# About 5 hours on a 2-core CPU (most of it in the encoder experiments).
set -e
CUB=$1; CAPS=$2
cd "$(dirname "$0")/.."

python scripts/build_cub_meta.py "$CUB"            # data/cub_meta.npz
python scripts/parse_corpus.py "$CAPS"             # data/cub_graphs.pkl
python scripts/corpus_stats.py                     # results/corpus_stats.json (Fig. 3, Section IV-A)
python scripts/build_swap_set.py                   # data/swap_set.pkl

# encoder comparison (Table II, mAP and swap columns): 5 encoders x 3 seeds
for seed in 0 1 2; do for m in bow bilstm gat_none gat_chain gat_dep; do
  [ -f results/obj1_${m}_s${seed}.json ] || python scripts/obj1_experiment.py $m $seed 8
done; done
python scripts/obj1_analysis.py                    # results/obj1_summary.json

# syntactic challenge set (Tables II-III)
python scripts/build_challenge.py                  # data/challenge_set.pkl, data/challenge_unfiltered.pkl
run(){ [ -f results/chal$3_$1_s$2.json ] || python scripts/obj1_challenge.py $1 $2 $3 $4; }
for s in 1 2; do for m in bow bilstm gat_none gat_chain gat_dep; do run $m $s A --eval_only; done; done
for m in bow bilstm gat_none gat_chain gat_dep; do run $m 0 A; done
for s in 0 1 2; do for m in bow bilstm gat_chain gat_dep; do run $m $s B; done; done
python scripts/challenge_analysis.py               # results/challenge_summary.json
python scripts/challenge_unfiltered_eval.py        # results/challenge_unfiltered.json (parse errors)

# prompts and data package for the GPU pipeline
python scripts/build_prompt_sets.py                # data/prompt_sets.pkl
python scripts/build_package.py                    # data/package.pkl
echo "Phase 1 done."
