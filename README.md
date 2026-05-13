# SEG-ATP: Segment-Level Learning for LLM-Based Theorem Proving

<p align="center">
    <a href="https://arxiv.org/abs/2605.11905"><img alt="paper" src="https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv"></a>
    <a href="https://huggingface.co/475vdvbcfjdn/SEG-ATP"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107?color=ffc107&logoColor=white"/></a>
</p>

This repository contains the implementation of our paper:

***Rethinking Supervision Granularity: Segment-Level Learning for LLM-Based Theorem Proving***

---

## 📁 Directory Structure

```text
SEG-ATP/
├── README.md
├── requirements.txt             # Python dependencies
├── data_preparation/            # Data pipeline (download → extract → segment → build)
│   ├── download_datasets.py     # Download STP, LeanWorkbook, NuminaMath-LEAN
│   ├── dojo.py                  # Lean REPL interaction
│   ├── process_stp.py           # Extract proof paths for STP
│   ├── process_leanworkbook.py  # Extract proof paths for LeanWorkbook
│   ├── process_numina.py        # Extract proof paths for Numina
│   ├── seg_proof_trajectory.py   # Segment proof trajectories
│   └── build_datasets.py        # Convert shards to training JSON
├── eval/                        # Evaluation
│   ├── start.py                 # Entry point
│   ├── tasks.yaml.template      # Config template
│   └── src/
│       ├── dojo/                # Lean REPL interaction
│       ├── eval/                # Search algorithms (best_first, seg_best_first, goal_rollout_best_first, etc.)
│       └── model/               # vLLM-based model server
```

---

## ⚙️ Setup

### 1. Prerequisites

- Lean 4 environment with `lake` and `elan` and a local Lean 4 repository
- Set `LEAN4_REPO_PATH` in each `process_*.py` to point to your local Lean repo

### 2. Create Conda Environment
```bash
conda create -n atp python=3.11 -y
conda activate atp
pip install -r requirements.txt
```

---

## 📊 Data Preparation

Run the pipeline in order:

```bash
cd data_preparation

# Step 1: Download datasets from HuggingFace
python download_datasets.py

# Step 2: Extract verified proof trajectories
python process_stp.py --workers 100 --start_shard 0 --save_step 100 --load_prev
python process_leanworkbook.py --workers 100 --start_shard 0 --save_step 100 --load_prev
python process_numina.py --workers 100 --start_shard 0 --save_step 100 --load_prev

# Step 3: Segment verified proof trajectories  (choose a mode)
python seg_proof_trajectory.py --dataset leanworkbook --seg_mode num_goals --workers 100

# Step 4: Build training JSON
python build_datasets.py \
  --input_dir ../data/leanworkbook/num_goals_seg_leanworkbook_shards \
  --output_file ../data/leanworkbook/num_goals_seg_leanworkbook.json
```

> Steps 3 and 4 use `leanworkbook` with `num_goals` as an example. Replace with your target dataset and segmentation mode. Supported datasets: `stp`, `leanworkbook`, `numina`. Supported modes: `num_goals`, `token`, `tactic_edit_distance`, `state_edit_distance`, `wholeproof`.

Training uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). Each sample follows the `instruction`/`input`/`output` format:

```json
{"instruction": "[GOAL]\n<proof state>\n[PROOFSTEP]\n", "input": "", "output": "<tactic>"}
```

---

## 🧪 Evaluation

Our evaluation code builds on [LeanDojo](https://leandojo.org), upon which the SEG-ATP search framework is built.

```bash
cd eval
cp tasks.yaml.template tasks.yaml    # edit to match your setup
python start.py --config tasks.yaml
```

Available search algorithms: `best_first`, `seg_best_first`, `goal_rollout_best_first`, `wholeproof`.

---

## 🙋 Contributing & Issues

We welcome issues, feature requests, and feedback from the community. Please feel free to [open an issue](https://github.com/NJUDeepEngine/SEG-ATP/issues) if you encounter any problems or have suggestions!

---

## 📚 Citation

```bibtex
@misc{xu2026rethinkingsupervisiongranularitysegmentlevel,
      title={Rethinking Supervision Granularity: Segment-Level Learning for LLM-Based Theorem Proving}, 
      author={Shuo Xu and Jiakun Zhang and Junyu Lai and Chun Cao and Jingwei Xu},
      year={2026},
      eprint={2605.11905},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2605.11905}, 
}
```
