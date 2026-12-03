# Weights2Fix

Code, networks and edit logs for the paper

> **Weights2Fix: Training-free maintenance of infrastructure segmentation networks by an LLM agent that edits their weights**
> Aisha Ajmal, Elyas Asadi Shamsabadi, Luming Shen, Daniel Dias-da-Costa (The University of Sydney)

Weights2Fix lets a large language model (LLM) agent maintain a trained segmentation network by editing its weights
directly, without gradients or retraining. The agent works in a sandbox that blocks training, limits the number of
evaluations on validation images, and records every edit. The submitted network is rebuilt by replaying the edit log
and scored once on test images the agent never sees.

Five maintenance tasks are covered: **repair** of damaged weights, **quantisation**, **compression**, **adaptation**
to new imaging conditions and **improvement** of healthy networks.

## Contents

| Folder | What it holds |
|---|---|
| `code/crack500/` | Framework code used for the four CRACK500 networks (m1–m4) and the compression network c1 |
| `code/ten_datasets/` | Framework code used for the ten further datasets (binary and multi-class) |
| `networks/crack500/` | m1–m4 and c1: architecture file, `config.yaml` and trained weights (`model.pt`) |
| `networks/ten_datasets/` | The trained base network for each of the ten datasets (except S2DS, see Data) |
| `edit_logs/` | For every case: the task setup, the agent's edits and written explanation (`submission.json`), and the validation and test results |


Each `code/*/` folder contains:

- `weights2fix/`: the framework (agent, sandbox, faults, baselines, replay and scoring)
- `agents/`: the LLM interface (Anthropic API)
- `pipeline/`: data loading, training and metrics
- `configs/`: experiment and dataset settings

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r code/ten_datasets/requirements.txt
```

The experiments used Python 3.11.7, PyTorch 2.14 and NumPy 2.4. The agent does not need a GPU.

The agent calls Claude Opus 5.5 through the Anthropic API. Set your own key as an environment variable. It is never
stored in the code:

```bash
export ANTHROPIC_API_KEY=...
```

## Data

The datasets are **not** redistributed here. Download them from their original sources and set the paths in the
`configs/data_*.yaml` files:

CRACK500, DeepCrack, S2DS ([Benz and Rodehorst, 2022](https://github.com/ben-z-original/s2ds)), Corrosion condition states, HBD, CDW, RescueNet, FloodNet, Bijie, LoveDA and RailSem19 (see
the paper for references and the splits used).

## Reproducing the results

**Rescoring a submitted network** needs no API calls and no GPU. It rebuilds the network from `networks/` and the edit
log, then scores it on the test images:

```bash
cd code/ten_datasets
python -m weights2fix.test_eval ../../edit_logs/ten_datasets/<task>/<case>
```

**Running the agent on a case** uses the API (about US$0.2–5 per case):

```bash
python -m weights2fix.run --task repair --fault sign_flip --seed 0 --run_dir ../../networks/crack500/m4 --out results/my_run
```

**Baselines and the evaluation-matched random search:**

```bash
python -m weights2fix.run --task quantize --bits 3 --method quant_mse_clip ...
python -m weights2fix.search_baseline ...
```

> **Note.** The commands above are templates; check `python -m weights2fix.run --help` for the exact arguments.

## Citation

```bibtex
@article{Ajmal2026Weights2Fix,
  title   = {Weights2Fix: Training-free maintenance of infrastructure segmentation networks by an LLM agent that edits their weights},
  author  = {Ajmal, Aisha and Asadi Shamsabadi, Elyas and Shen, Luming and Dias-da-Costa, Daniel},
  journal = {Automation in Construction},
  year    = {2026},
  note    = {under review}
}
```

## Licence

[To be decided, e.g. MIT for the code and CC BY 4.0 for the networks and logs.]

## Acknowledgements

Computations used the National Computational Infrastructure (NCI), which is supported by the Australian Government.


## Data
The datasets are not redistributed here; download them from their original sources.
S2DS: Benz, C., Rodehorst, V. (2022). Image-based detection of structural defects using hierarchical multi-scale attention. DAGM GCPR, LNCS 13485, 337-353. Dataset: https://github.com/ben-z-original/s2ds (academic use only, under its terms of use). Networks trained on S2DS are not included; they can be reproduced with the code and the S2DS data.

Supplementary Table S1 (per-case results on the ten further datasets): Supplementary_Table_S1.xlsx
