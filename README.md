# RFD3 cyclic-peptide fine-tuning and sampling

This repository is a self-contained RFD3 code release for cyclic-peptide
binders. It contains three workflows:

1. Fine-tune an RFD3 checkpoint on the CPSea `DISULFIDE` partition.
2. Sample head-to-tail amide-cyclized binders.
3. Sample disulfide-cyclized binders, with optional canonical L-Cys/L-Cys
   TMol guidance controlled by one switch.

Model checkpoints, datasets, generated structures, plotting scripts and
post-generation evaluation code are intentionally not included.

The code is based on
[RosettaCommons/foundry](https://github.com/RosettaCommons/foundry) commit
`4686f730` and retains its BSD-3-Clause license.

## Method summary

For a disulfide ring, the two cysteines are connected through the explicit
RFD3 token-bond feature and the ordinary linear residue-position encoding is
retained:

```yaml
use_cyclic_pos_matrix: false
use_disulfide_pos_matrix: false
```

The optional inference guidance is a native PyTorch implementation of TMol's
complete canonical L-Cys/L-Cys score:

```text
E = E(SG-SG distance)
  + E(CB1-SG1-SG2 angle)
  + E(SG1-SG2-CB2 angle)
  + E(chi3 bimodal)
  + E(chi2_1 trimodal)
  + E(chi2_2 trimodal)
```

There is no flat-bottom guidance mode in this release. When
`use_ss_guidance=true`, TMol guidance is the only guidance that is built.
Both sampling scripts explicitly disable RFD3's standard classifier-free
guidance. The head-to-tail script also disables disulfide guidance. The
disulfide script uses `USE_GUIDANCE=true|false` to select TMol or no guidance.

## Installation

Python 3.12 is required. Install a CUDA-compatible PyTorch build first, then:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd rfd3_disulfide
python -m pip install -e .
```

The original RFD3 checkpoint is required for fine-tuning but is not included.
Place it at `checkpoints/rfd3_latest.ckpt`, or set `CKPT_PATH` explicitly.

## Download the CPSea disulfide partition

The downloader obtains the CPSea metadata and extracts structures from the
official `DISULFIDE` partition. The archive is large, so ensure sufficient
disk space before running it.

```bash
DOWNLOAD_JOBS=3 ./scripts/download_cpsea_disulfide.sh
```

The expected layout is:

```text
datasets/CPSea/CPSea/
├── CPSea_disulfide_index.txt
└── CPSea_pdb/
    └── *.pdb.gz
```

An existing dataset can be used by setting `CPSEA_DIR` when training.

## Fine-tuning

Fine-tuning starts from the original RFD3 weights. Only the explicit
disulfide token-bond feature is used for ring connectivity; no disulfide
position matrix is generated.

```bash
CUDA_VISIBLE_DEVICES=0 \
CKPT_PATH=/path/to/rfd3_latest.ckpt \
CPSEA_DIR=/path/to/CPSea/CPSea \
./scripts/train_disulfide.sh
```

Additional Hydra overrides may be appended, for example:

```bash
./scripts/train_disulfide.sh \
  trainer.max_epochs=200 \
  trainer.n_examples_per_epoch=50000
```

The default learning rate is `1e-5`. Set `LEARNING_RATE` to override it.

## Preparing inference specifications

Two templates are supplied:

- `examples/terminal_head_to_tail_binder.json` uses
  `use_cyclic_pos_matrix=true` and `head_to_tail_pairs=[[1,L]]`.
- `examples/terminal_disulfide_binder.json` uses terminal cysteine constraints,
  `disulfide_pairs=[[1,L]]`, and no cyclic/disulfide position matrix.

Copy the appropriate template and update:

- `input`: absolute path to the target structure;
- `contig`: peptide length and receptor residue range;
- `select_hotspots`: target hotspot residues and atoms;
- closure endpoint indices when changing peptide length;
- receptor chain identifiers if the target is not chain `A`.

For a disulfide peptide of length `L`, terminal closure requires both
`aa_constraints={1:CYS,L:CYS}` and `disulfide_pairs=[[1,L]]`.

## Sampling a head-to-tail cyclic peptide

TMol guidance is specific to disulfides and is always off in this script. The
default checkpoint path is `checkpoints/rfd3_latest.ckpt`.

```bash
CUDA_VISIBLE_DEVICES=0 \
CKPT_PATH=/path/to/rfd3_latest.ckpt \
INPUTS_JSON=/path/to/head_to_tail_inputs.json \
DIFFUSION_BATCH_SIZE=20 \
N_BATCHES=10 \
./scripts/sample_head_to_tail.sh
```

## Sampling a disulfide cyclic peptide

The same script handles both comparison conditions. `USE_GUIDANCE=false` is
the default.

Without guidance:

```bash
USE_GUIDANCE=false \
CKPT_PATH=/path/to/disulfide_finetuned.ckpt \
INPUTS_JSON=/path/to/disulfide_inputs.json \
./scripts/sample_disulfide.sh
```

With TMol guidance:

```bash
CUDA_VISIBLE_DEVICES=0 \
USE_GUIDANCE=true \
CKPT_PATH=/path/to/disulfide_finetuned.ckpt \
INPUTS_JSON=/path/to/disulfide_inputs.json \
DIFFUSION_BATCH_SIZE=20 \
N_BATCHES=10 \
./scripts/sample_disulfide.sh
```

Default TMol guidance parameters are:

| Environment variable | Default | Meaning |
|---|---:|---|
| `USE_GUIDANCE` | `false` | enable or disable TMol disulfide guidance |
| `TMOL_WEIGHT` | `0.01` | global guidance weight |
| `TMOL_START_FRACTION` | `0.50` | enable during the final 50% of sampling |
| `TMOL_GRADIENT_CLIP` | `0.05` | per-design weighted update norm clip |
| `TMOL_GD_STEPS` | `1` | gradient steps per diffusion step |

Both sampling scripts use `step_scale=3`, `gamma_0=0.2` and seed `20261205`
by default. These can be changed with `STEP_SCALE`, `GAMMA_0` and `SEED`.

## TMol attribution

The score formula and parameters were ported from the official TMol
[implementation](https://github.com/RosettaCommons/tmol/blob/master/tmol/score/disulfide/potentials/potentials.hh)
and
[parameter file](https://github.com/RosettaCommons/tmol/blob/master/tmol/database/default/scoring/disulfide.yaml).
The implementation uses analytic coordinate gradients and does not require a
TMol runtime installation.
