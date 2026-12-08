# Experiment Log: Flow Matching

## Setup
- **Date:** December 2026
- **Hardware:** CPU (No CUDA available)
- **Libraries:** torch 2.15.0+cpu, torchvision, yaml

## Code Implementation
- Implemented `compute_fm_loss` (TODO 16) in `train.py`.
- Implemented `euler_sample` (TODO 17) and `euler_sample_cfg` (TODO 18) in `sample.py`.
- Ran `check_setup.py` to verify model building, forward passes, and null token indexing. All checks passed.

## Training & Evaluation (Skipped)
- Full training (200K steps) was skipped due to hardware constraints.
- FID evaluation was skipped as it requires generated samples.