# OralLens v5 declaration (24 Nov 2026, before any v5 training)

This file is the protocol for `modal_orallens.py::train_v5`. No v5 metric existed when it was written. It does not revise OralLens v1, v2, v3, v4, or the published validation-loss Swin-B result (clinic 83/100; internal AUROC 0.964, sensitivity 91%, specificity 89%; proxy AUROC 0.859).

## Why this round

Earlier attention heads were trained from a pretrained checkpoint, not from the fine-tuned Swin-B that won the clinic comparison. Version 3 also kept the epoch of highest validation AUROC, and that rule lowered the same backbone from 83/100 to 68/100. The residual and the zoom had already failed the 0.02 proxy-AUROC retention rule. This round keeps the published Swin-B function and lets a gated-attention head change it only if validation loss falls.

## Model

`v5_swin_residual`. Swin-B (`swin_base_patch4_window12_384.ms_in22k_ft_in1k`), the same network as the published benchmark. The backbone and its linear classifier are loaded from `/data/results/orallens_v1/swinb__full__s0/weights.pt` (validation-loss checkpoint, full setting, seed 0). A gated-attention MIL head reads the 12×12 Swin patch tokens. Its final linear layer is initialized at zero, and a scalar `scale` is initialized at zero. The output is `swin_linear_logit + scale * mil_logit`. At step 0 the novel term is exactly zero, so the function is the published Swin-B. There is no self-referential residual and no zoom.

## Training

Same recipe as version 1 except the learning rates. Checkpoint = lowest balanced validation loss. Patience 6, at most 30 epochs, AdamW, weight decay 0.05, cosine schedule with one warm-up epoch, batch size 16, the version-1 augmentation, source-and-label balanced sampling. Backbone and the original Swin classifier use learning rate 1×10^−6^. The MIL head and `scale` use learning rate 1×10^−3^. Flip test-time augmentation is used for the final scores, not for checkpoint selection. The validation-AUROC checkpoint rule is not used.

## Runs (public images only)

Four runs, all `v5_swin_residual`:

- Proxy seeds 0, 1 and 2 (train SMART-OM, validate SMART-OM, test Mendeley).
- Full seed 0 (public train, public validation, internal test). This run saves weights.

Cohort 2 is not uploaded. It is not used to train, stop, set a threshold, or choose a checkpoint. The published 83/100 is not replaced. A clinic score, if it is done later, is a separate local step after these weights exist.

## What will be compared

After the four runs finish, the full seed-0 internal sensitivity at the 90% validation-sensitivity threshold, and the mean proxy AUROC, are compared with the already measured fine-tuned benchmarks on the same splits: Swin-B, ConvNeXt V2-B, EfficientNetV2-S, SigLIP 2, and DINOv2-B. A higher internal sensitivity and a proxy AUROC that is not lower is the comparison. The benchmarks are not retrained.
