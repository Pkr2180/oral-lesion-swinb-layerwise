# OralLens v3 declaration (21 Nov 2026, before any v3 training)

This file is the protocol for the runs launched from `modal_orallens.py::train_v3`. No v3 metric existed when it was written.

## Model

`v3_swin_gate`: Swin-B (`swin_base_patch4_window12_384.ms_in22k_ft_in1k`), fine-tuned. Patch tokens are the 12×12 Swin feature map. A gated attention-MIL head scores them. There is no self-reference residual. A second MIL head scores a square crop of side `zoom_frac` times the global view, centred on the top 8 attention patches and resized to 384. The final logit is `g * zoom + (1 - g) * global`, where `g = sigmoid(w · [peak attention, normalised entropy])`. Loss is BCE(final) + 0.5 BCE(global) + 0.5 BCE(zoom).

`v3_swin_mil` (stage B only, after the stage A choice is locked): the same Swin-B and MIL head, with the zoom branch and the gate removed.

## What stays as in v1

AdamW, head learning rate 1e-3, weight decay 0.05, cosine schedule with one warm-up epoch, at most 30 epochs, patience 6. Augmentation is unchanged: random resized crop (scale 0.6–1), horizontal flip, per-channel white-balance gain 0.8–1.2, brightness and contrast 0.75–1.25, saturation 0.7–1.3, Gaussian blur with probability 0.3. Source-and-label balanced sampling. Cached inputs are EXIF-transposed RGB images resized to 672. The backbone uses its own pretrained mean and standard deviation. Flip test-time augmentation is used for the final validation and test scores, not for checkpoint selection.

## What changes

- Checkpoint inside a run: highest unweighted validation AUROC (no flip test-time augmentation), not lowest validation loss. A later epoch replaces the checkpoint only if validation AUROC rises by more than 0.0001.
- v3 batch size is 8, because the zoom branch is a second forward. The Swin-B control below keeps batch size 16.

## Stage A (hyperparameters)

Nine runs, all `v3_swin_gate`, proxy setting (train SMART-OM train, validate SMART-OM val), seed 0. Backbone learning rate 1e-5, 2e-5 or 5e-5, crossed with zoom fraction 0.30, 0.40 or 0.50. These runs do not compute the Mendeley test and do not see cohort 2.

Selection, applied by `select_v3.py` and not by hand: among the nine, take the highest `best_val_auroc_nontta`. If several lie within 0.0001 of the leader, choose the backbone learning rate closest to 2e-5, then the zoom fraction closest to 0.40, then the smaller learning rate, then the smaller zoom fraction. The Mendeley test and cohort 2 are not inputs to this choice.

## Controls and stage B (started only after stage A is locked)

- Swin-B linear head, fine-tuned, same recipe as the published benchmark except the checkpoint metric is validation AUROC. Backbone learning rate 2e-5, batch 16. Proxy seeds 0, 1 and 2, and one full seed-0 run. This control may run beside stage A because none of its settings depend on the stage A winner.
- After the winner is locked: that configuration, proxy seeds 1 and 2; one full seed-0 run (public train, public val, internal test); `v3_swin_mil` at the chosen backbone learning rate, proxy seed 0 and full seed 0. The full seed-0 weights are the only v3 weights scored on cohort 2.
- Cohort 2 is scored once, locally, at the threshold that gives 90% sensitivity on that model's public validation set, with flip test-time augmentation. Cohort 2 is not used to train, stop, set the threshold, or pick the stage A cell.

## Already measured numbers this protocol does not replace

OralLens v1, OralLens v2, and the published Swin-B run that selected its checkpoint by validation loss stay as recorded in `results/orallens_v1` and `results/orallens_v2`. A new Swin-B number from the control above is a new run, not a revision of the published one.
