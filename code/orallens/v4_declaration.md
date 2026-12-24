# OralLens v4 declaration (23 Nov 2026, before any v4 training)

This file is the protocol for `modal_orallens.py::train_v4`. No v4 metric existed when it was written. It does not revise OralLens v1, v2, v3, or the published validation-loss Swin-B result of 83/100.

## Why this round

Version 3 selected checkpoints by validation AUROC. That rule produced a Swin-B clinic sensitivity of 68/100. The published Swin-B checkpoint, selected by lowest validation loss, remains 83/100. The version-3 attention head without zoom, also selected by validation AUROC, was 75/100. This round asks whether that same head, under the validation-loss rule that produced the stronger Swin-B count, improves public discrimination. It also trains two further seeds of the published Swin-B recipe so seed variance can be reported. Neither question uses the clinic photographs.

## Runs (public images only)

All runs use the v1 recipe: AdamW, head learning rate 1e-3, backbone learning rate 2e-5, weight decay 0.05, cosine schedule with one warm-up epoch, at most 30 epochs, patience 6, the v1 augmentation, source-and-label balanced sampling, batch size 16. Checkpoint = lowest balanced validation loss. A later epoch replaces the checkpoint only if validation loss falls by more than 0.0001. Flip test-time augmentation is used for the final validation and test scores, not for checkpoint selection.

1. `v3_swin_mil` (fine-tuned Swin-B, gated attention head, no residual, no zoom, no gate), proxy seeds 0, 1 and 2, and one full seed-0 run. The full run saves weights.
2. Fine-tuned Swin-B linear head, full setting, seeds 1 and 2, same validation-loss rule as the published seed-0 run. These two runs estimate seed variance. They do not replace seed 0, and the higher of the three clinic counts will not be reported as the model.

Cohort 2 is not uploaded. It is not used to train, stop, set a threshold, or choose which run to keep.

## What is reported after the runs finish

- Mean proxy AUROC of the three `v3_swin_mil` seeds, and the full seed-0 internal test at the 90% validation-sensitivity threshold.
- The full seed-0 weights are the only v4 weights eligible for one later local clinic scoring, at that model's own 90% public-validation threshold. The clinic count, whether higher or lower than 83/100, is reported beside the published Swin-B count. It does not overwrite it.
- Seeds 1 and 2 of Swin-B are scored locally the same way, and the three Swin-B sensitivities are summarised as a mean. The published 83/100 remains the seed-0 result.
- Per-lesion flags will be saved on that local scoring so the missing paired comparison can be computed. Attention maps will be saved on the same pass and compared with the clinician's crop. Those two analyses are not part of the Modal job, because the clinic photographs stay on this computer.

## What this round does not fix

One clinic, 100 lesions, seven carcinomas, and no unaffected mouths. Author names, ethics approval, clinic, camera, period, funding, and the code repository. Those require records this protocol does not have.
