# TriLens declaration (24 Nov 2026, revised the same day before any TriLens training)

Commit 366e720 saved a free three-way softmax, `w1 * swin + w2 * anchor + w3 * zoom`, starting at (1, 0, 0). This revision replaces that formula before any TriLens training. No TriLens metric exists at the time of this revision. This file does not revise OralLens v1–v5, and it does not replace the published validation-loss Swin-B result (clinic 83/100; internal AUROC 0.964, sensitivity 91.1%, specificity 89%).

Code name: `trilens`. Class: `TriLens` in `orallens.py`. Run tag: `trilens_residual`.

## One trunk

Swin-B, `swin_base_patch4_window12_384.ms_in22k_ft_in1k`. The trunk, including its linear classifier, is initialized from the published checkpoint `/data/results/orallens_v1/swinb__full__s0/weights.pt` (lowest validation loss, full setting, seed 0).

## Three paths

1. **Swin path.** The published linear classifier on the pooled Swin representation. This is the logit that flagged 83 of 100 clinic lesions. Its coefficient in the final logit is fixed at 1. It is not inside a softmax and training cannot downweight it.
2. **Anchor path.** Gated-attention multiple-instance learning on the 12×12 Swin tokens, without a self-referential residual and without a zoom. This is the head used in `v5_swin_residual`. On the fair internal full seed-0 test that head, added to Swin-B, reached AUROC 0.9685, sensitivity 0.933, and specificity 0.882. Clinic photographs were not scored. The Mendeley figure 0.986 is not a fair score, because those starting weights had already seen part of Mendeley.
3. **Lens path.** The OralLens self-referential residual on the same tokens (each token minus a soft average of the low-suspicion patches in that photograph) centres an attention zoom. The zoom box is the version-1 geometry: side 0.40 of the view, centred on the top eight patches attended by the self-referential head, then resized to the Swin input of 384. A second multiple-instance head, also with the self-referential residual, scores that crop. That zoom logit is the second novelty term. The self-referential residual logit is the auxiliary global term. It is not a third weight on the Swin logit. The self-referential residual and the zoom failed the pre-specified retention rule (a module was kept only if removing it lowered proxy AUROC by at least 0.02) and the declared OralLens version 2 flagged 72 of 100 clinic lesions against 83 of 100 for Swin-B. They have not beaten Swin-B.

## Formula

`novelty_logit = softmax(mix)_anchor * anchor_logit + softmax(mix)_zoom * zoom_logit`

`final = swin_logit + scale * novelty_logit`

`scale` is one learned scalar, initialized at 0. `mix` is two learned scalars, initialized at 0, so the softmax starts at (0.5, 0.5). The anchor, lens, and zoom classifiers are initialized at 0, so both novelty logits are 0 at step 0. The product `scale * novelty_logit` is therefore 0, and step 0 equals the Swin logit exactly. After the published checkpoint is loaded, step 0 is the published Swin-B. The two mixture weights multiply only the anchor and zoom logits. They do not multiply the Swin term.

The inherited training loss still adds the usual auxiliary terms on the lens logit and the zoom logit when a zoom output is present. Those terms do not change the final-logit formula.

The head learning-rate group is the anchor, the lens, the zoom head, `mix`, and `scale` (learning rate `1e-3`). The original Swin classifier stays with the backbone (learning rate `1e-6`).

## Pre-specified bar

This bar is fixed before any TriLens training. It is not to be relaxed after numbers appear.

Success is judged on the fair internal full-data test only, not on the proxy. The proxy is leaked under this initialization, because the published checkpoint was trained on public data that includes part of Mendeley while the proxy test is all 323 Mendeley images. No proxy run is launched.

At the model's own 90% validation-sensitivity threshold, with flip test-time augmentation, the mean of full seeds 0, 1, and 2 must meet both of these:

- Sensitivity at least 0.97, above EfficientNetV2-S 0.956, the best sensitivity of the five fine-tuned benchmarks.
- AUROC at least 0.985, above ConvNeXt V2-B 0.975 by 0.01, and above Swin-B 0.964 by more than 0.02.

The five fine-tuned benchmarks on the internal test, full seed 0, are: Swin-B sensitivity 91.1% and AUROC 0.964; ConvNeXt V2-B 80% and 0.975; EfficientNetV2-S 95.6% and 0.936; SigLIP 2 93.3% and 0.962; DINOv2-B 82.2% and 0.958.

If either bar is missed, the result is negative. It is not called superior. The published clinic whole-photo result remains 83/100. This protocol does not score the locked 100-lesion clinic cohort and does not write a TriLens clinic sensitivity.

## Runs

Three runs, all `trilens`, setting `full`, seeds 0, 1, and 2. Checkpoint: lowest balanced validation loss. Batch size 16. Zoom fraction 0.40. Output: `/data/results/orallens_trilens`. Weights are saved so a later local clinic score is possible. That clinic score is not part of this protocol. Cohort 2 is never an input to training, early stopping, the threshold, or selection.
