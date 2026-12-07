# SwaT-MathQA-Code

This experiment retrains SwaT Phase 2 from the completed original Phase-1
checkpoint. It does not continue from either the original Phase-2 checkpoint or
the SwaT-Code code-only adaptation.

The 24,000 answer-CE updates are deterministically balanced across three
categories:

- math: 8,000 updates from receiver-specific GSM8K training traces;
- QA: 8,000 updates from HotpotQA train and ARC-Challenge train;
- code: 8,000 updates from the leakage-screened MBPP and CodeAlpaca files used
  by SwaT-Code.

Rows are shuffled within each category. Every group of three draws contains one
example from each category, so a 24,000-step run has exact 1:1:1 exposure.

The original Phase-2 recipe's 4,096-token dense-text objective is disabled. Its
backward pass does not fit on the 24 GiB RTX 3090, and it would also introduce a
fourth training category. This experiment is therefore a controlled,
category-balanced full Phase-2 CE retrain, not a byte-for-byte rerun of the
original SwaT Phase-2 mixture.

Sequence limits are set from the audited maxima of the selected pools rather
than as a memory-reduction truncation: source context <= 3,738 tokens, target
trace <= 1,749 tokens, and combined receiver sequence <= 3,798 tokens. The
selected datasets contain no row above those bounds.

All three pairs run serially on physical GPU 0 (RTX 3090). Outputs, recipes,
logs, and status files remain separate from all previous SwaT experiments.

