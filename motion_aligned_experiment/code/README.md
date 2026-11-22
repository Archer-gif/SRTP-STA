# Motion-aligned sparse attention experiment

This directory is intentionally independent from the frozen progressive
implementation in the repository root.  It tests a block-aligned temporal
tube whose spatial center follows a locally estimated displacement while
keeping the late-stage window at approximately the same eight-tile budget as
the progressive `(2,2,2)` candidate.

The experiment has two gates:

1. `probe_real_qkv.py` runs normal full attention and compares sparse
   alternatives only at selected real Wan activations.
2. Full 50-step generation is attempted only if the online motion router is
   competitive with the frozen progressive late-stage router and the
   nine-offset oracle shows a useful attainable improvement.

Nothing in this directory imports by replacing or editing
`wan13b_progressive.py`, `saswa_progressive.py`, or `saswa_flex.py`.
