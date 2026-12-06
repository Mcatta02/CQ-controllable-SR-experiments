#!/bin/bash
# Original-code baseline for checkpoints trained with feat_unfold=true (the 4-layer model).
# The upstream commit unfolds the encoder features in query() but builds the predictor for the un-unfolded width, so such a
# checkpoint cannot be loaded. This makes a copy of the upstream commit with that single line fixed (in_dim * 9):
#   bash tools/make_featunfold_baseline.sh      # -> third_party/CQ-controllable-SR_featunfold
set -e
cd "$(dirname "$0")/.."
SRC=third_party/CQ-controllable-SR; DST=third_party/CQ-controllable-SR_featunfold
rm -rf "$DST"; mkdir -p "$DST"
git -C "$SRC" archive 695ae3fce0db6d30a5bf8de9e5a5afc60fc5f8e1 | tar -x -C "$DST"
python3 - "$DST/models/liif_base.py" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
old = "self.predictor = make(predictor_spec, args={'in_dim': self.encoder.out_dim})"
new = "self.predictor = make(predictor_spec, args={'in_dim': self.encoder.out_dim * 9 if feat_unfold else self.encoder.out_dim})"
assert s.count(old) == 1
open(p, "w").write(s.replace(old, new))
PY
echo "created $DST"
