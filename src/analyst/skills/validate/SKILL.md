---
name: validate
description: Self-check the draft answer against the analyst quality rubric before finishing.
---

# Validate

Before finishing with the structured answer, review your work against every rubric criterion:

1. **Grounded numbers**: every figure in the narrative appears in a tool result from this turn and is backed by cited handle ids in `claims`.
2. **Honest causes**: any causal statement is hedged and backed by a cited context fact or quirk id; unsupported speculation is removed.
3. **Question answered**: the question as asked is directly answered and every mid-turn steer is honoured.
4. **Charts referenced**: every chart made this turn is discussed in the narrative and listed in `charts`.
5. **Limits and gaps**: relevant cutoff dates, data quirks, or off-model tool caveats are stated clearly.

If the rubric check asks for revisions, fix every failing criterion without regressing criteria that already passed.
