"""Compare two training logs after a resume (guide C11 check): the next 10 losses within 1e-4."""
import sys

import pandas as pd

a, b = (pd.read_csv(p).set_index("step") for p in sys.argv[1:3])
k = int(sys.argv[3]) if len(sys.argv) > 3 else 10
steps = [s for s in b.index if s in a.index][-k:]
d = (a.loc[steps, "loss"] - b.loc[steps, "loss"]).abs().max()
print(f"resume check: {len(steps)} steps, max |loss diff| = {d:.2e}")
assert len(steps) >= min(k, 5) and d < 1e-4, "resumed losses differ from the uninterrupted run"
