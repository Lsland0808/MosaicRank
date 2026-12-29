"""One synthetic page. Only the last candidate was clicked."""
import numpy as np
import pandas as pd
from baselines.benchmark.protocol import Pages

page = Pages(pd.DataFrame(dict(qid=[0]*3, candidate_id=[11,12,13], idx=[0,1,2],
                               n=[1]*3, y=[0,0,1])))
for label, scores in [("tied", [1,1,1]), ("reranked", [0,0,1])]:
    scores = np.array(scores, dtype=float)
    print(label, "NDCG@10", round(page.ndcg(scores)[0], 6))
