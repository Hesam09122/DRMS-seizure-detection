"""Merge results/run_* folders (parallel runs) into results/summary.csv, per_subject/, predictions/."""
import shutil
import sys
from pathlib import Path

import pandas as pd

res = Path(sys.argv[1])
order = ["BP", "CONV+BP", "SP", "OP-fixed", "MSPE",
         "BP+align", "CONV+BP+align", "SP+align", "OP-fixed+align", "MSPE+align",
         "BP+align+pool", "CONV+BP+align+pool", "SP+align+pool",
         "BP+align+pool+ctx", "CONV+BP+align+pool+ctx", "MORSE",
         "MORSE-noctx", "MORSE-noalign", "MORSE-alignall", "MORSE-chan", "MORSE-noMTS", "MORSE-noMOP",
         "MORSE-noBP", "MORSE-MOP>MSPE", "MTS only", "MOP only", "MORSE+CONV"]
frames = []
for d in sorted(res.glob("run_*")):
    if (d / "summary.csv").exists():
        frames.append(pd.read_csv(d / "summary.csv"))
    for sub in ["per_subject", "predictions"]:
        (res / sub).mkdir(exist_ok=True)
        for f in (d / sub).glob("*"):
            shutil.copy2(f, res / sub / f.name)
summ = pd.concat(frames, ignore_index=True).drop_duplicates("config", keep="last")
summ["_o"] = summ.config.map({c: i for i, c in enumerate(order)}).fillna(99)
summ.sort_values("_o").drop(columns="_o").to_csv(res / "summary.csv", index=False)
print(summ[["config", "auroc", "auprc", "op2_evsen_pooled", "op2_fah_pooled"]].to_string())
