import pandas as pd
from pathlib import Path
from prediction import predict_image

folder = Path("app_check")
exp = pd.read_csv(folder / "app_check_expected.csv")

rows = []
for _, r in exp.iterrows():
    res = predict_image((folder / r["file"]).read_bytes())   # raw bytes -> TensorFlow decoding
    rows.append(dict(file=r["file"], truth=r["truth"],
                     expected_prob=r["expected_prob_fake"],
                     app_prob=round(res["fake_probability"], 4),
                     expected=r["expected_pred"], app=res["prediction"].lower(),
                     verdict=res["verdict"]))

out = pd.DataFrame(rows)
out["diff"] = (out["app_prob"] - out["expected_prob"]).abs().round(4)
print(out.to_string(index=False))
print("\nMax probability difference:", out["diff"].max())