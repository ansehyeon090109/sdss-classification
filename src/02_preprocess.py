# 02_preprocess.py — Train / Valid / Test 로 나누고 색 지수를 만든다.
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/star_classification.csv")

# 관측 실패값 -9999 를 결측으로 바꾼다. 채우는 일은 Pipeline 이 Train 기준으로 한다.
mags = ["u", "g", "r", "i", "z"]
df[mags] = df[mags].replace(-9999, np.nan)

# 색 지수 — 거리에 상관없이 천체 고유의 색을 나타낸다.
df["u_g"] = df["u"] - df["g"]
df["g_r"] = df["g"] - df["r"]
df["r_i"] = df["r"] - df["i"]
df["i_z"] = df["i"] - df["z"]

# redshift 와 각종 ID, 좌표는 쓰지 않는다 (CLAUDE.md 참고).
features = mags + ["u_g", "g_r", "r_i", "i_z"]
# redshift 는 특성이 아니다. 07번 누수 실험에서만 쓰려고 같이 저장해 둔다.
data = df[features + ["redshift", "class"]]

# 60 / 20 / 20, class 비율 유지
train, rest = train_test_split(data, test_size=0.4, stratify=data["class"], random_state=42)
valid, test = train_test_split(rest, test_size=0.5, stratify=rest["class"], random_state=42)

train.to_csv("data/splits/train.csv", index=False)
valid.to_csv("data/splits/valid.csv", index=False)
test.to_csv("data/splits/test.csv", index=False)

for name, d in [("train", train), ("valid", valid), ("test", test)]:
    r = d["class"].value_counts(normalize=True).round(4)
    print(f"{name:6s} {len(d):6d}행   GALAXY {r['GALAXY']}  STAR {r['STAR']}  QSO {r['QSO']}")

print()
print("결측값 개수 (Train):", train[features].isna().sum().sum())
