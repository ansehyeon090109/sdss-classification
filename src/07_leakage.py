# 07_leakage.py — 어떤 열을 넣고 빼느냐에 따라 점수가 얼마나 달라지는지 본다.
# 특히 redshift(분광 후에만 알 수 있는 값)를 넣으면 누수가 얼마나 큰지 확인한다.
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from common import make_pipeline, precision_at_k

CLASSES = ["GALAXY", "QSO", "STAR"]
QSO = 1

train = pd.read_csv("data/splits/train.csv")
valid = pd.read_csv("data/splits/valid.csv")
yt = train["class"].map({c: i for i, c in enumerate(CLASSES)})
yv = valid["class"].map({c: i for i, c in enumerate(CLASSES)})

mags = ["u", "g", "r", "i", "z"]
colors = ["u_g", "g_r", "r_i", "i_z"]

sets = [
    ("지금 쓰는 특성 (밝기 + 색 지수)", mags + colors),
    ("+ redshift (누수)", mags + colors + ["redshift"]),
    ("원본 밝기만", mags),
    ("색 지수만", colors),
]

for name, cols in sets:
    pipe = make_pipeline(LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1), scale=False)
    pipe.fit(train[cols], yt)
    pred = pipe.predict(valid[cols])
    proba = pipe.predict_proba(valid[cols])[:, QSO]
    print(f"{name:28s}  Macro-F1 {f1_score(yv, pred, average='macro'):.4f}"
          f"   P@1000 {precision_at_k(valid['class'], proba):.4f}")
