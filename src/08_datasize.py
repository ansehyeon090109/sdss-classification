# 08_datasize.py — 학습 데이터를 줄이면 점수가 얼마나 떨어지는지 본다.
# 데이터가 이미 충분한지, 학습 시간이 짧은 것이 문제인지 확인하는 실험.
import time
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from common import load, make_pipeline, precision_at_k

plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

CLASSES = ["GALAXY", "QSO", "STAR"]
QSO = 1

Xt, yt = load("train")
Xv, yv = load("valid")
yt_num = yt.map({c: i for i, c in enumerate(CLASSES)})
yv_num = yv.map({c: i for i, c in enumerate(CLASSES)})

sizes = [600, 3000, 6000, 15000, 30000, 60000]
f1s, times = [], []
for n in sizes:
    Xs = Xt.iloc[:n]
    ys = yt_num.iloc[:n]
    pipe = make_pipeline(LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1), scale=False)
    t0 = time.time()
    pipe.fit(Xs, ys)
    sec = time.time() - t0

    pred = pipe.predict(Xv)
    proba = pipe.predict_proba(Xv)[:, QSO]
    f1 = f1_score(yv_num, pred, average="macro")
    f1s.append(f1)
    times.append(sec)
    print(f"학습 {n:6d}행 ({n/600:5.1f}%)  학습시간 {sec:5.2f}초  "
          f"Macro-F1 {f1:.4f}  P@1000 {precision_at_k(yv, proba):.4f}")

plt.figure(figsize=(7, 4))
plt.plot(sizes, f1s, "o-")
plt.xscale("log")
plt.xlabel("학습에 쓴 행 수 (로그 눈금)")
plt.ylabel("Valid Macro-F1")
plt.title("데이터를 늘려도 점수가 더 오르지 않는다")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/07_datasize.png", dpi=150)
plt.close()
