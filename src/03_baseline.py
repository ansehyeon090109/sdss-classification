# 03_baseline.py — 기준선 2개의 점수를 재서 scoreboard.csv 를 만든다.
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from common import load, precision_at_k

Xv, yv = load("valid")
is_qso = (yv == "QSO")

# 기준선 1 — 아무것도 안 함: 전부 가장 많은 클래스(은하)로 예측한다.
pred1 = np.array(["GALAXY"] * len(yv))
# 규칙이 없으니 순서도 없다. 무작위 순서로 상위 1000개를 고른다.
score1 = np.random.default_rng(42).random(len(yv))

# 기준선 2 — 사람 규칙 (자외선 초과)
# 퀘이사는 블랙홀 원반 때문에 자외선이 유난히 밝다 -> u-g 가 작다.
# 색-색 그림에서 퀘이사는 u-g < 0.6, g-r < 0.5 구역에 뭉쳐 있다.
# 별은 그 오른쪽 띠에 늘어서 있고, 은하는 위쪽에 퍼져 있다.
in_box = (Xv["u_g"] < 0.6) & (Xv["g_r"] < 0.5)
pred2 = np.where(in_box, "QSO", np.where(Xv["g_r"] < 0.8, "STAR", "GALAXY"))
# 규칙에는 확률이 없다. 구역 안에서 자외선이 밝은 순서를 퀘이사 점수로 쓴다.
score2 = np.where(in_box, -Xv["u_g"].fillna(99), -999)

rows = []
for name, pred, score in [("아무것도 안 함", pred1, score1), ("사람 규칙", pred2, score2)]:
    rows.append({
        "모델": name,
        "종류": "기준선",
        "내예상순위": "",
        "정밀도": round(precision_score(is_qso, pred == "QSO", zero_division=0), 4),
        "재현율": round(recall_score(is_qso, pred == "QSO"), 4),
        "F1": round(f1_score(is_qso, pred == "QSO"), 4),
        "AUC": round(roc_auc_score(is_qso, score), 4),
        "Macro_F1": round(f1_score(yv, pred, average="macro"), 4),
        "P@1000": round(precision_at_k(yv, score), 4),
        "Train_Macro_F1": "",
    })

board = pd.DataFrame(rows)
board.to_csv("scoreboard.csv", index=False)
print(board.to_string(index=False))
print()
print("정밀도·재현율·F1·AUC 는 퀘이사(QSO)를 양성으로 본 값이다.")
