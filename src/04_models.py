# 04_models.py — 모델 5개를 학습해 순위표(scoreboard.csv)에 기록한다.
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from common import load, make_pipeline, precision_at_k

CLASSES = ["GALAXY", "QSO", "STAR"]
QSO = 1  # CLASSES 에서 퀘이사의 번호

Xt, yt = load("train")
Xv, yv = load("valid")
yt_num = yt.map({c: i for i, c in enumerate(CLASSES)})
yv_num = yv.map({c: i for i, c in enumerate(CLASSES)})

models = [
    ("로지스틱 회귀", LogisticRegression(max_iter=1000, random_state=42), True),
    ("결정 트리", DecisionTreeClassifier(random_state=42), False),
    ("랜덤 포레스트", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), False),
    ("XGBoost", XGBClassifier(random_state=42, n_jobs=-1), False),
    ("LightGBM", LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1), False),
]

rows = []
for name, model, scale in models:
    pipe = make_pipeline(model, scale=scale)
    pipe.fit(Xt, yt_num)

    pred = pipe.predict(Xv)
    qso_proba = pipe.predict_proba(Xv)[:, QSO]
    is_qso = (yv_num == QSO)

    rows.append({
        "모델": name,
        "종류": "모델",
        "내예상순위": "",
        "정밀도": round(precision_score(is_qso, pred == QSO), 4),
        "재현율": round(recall_score(is_qso, pred == QSO), 4),
        "F1": round(f1_score(is_qso, pred == QSO), 4),
        "AUC": round(roc_auc_score(is_qso, qso_proba), 4),
        "Macro_F1": round(f1_score(yv_num, pred, average="macro"), 4),
        "P@1000": round(precision_at_k(yv, qso_proba), 4),
        "Train_Macro_F1": round(f1_score(yt_num, pipe.predict(Xt), average="macro"), 4),
    })
    print(f"{name} 끝")

# 기준선은 03 에서 만든 것을 그대로 두고 모델 결과만 새로 붙인다.
baseline = pd.read_csv("scoreboard.csv")
baseline = baseline[baseline["종류"] == "기준선"]
board = pd.concat([baseline, pd.DataFrame(rows)], ignore_index=True)
board = board.sort_values("P@1000", ascending=False).reset_index(drop=True)
board.to_csv("scoreboard.csv", index=False)

print()
print(board.to_string(index=False))
