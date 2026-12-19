# 05_evaluate.py — 과적합 실험, 임계값 이동, 혼동행렬, 특성 중요도를 본다.
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, confusion_matrix, precision_score, recall_score
from common import load, make_pipeline, precision_at_k

plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

CLASSES = ["GALAXY", "QSO", "STAR"]
QSO = 1

Xt, yt = load("train")
Xv, yv = load("valid")
yt_num = yt.map({c: i for i, c in enumerate(CLASSES)})
yv_num = yv.map({c: i for i, c in enumerate(CLASSES)})

# ---------- 1. 과적합 실험: XGBoost 의 max_depth 하나만 바꾼다 ----------
depths = [1, 2, 3, 4, 6, 8, 10, 12, 15]
train_scores, valid_scores = [], []
for d in depths:
    pipe = make_pipeline(XGBClassifier(max_depth=d, random_state=42, n_jobs=-1), scale=False)
    pipe.fit(Xt, yt_num)
    train_scores.append(f1_score(yt_num, pipe.predict(Xt), average="macro"))
    valid_scores.append(f1_score(yv_num, pipe.predict(Xv), average="macro"))
    print(f"max_depth={d:2d}  Train {train_scores[-1]:.4f}  Valid {valid_scores[-1]:.4f}")

plt.figure(figsize=(7, 4))
plt.plot(depths, train_scores, "o-", label="Train")
plt.plot(depths, valid_scores, "s-", label="Valid")
plt.xlabel("max_depth (트리 깊이)")
plt.ylabel("Macro-F1")
plt.title("과적합 실험 — XGBoost 트리 깊이")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/03_overfitting.png", dpi=150)
plt.close()

# ---------- 2. 순위표 막대그래프 ----------
board = pd.read_csv("scoreboard.csv").sort_values("P@1000")
plt.figure(figsize=(7, 4))
colors = ["gray" if t == "기준선" else "steelblue" for t in board["종류"]]
plt.barh(board["모델"], board["P@1000"], color=colors)
for y, v in enumerate(board["P@1000"]):
    plt.text(v + 0.01, y, f"{v:.3f}", va="center")
plt.xlim(0, 1.12)
plt.xlabel("퀘이사 Precision@1000")
plt.title("순위표 (회색 = 기준선)")
plt.tight_layout()
plt.savefig("figures/04_scoreboard.png", dpi=150)
plt.close()

# ---------- 3. 교차 검증: 위쪽 모델들의 차이가 흔들림인지 확인 ----------
print()
print("5-겹 교차 검증 (Train, Macro-F1)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in [
    ("랜덤 포레스트", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ("XGBoost", XGBClassifier(random_state=42, n_jobs=-1)),
    ("LightGBM", LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)),
]:
    s = cross_val_score(make_pipeline(model, scale=False), Xt, yt_num, cv=cv, scoring="f1_macro")
    print(f"  {name:8s} {s.mean():.4f} +- {s.std():.4f}")

# ---------- 4. 최종 모델: 혼동행렬과 임계값 ----------
# (최종 모델 선택은 학생이 한다. 아래 한 줄만 바꾸면 된다.)
final = make_pipeline(LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1), scale=False)
final.fit(Xt, yt_num)
pred = final.predict(Xv)
qso_proba = final.predict_proba(Xv)[:, QSO]

cm = confusion_matrix(yv_num, pred)
plt.figure(figsize=(5, 4.5))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(3), CLASSES)
plt.yticks(range(3), CLASSES)
plt.xlabel("예측")
plt.ylabel("실제")
plt.title("혼동행렬 — LightGBM (Valid)")
for a in range(3):
    for b in range(3):
        plt.text(b, a, cm[a, b], ha="center", va="center",
                 color="white" if cm[a, b] > cm.max() / 2 else "black")
plt.colorbar()
plt.tight_layout()
plt.savefig("figures/05_confusion.png", dpi=150)
plt.close()
print()
print("혼동행렬 (행=실제, 열=예측, 순서 GALAXY/QSO/STAR)")
print(cm)

print()
print("임계값을 옮겼을 때 퀘이사 정밀도와 재현율")
is_qso = (yv_num == QSO)
ths, ps, rs = [], [], []
for t in np.arange(0.1, 0.95, 0.05):
    p = (qso_proba >= t)
    ths.append(t)
    ps.append(precision_score(is_qso, p, zero_division=0))
    rs.append(recall_score(is_qso, p))
    print(f"  임계값 {t:.2f}  정밀도 {ps[-1]:.4f}  재현율 {rs[-1]:.4f}")

plt.figure(figsize=(7, 4))
plt.plot(ths, ps, "o-", label="정밀도")
plt.plot(ths, rs, "s-", label="재현율")
plt.xlabel("퀘이사로 판정하는 확률 임계값")
plt.ylabel("점수")
plt.title("임계값에 따른 정밀도와 재현율")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/06_threshold.png", dpi=150)
plt.close()

# ---------- 5. 특성 중요도 ----------
imp = pd.Series(final.named_steps["model"].feature_importances_, index=Xt.columns)
print()
print("특성 중요도 (LightGBM)")
print(imp.sort_values(ascending=False).to_string())
