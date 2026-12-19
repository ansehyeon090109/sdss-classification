# 06_final_test.py — Test 를 한 번만 읽어 최종 판정을 한다.
# 이 파일이 test.csv 를 읽는 유일한 곳이다.
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from common import load, make_pipeline, precision_at_k

CLASSES = ["GALAXY", "QSO", "STAR"]
QSO = 1

Xt, yt = load("train")
Xs, ys = load("test")
yt_num = yt.map({c: i for i, c in enumerate(CLASSES)})
ys_num = ys.map({c: i for i, c in enumerate(CLASSES)})

final = make_pipeline(LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1), scale=False)
final.fit(Xt, yt_num)

pred = final.predict(Xs)
qso_proba = final.predict_proba(Xs)[:, QSO]
is_qso = (ys_num == QSO)

print("최종 모델: LightGBM")
print()
print("퀘이사(QSO)를 양성으로 본 점수")
print(f"  정밀도   {precision_score(is_qso, pred == QSO):.4f}")
print(f"  재현율   {recall_score(is_qso, pred == QSO):.4f}")
print(f"  F1      {f1_score(is_qso, pred == QSO):.4f}")
print(f"  AUC     {roc_auc_score(is_qso, qso_proba):.4f}")
print()
print(f"Macro-F1  {f1_score(ys_num, pred, average='macro'):.4f}")
print()
p1000 = precision_at_k(ys, qso_proba)
base = is_qso.mean()
print(f"1순위 지표  퀘이사 Precision@1000 = {p1000:.4f}")
print(f"  상위 1000개 중 진짜 퀘이사 {int(p1000 * 1000)}개")
print(f"  무작위로 1000개를 골랐다면 약 {int(base * 1000)}개 (무작위 대비 {p1000 / base:.2f}배)")
print()
print("혼동행렬 (행=실제, 열=예측, 순서 GALAXY/QSO/STAR)")
print(confusion_matrix(ys_num, pred))

# 같은 Test 에서 사람 규칙은 몇 개를 맞히는지 (모델과 같은 조건으로 비교)
import numpy as np
in_box = (Xs["u_g"] < 0.6) & (Xs["g_r"] < 0.5)
rule_score = np.where(in_box, -Xs["u_g"].fillna(99), -999)
rule_p = precision_at_k(ys, rule_score)
print()
print(f"같은 Test 에서 사람 규칙 P@1000 = {rule_p:.4f} ({int(rule_p * 1000)}개)")
print(f"모델이 {int(p1000 * 1000) - int(rule_p * 1000)}개 더 많이 맞혔다.")
