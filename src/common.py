# common.py — 여러 스크립트가 함께 쓰는 도구들.
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

FEATURES = ["u", "g", "r", "i", "z", "u_g", "g_r", "r_i", "i_z"]

def load(name):
    d = pd.read_csv(f"data/splits/{name}.csv")
    return d[FEATURES], d["class"]

def make_pipeline(model, scale=True):
    # 결측값 채우기와 스케일링 기준값은 Train 에서만 구해진다.
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)

def precision_at_k(y_true, qso_score, k=1000):
    # 퀘이사 점수가 높은 상위 k개 중 진짜 퀘이사의 비율
    top = np.argsort(np.asarray(qso_score))[::-1][:k]
    return (np.asarray(y_true)[top] == "QSO").mean()
