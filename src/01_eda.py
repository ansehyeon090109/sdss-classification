# 01_eda.py — 데이터를 훑어보고 탐색 그래프 2개를 만든다.
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("data/star_classification.csv")

print("행 / 열:", df.shape)
print()
print("class 개수")
print(df["class"].value_counts())
print()
print("class 비율")
print(df["class"].value_counts(normalize=True).round(4))
print()
print("결측값 개수:", df.isna().sum().sum())
print()
print("밝기 열의 -9999 (관측 실패값) 개수")
for c in ["u", "g", "r", "i", "z"]:
    print("  ", c, (df[c] == -9999).sum())

# -9999 는 관측 실패값이라 그래프에서는 뺀다.
ok = (df[["u", "g", "r", "i", "z"]] != -9999).all(axis=1)
d = df[ok].copy()
d["u_g"] = d["u"] - d["g"]
d["g_r"] = d["g"] - d["r"]

# 그림 1 — 클래스별 u-g 색 지수 분포
plt.figure(figsize=(7, 4))
for c in ["GALAXY", "STAR", "QSO"]:
    plt.hist(d[d["class"] == c]["u_g"], bins=80, range=(-1, 4), alpha=0.55, label=c)
plt.xlabel("u - g 색 지수")
plt.ylabel("천체 수")
plt.title("클래스별 u-g 색 지수 분포")
plt.legend()
plt.tight_layout()
plt.savefig("figures/01_ug_hist.png", dpi=150)
plt.close()

# 그림 2 — 색-색 그림
plt.figure(figsize=(6, 6))
for c in ["GALAXY", "STAR", "QSO"]:
    s = d[d["class"] == c].sample(3000, random_state=42)
    plt.scatter(s["u_g"], s["g_r"], s=4, alpha=0.3, label=c)
plt.xlim(-1, 4)
plt.ylim(-1, 3)
plt.xlabel("u - g")
plt.ylabel("g - r")
plt.title("색-색 그림 (클래스별 3000개씩)")
plt.legend(markerscale=3)
plt.tight_layout()
plt.savefig("figures/02_color_color.png", dpi=150)
plt.close()

print()
print("그래프 2개를 figures/ 에 저장했다.")
