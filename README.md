# SDSS 천체 분류 — 사진 색깔만으로 퀘이사 골라내기

슬론 디지털 전천 탐사(SDSS DR17) 측광 데이터로 천체를 별(STAR) / 은하(GALAXY) / 퀘이사(QSO)로 분류한다.
적색편이(redshift)는 분광 관측을 해야만 알 수 있는 값이므로 특성에서 제외하고,
사진으로 잴 수 있는 밝기(u, g, r, i, z)와 색 지수만 사용한다.

- 1순위 지표: 퀘이사 Precision@1000
- 보조 지표: Macro-F1

## 데이터 준비

1. https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17 에서 zip 다운로드
2. 압축을 풀어 `data/star_classification.csv` 위치에 둔다 (100,000행 / 18열)

※ 이 저장소에는 `data/star_classification.csv` 가 이미 포함되어 있다. 위 단계는 데이터 출처 확인용이다.

## 실행 환경

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 재현 방법

```
python src/01_eda.py        # 탐색, 이상치 확인, 그래프 2개
python src/02_preprocess.py # 분할, 색 지수 생성, 전처리 파이프라인
python src/03_baseline.py   # 기준선 2개 (아무것도 안 함 / 사람 규칙)
python src/04_models.py     # 모델 4개 이상 학습 -> scoreboard.csv
python src/05_evaluate.py   # 과적합 그래프, 임계값, 특성 중요도
python src/06_final_test.py # Test 1회 평가 (최종 판정)
```

모든 난수는 `random_state=42` 로 고정되어 있어 위 순서대로 실행하면 보고서와 같은 숫자가 나온다.
