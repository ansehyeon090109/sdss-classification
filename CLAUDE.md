# 프로젝트 규칙

## 목표
- 질문: 망원경 사진의 밝기(u, g, r, i, z)만 보고, 분광 관측을 할 가치가 있는 퀘이사(QSO)를 골라낼 수 있을까?
- 결정자: 망원경 관측 일정 담당자. 한정된 분광 관측 시간을 어떤 천체에 쓸지 정한다.
- 1순위 지표: 퀘이사 Precision@1000 (퀘이사 확률 상위 1000개 중 실제 퀘이사 비율)
- 보조 지표: Macro-F1

## 데이터
- data/star_classification.csv (Kaggle: fedesoriano/stellar-classification-dataset-sdss17), 100,000행
- 정답 열은 class (GALAXY / STAR / QSO)

## 절대 규칙
- data/splits/test.csv 는 내가 '최종 판정'이라고 말하기 전까지 절대 읽지 않는다.
- 다음 열은 특성으로 쓰지 않는다 (누수):
  - redshift : 분광 관측 후에만 알 수 있는 값
  - spec_obj_ID, plate, MJD, fiber_ID : 분광 관측 식별자
  - obj_ID, run_ID, rerun_ID, cam_col, field_ID : 관측 ID
  - alpha, delta : 하늘 위치 좌표
- 쓰는 특성: u, g, r, i, z + 파생 색 지수 (u-g, g-r, r-i, i-z)

## 작업 규칙
- 분할은 Train 60 / Valid 20 / Test 20, class 비율 유지(stratify).
- 전처리는 Pipeline 으로 묶고 기준값은 Train 에서만 구한다.
- random_state=42 로 고정한다.
- 모델 결과는 scoreboard.csv 에 한 줄씩 남긴다.
  (모델명, Train 점수, Valid Precision@1000, Valid Macro-F1, 정밀도, 재현율, F1, AUC)
- 코드를 실행하기 전에 무엇을 할지 3줄로 먼저 설명한다.
- 주석과 설명은 한국어로, 고등학생이 이해할 수 있게 쓴다.
- 내가 요청하지 않은 모델이나 라이브러리를 추가하지 않는다.

## 코드 스타일
- 코드는 최대한 짧고 단순하게 쓴다. 한 파일이 한 가지 일만 한다.
- 요청하지 않은 것은 넣지 않는다: 예외 처리, 입력 검증, 로깅, 설정 파일, 클래스,
  함수 쪼개기, 진행률 표시, 타입 힌트.
- 위에서 아래로 읽히는 평범한 스크립트로 쓴다. 고등학생이 한 줄씩 설명할 수 있어야 한다.
  (6차시에 교사가 코드 한 줄을 골라 설명을 요청한다.)

## 보고서에 필요한 그림 5개 (figures/ 에 저장)
1. 탐색 그래프 2개
2. 순위표 막대그래프
3. 과적합 그래프 (Train vs Valid)
4. 혼동행렬
