# 영화 리뷰 감성 분류 모델 비교
건양대학교 딥러닝 자연어처리 · 박민혁

한국어 영화 리뷰를 긍정·부정으로 분류했다. 단어 빈도 기반 Naive Bayes와 GRU를 비교하고, GRU의 dropout만 바꿔 성능 차이를 확인했다.

## 실행
실험 환경은 Python 3.12, CPU다. Python 3.12 환경에서 아래 명령을 실행한다.
```bash
python -m pip install -r requirements.txt
python project.py all
python project.py predict --text "배우들 연기도 좋고 재미있었다"
```
주피터에서는 `sentiment_analysis.ipynb`를 순서대로 실행하면 된다. [NSMC 원본](https://github.com/e9t/nsmc)은 자동으로 내려받는다. 다운로드가 안 되면 `ratings_train.txt`, `ratings_test.txt`를 `data/`에 넣는다. 학습 모델은 `artifacts/`에 저장한다.

## 데이터와 어휘
빈 문장·중복·상충 라벨을 정리하고 공식 train에서 학습 20,000개와 검증 3,000개를 고정 추출했다. 정제 후 공식 test 48,357개로 평가했다. 숫자·URL을 정규화하고 구두점을 분리한 뒤 공백 기준으로 토큰화했다. train에서 2회 이상 나온 토큰으로 어휘 14,046개를 만들었다. 검증 미등록어 비율은 28.52%다.

## 실험 결과
| 모델 | 검증 정확도 | 검증 macro-F1 | test 정확도 | test macro-F1 |
|---|---:|---:|---:|---:|
| A 다수 클래스 | 50.17% | 0.3341 | 49.68% | 0.3319 |
| NB | 79.70% | 0.7961 | 78.20% | 0.7814 |
| B GRU, dropout 0.0 | 75.77% | 0.7577 | 75.41% | 0.7541 |
| C GRU, dropout 0.3 | 75.90% | 0.7589 | 75.38% | 0.7536 |

검증 macro-F1이 가장 높은 NB를 선택했다. test 48,357개 중 37,815개를 맞혔다. NB는 기본 GRU보다 정확도가 2.79%p 높았고, GRU는 dropout을 바꿔도 test 성능이 좋아지지 않았다. 오답 10개에서는 붙여 쓰기와 미등록어 때문에 감성 표현을 놓친 사례를 확인했다. 오답 분석과 새 입력 5개의 결과는 `reference_results/`에 정리했다. 새 입력은 시연용으로 test 점수에서 제외했다.

## 파일
- `project.py`, `config.json`, `sentiment_analysis.ipynb`: 실행 코드와 설정
- `vocab.json`, `reference_results/`: 어휘·토큰 예시·미등록어 비율·실험표·오류 분석
- `report.pdf`, `report.md`: 4쪽 보고서와 원문
- `changes.md`: 구현·참고 자료·AI 활용 기록

재실행 결과는 `results/`에 저장한다. 이미 평가를 마친 폴더에서는 재학습하지 않고 기존 결과를 보여준다. 같은 설정으로 처음부터 재현하려면 새 폴더에 압축을 풀어 실행한다. GitHub에는 원본 데이터·모델·가상환경을 올리지 않는다.
