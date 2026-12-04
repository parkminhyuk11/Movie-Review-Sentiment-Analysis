# 구현 및 참고 내역

- 구현: 데이터 분할·어휘 구축, NB/GRU 학습·평가, 모델 저장·불러오기, 새 입력 예측.
- 추가 처리: 숫자·URL 정규화로 표기 변형을 줄였다. 정규화 문장의 중복·상충 라벨을 정리하고 GRU에서 PAD를 제외했다.
- 비교: GRU의 dropout만 0.0에서 0.3으로 변경했다. 모델·체크포인트는 검증 macro-F1으로 선택했다.

## 참고
- [NSMC 데이터](https://github.com/e9t/nsmc)
- [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)
- [scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)
- 모델 연산은 위 라이브러리를 사용했으며, 별도의 외부 프로젝트 코드를 복사하지 않았다.

## AI 활용 및 역할
ChatGPT를 실험 설계·코드 작성 및 실행, 결과 분석과 보고서 초안 작성에 활용했다. 개인 과제로 구성했으며 제출자는 박민혁이다.
