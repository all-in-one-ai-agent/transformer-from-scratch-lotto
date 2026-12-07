# Transformer 직접 구현과 로또 번호 예측 실험

논문 **"Attention Is All You Need"**(Vaswani et al., 2017)의 encoder-decoder Transformer를 PyTorch로 직접 구현했습니다. 이 구현으로 두 가지 실험을 했습니다.

1. **구현 점검: 숫자 뒤집기.** 답이 입력에 모두 들어 있는 과제입니다. 구현이 맞으면 거의 다 맞혀야 합니다.
2. **로또 번호 예측.** 지난 10회차 당첨 번호를 source로, 다음 회차 번호 6개를 target으로 하는 "번역" 문제로 바꿨습니다. 지난 회차를 읽는 model과 가린 model을 비교해, 지난 회차에 다음 회차 정보가 있는지 확인합니다.

```
 transformer.py ──┬── train_reverse.py   숫자 뒤집기: 구현이 맞는지 확인
 (model 하나)     └── lotto.py           로또: 지난 회차를 읽는 model A vs 가린 model B
```

> **결론 먼저**
> - 숫자 뒤집기: PE가 있으면 문장의 **99.4%**를 정확히 맞혔고, PE를 빼면 **0.4%**였습니다.
> - 로또: 지난 회차를 읽는 model은 seed 6번 모두 가린 model보다 뚜렷하게 낫지 않았습니다. 평균 적중도 무작위로 고를 때의 기댓값(0.8개) 안팎이었습니다.
> - Transformer는 입력에 있는 관계를 찾아 쓰는 구조입니다. 입력에 없는 관계는 만들지 못합니다.

---

## 목차

1. [폴더와 파일](#1-폴더와-파일)
2. [설치와 실행](#2-설치와-실행)
3. [구현: 논문 식과 코드의 대응](#3-구현-논문-식과-코드의-대응)
4. [실험 1: 숫자 뒤집기로 구현 점검](#4-실험-1-숫자-뒤집기로-구현-점검)
5. [실험 2: 로또 번호 예측](#5-실험-2-로또-번호-예측)
6. [결과를 어떻게 읽나](#6-결과를-어떻게-읽나)
7. [데이터](#7-데이터)
8. [한계와 주의사항](#8-한계와-주의사항)
9. [참고 문헌](#9-참고-문헌)

---

## 1. 폴더와 파일

| 파일 | 내용 |
|---|---|
| `transformer.py` | Transformer 구현 132줄. attention, multi-head, encoder/decoder 층, PE, warmup learning rate 일정 |
| `train_reverse.py` | 실험 1. 숫자 5~10개를 거꾸로 쓰는 과제. `--no-pe`로 PE를 지운 비교 실험 |
| `lotto.py` | 실험 2. 지난 K회차를 읽고 다음 회차 번호 6개를 생성. 읽는 model과 가린 model을 차례로 학습해 비교 |
| `fetch_lotto.py` | 동행복권 회차별 당첨번호를 받아 `lotto.csv`로 저장 |
| `lotto.csv` | 실제 추첨 1~1250회 (2002-12-07 ~ 2026-11-14) |
| `run_all.sh` | 아래 실험을 모두 다시 돌려 `logs/`에 저장 |
| `logs/` | 이 README의 수치가 나온 실행 기록 8개 |

---

## 2. 설치와 실행

필요한 것: Python 3.10 이상, PyTorch 2.x. GPU는 필요 없습니다. 실행 기록은 CPU에서 PyTorch 2.15.0, Python 3.14로 만들었습니다. `requirements.txt`는 실행 기록과 같은 결과를 다시 보기 쉽도록 이 버전(2.15.0)으로 고정했습니다. 다른 PyTorch 2.x를 쓰려면 직접 설치하면 됩니다.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

실험별 실행 명령입니다. CPU에서 실험 하나에 몇 분 걸립니다.

```bash
python train_reverse.py                         # 실험 1: PE 있음
python train_reverse.py --no-pe                 # 실험 1: PE 없음
python lotto.py --csv lotto.csv --seed 0        # 실험 2: 실제 추첨 번호
python lotto.py --seed 0                        # 실험 2: 공정한 무작위 추첨 1200회 (비교용)
./run_all.sh                                    # 위 실험 전부 + seed 0, 1, 2
```

`lotto.py`의 옵션입니다.

| 옵션 | 기본값 | 뜻 |
|---|---|---|
| `--csv` | 없음 | 추첨 결과 파일. 없으면 45개 중 6개를 비복원 추출한 무작위 data를 만든다 |
| `--draws` | 1200 | 무작위 data의 회차 수 |
| `--K` | 10 | encoder가 읽는 지난 회차 수 |
| `--steps` | 3000 | 학습 step 수 |
| `--seed` | 0 | 난수 seed. model A와 B는 같은 seed로 초기화한다 |

최신 회차까지 다시 받으려면 `python fetch_lotto.py`를 실행합니다. 요청 사이에 0.5초씩 쉬므로 1~2분 걸립니다.

---

## 3. 구현: 논문 식과 코드의 대응

`transformer.py`는 논문 구조를 그대로 옮기고 크기만 줄였습니다.

| 논문 | 내용 | 코드 |
|---|---|---|
| Eq. 1, 3.2.1 | Attention(Q, K, V) = softmax(QKᵀ / √d_k) V | `attention()` |
| 3.2.2 | multi-head: d_model을 head h개로 나누고 이어 붙인 뒤 W^O | `MultiHead` |
| 3.2.3 | decoder mask: 미래 칸을 −∞로 막음 | `Transformer.decode()`의 `causal` |
| 3.1 | Add & Norm = LayerNorm(x + Dropout(Sublayer(x))) (post-norm) | `EncoderLayer`, `DecoderLayer` |
| 3.3 | 위치별 FFN = Linear → ReLU → Linear | `FFN` |
| 3.4 | embedding × √d_model | `Transformer.embed()` |
| 3.5 | sin/cos positional encoding | `positional_encoding()` |
| 5.3, Eq. 3 | Adam β₁ 0.9, β₂ 0.98, ε 1e−9, warmup 뒤 step^−0.5로 감소 | `make_optimizer()`, `noam()` |
| 5.4 | dropout, label smoothing 0.1 | `p_drop`, 학습 스크립트의 `CrossEntropyLoss(label_smoothing=0.1)` |

핵심 코드입니다. 주석은 논문 식과 절 번호입니다.

```python
def attention(Q, K, V, mask=None):
    # Eq. 1  softmax(QKᵀ / √d_k) V
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))
    if mask is not None:                       # decoder: 미래 칸을 −∞로
        scores = scores.masked_fill(mask, float('-inf'))
    alpha = torch.softmax(scores, dim=-1)      # 행마다 합 1
    return alpha @ V, alpha

# 3.1  Add & Norm = LayerNorm(x + Dropout(Sublayer(x)))
x = self.ln1(x + self.drop(self.attn(x, x, src_mask)))
return self.ln2(x + self.drop(self.ffn(x)))    # FFN도 같은 틀

# 3.4–3.5  embedding × √d_model + sin/cos PE
x = emb(tokens) * math.sqrt(self.d_model) + self.pe[: tokens.size(1)]
```

### 크기와 논문과 다른 점

| 항목 | 논문 base | 이 구현 |
|---|---|---|
| d_model | 512 | 64 |
| head 수 h | 8 | 4 (head마다 16차원) |
| d_ff | 2048 | 128 |
| 층 수 N | 6 | 2 |
| embedding 공유 | source·target·출력 층이 공유 | 공유하지 않음 |
| 추론 | beam search (beam 4) | greedy |
| parameter | 약 65M | 169,933 (실험 1), 176,881 (실험 2) |

### tensor 크기 따라가기

batch B, source 길이 n, target 길이 m일 때입니다.

```
src tokens (B, n) ─ Embedding × √d_model + PE ─→ (B, n, 64)
  Encoder 층 ×2:  self-attention  Q·K·V 모두 (B, 4, n, 16) → 점수 (B, 4, n, n) → (B, n, 64)
                  FFN             64 → 128 → 64
  memory (B, n, 64)
tgt tokens (B, m) ─ Embedding × √d_model + PE ─→ (B, m, 64)
  Decoder 층 ×2:  masked self-attention  점수 (B, 4, m, m), 위쪽 삼각형 −∞
                  cross-attention        Q는 decoder (B, 4, m, 16), K·V는 memory (B, 4, n, 16)
                  FFN                    64 → 128 → 64
  Linear ─→ (B, m, vocab)  softmax 앞 점수
```

---

## 4. 실험 1: 숫자 뒤집기로 구현 점검

### 왜 이 과제인가

결과를 해석하려면 먼저 구현이 맞아야 합니다. 숫자열을 거꾸로 쓰는 과제는 답이 입력에 모두 들어 있습니다. 구현이 맞으면 거의 다 맞혀야 하고, 못 맞히면 구현을 의심해야 합니다.

### 설정

| 항목 | 값 |
|---|---|
| 입력 | 숫자 0~9 중 5~10개를 무작위로 뽑은 열. 짧으면 PAD로 채움 |
| 정답 | 입력을 거꾸로 쓴 열 + EOS |
| vocabulary | PAD, BOS, EOS + 숫자 10개 = 13 |
| 학습 | batch 64 (매 step 새로 생성), 3,000 step, warmup 400, label smoothing 0.1 |
| 평가 | 새로 만든 500문장을 greedy로 생성해 끝까지 정확히 맞힌 문장 비율 |

### 결과

| step | PE 있음 | PE 없음 (`--no-pe`) |
|---:|---:|---:|
| 500 | 6.2% | 1.2% |
| 1,000 | 39.8% | 1.0% |
| 1,500 | 84.2% | 1.2% |
| 2,000 | 96.2% | 0.6% |
| 2,500 | 97.0% | 0.4% |
| 3,000 | **99.4%** | **0.4%** |

같은 입력 `3 9 6 4 9`를 넣었을 때의 출력입니다.

| model | 출력 |
|---|---|
| PE 있음 | `9 4 6 9 3` (정답) |
| PE 없음 | `9 9 6 4 3` (숫자 다섯 개는 모두 골랐지만 순서가 틀림) |

새 문장 500개로 출력이 어디까지 맞는지 나눠 쟀습니다(`train_reverse.py` 끝의 추가 점검). 위 표의 학습 중 평가는 정답 길이만큼의 자리만 비교하고, 이 점검은 첫 EOS까지 잘라 길이까지 비교합니다. 그래서 PE 있음의 완전 일치가 99.4%가 아니라 97.0%입니다.

| model | 길이 일치 | 숫자 구성 일치 (중복 포함) | 순서까지 완전 일치 |
|---|---:|---:|---:|
| PE 있음 | 97.6% | 97.6% | 97.0% |
| PE 없음 | 94.8% | 94.8% | **0.0%** |

PE 없는 model은 어떤 숫자가 몇 개 있는지는 거의 다 맞혔지만, 순서까지 맞힌 문장은 하나도 없었습니다. 예시의 `9 9 6 4 3`도 입력의 숫자(3, 4, 6, 9, 9)와 길이는 같고 순서만 틀렸습니다. PE를 0으로 지우면 self-attention은 token의 위치를 구분하지 못합니다. 입력 순서를 바꾸면 출력도 같은 순서로 바뀔 뿐이라서, 어떤 숫자가 있는지는 알아도 몇 번째에 있는지는 모릅니다. "거꾸로 쓰기"는 순서로 정해지는 과제라서 PE 없이는 풀 수 없습니다. 논문 3.5절에서 sin/cos PE를 embedding에 더하는 이유를 이 실험이 보여 줍니다.

> 출력은 첫 EOS에서 끊어 표시합니다. greedy 생성은 EOS 뒤에도 정해진 길이까지 token을 만들기 때문입니다.

---

## 5. 실험 2: 로또 번호 예측

### 문제를 번역 형식으로 바꾸기

실험 1에서 확인한 `Transformer` 클래스를 그대로 씁니다. 로또 예측을 source → target 번역 문제로 바꿨습니다.

```
Source (encoder 입력)  지난 10회차, 회차마다 번호 6개 + SEP = 70 token
  1회 [10 23 29 33 37 40 SEP]  2회 [9 13 21 25 32 42 SEP]  …  10회 [9 25 30 33 41 44 SEP]

Target (decoder)       다음 회차 번호 6개, 작은 수부터
  decoder 입력  [BOS  1  7 36 37 41 42]      ← 정답을 한 칸 민 것 (shifted right)
  정답 (11회)   [ 1   7 36 37 41 42 EOS]
```

- **vocabulary 49개:** 번호 1~45는 token 4~48, 그 밖에 PAD 0, BOS 1, EOS 2, SEP 3입니다.
- **Encoder**는 self-attention으로 지난 회차 번호 70개 사이의 관계를 읽습니다.
- **Decoder**는 masked self-attention으로 앞서 고른 번호를 보고, cross-attention으로 encoder 출력을 참조해 다음 번호를 고릅니다.
- **loss**는 자리마다 49개 token 중 정답에 준 확률의 cross-entropy입니다.

해당 부분 코드입니다.

```python
def example(i):                                   # i회차를 맞히는 학습 예시 하나
    src = []
    for d in draws[i - args.K:i]:                 # 지난 K = 10회차
        src += [tok(n) for n in d] + [SEP]        # 회차마다 번호 6개 + SEP
    return src, [BOS] + [tok(n) for n in draws[i]] + [EOS]

model = Transformer(V, V, d_model=64, h=4, d_ff=128, N=2, p_drop=0.1, max_len=128)
hide = lambda X: torch.full_like(X, SEP)          # model B만: 지난 회차 70칸을 모두 SEP로
logits = model(hide(X), Y[:, :-1])               # decoder 입력 = 한 칸 민 정답
loss = loss_fn(logits.reshape(-1, V), Y[:, 1:].reshape(-1))
```

### 비교 실험 설계 (ablation)

"지난 회차를 읽으면 다음 회차를 더 잘 맞히는가"는 비교로만 판단할 수 있습니다.

| model | encoder 입력 | 학습할 수 있는 것 |
|---|---|---|
| **A** 지난 회차를 읽는 model | 지난 10회차 번호 70 token | 번호의 형식 + 지난 회차와 다음 회차의 관계 (있다면) |
| **B** 지난 회차를 가린 model | 70칸을 모두 SEP로 채움 | 번호의 형식만 ("서로 다른 6개, 작은 수부터") |

두 model은 구조, 설정, seed가 모두 같습니다. 지난 회차에 다음 회차 정보가 있다면 **A의 검증 loss가 B보다 낮아야 합니다.**

### 학습과 평가 설정

| 항목 | 값 |
|---|---|
| 학습 예시 | 11~1050회를 맞히는 예시 1,040개 |
| 검증 | 가장 최근 200회차 (1051~1250회). 시간순으로 나눠 미래 정보가 학습에 섞이지 않게 함 |
| 학습 | batch 64, 3,000 step, warmup 400, dropout 0.1, label smoothing 0.1 |
| 검증 loss | label smoothing 없는 cross-entropy. 250 step마다 재고, 가장 낮은 값을 기록 |
| 적중 | greedy로 작은 번호부터 6개를 고름. 이미 고른 번호 이하는 막아 6개가 서로 다르고 오름차순이 되게 함. 정답과 겹친 개수의 평균 |
| 기준선 | 무작위로 6개를 골라도 평균 6 × 6 / 45 = **0.8개**를 맞힘. 모든 token에 같은 확률을 주면 loss = ln 49 ≈ **3.89** |
| 반복 | seed 0, 1, 2 × (실제 번호, 공정한 무작위 번호 1200회) = 6번 |

공정한 무작위 번호는 정답을 아는 대조군입니다. 이 data에는 지난 회차 정보가 없다는 것을 확실히 압니다. 실제 번호의 결과가 이 대조군과 같은 모양이면, 실제 번호에도 정보가 없다고 볼 수 있습니다.

### 결과 1: 학습 곡선 (실제 번호, seed 0)

| step | A 학습 loss | A 검증 loss | B 학습 loss | B 검증 loss |
|---:|---:|---:|---:|---:|
| 500 | 2.116 | 2.657 | 2.253 | 2.539 |
| 1,000 | 1.308 | 3.208 | 1.991 | 2.816 |
| 1,500 | 0.801 | 3.630 | 1.660 | 2.995 |
| 2,000 | 0.548 | 3.873 | 1.475 | 3.118 |
| 2,500 | 0.411 | 4.028 | 1.405 | 3.251 |
| 3,000 | 0.296 | **4.059** | 1.333 | 3.290 |

A의 학습 loss는 2.12에서 0.30까지 떨어졌지만 검증 loss는 2.66에서 4.06으로 올랐습니다. 4.06은 모든 번호에 같은 확률을 주는 model의 loss 3.89보다도 높습니다. Parameter 176,881개가 학습 예시 1,040개를 외웠을 뿐이고, 처음 보는 회차에서는 오히려 더 틀렸습니다. 검증 loss가 가장 낮은 지점은 모든 run에서 학습 초반(step 250~500)이었습니다.

B도 검증 loss가 오르지만 A보다 덜 오릅니다. B는 decoder 입력만으로 외워야 해서 외울 재료가 적기 때문입니다.

### 결과 2: seed별 비교

검증 loss는 run마다 가장 낮았던 값입니다. 차이가 0보다 크면 A가 더 나쁩니다.

| data | seed | A 검증 loss (step) | B 검증 loss (step) | 차이 A − B | A 평균 적중 |
|---|---:|---:|---:|---:|---:|
| 실제 번호 | 0 | 2.649 (250) | 2.539 (500) | **+0.110** | 0.69개 |
| 실제 번호 | 1 | 2.579 (250) | 2.578 (250) | **+0.001** | 0.79개 |
| 실제 번호 | 2 | 2.608 (250) | 2.568 (250) | **+0.040** | 0.94개 |
| 무작위 번호 | 0 | 2.559 (250) | 2.560 (250) | **−0.001** | 0.83개 |
| 무작위 번호 | 1 | 2.601 (250) | 2.573 (250) | **+0.027** | 0.90개 |
| 무작위 번호 | 2 | 2.594 (250) | 2.588 (250) | **+0.006** | 0.82개 |

- 평균 차이는 실제 번호 +0.050, 무작위 번호 +0.011입니다.
- 6번 모두 A가 B보다 뚜렷하게 낫지 않았습니다. A에 가장 유리한 값도 −0.001입니다.
- A의 평균 적중은 0.69~0.94개로 무작위 기댓값 0.8개 안팎이었습니다.

---

## 6. 결과를 어떻게 읽나

**지난 회차에는 다음 회차 정보가 없습니다.** 로또 추첨은 회차마다 새로 섞은 공에서 뽑습니다. 그래서 model이 배울 수 있는 것은 "6개가 서로 다르고 작은 수부터 나온다" 같은 형식뿐이고, 이 형식은 B도 decoder 입력만으로 배웁니다.

**지난 회차 70 token은 외울 재료만 늘립니다.** A는 70 token과 정답의 짝을 외울 수 있어서 학습 loss가 B보다 훨씬 빨리 떨어집니다. 처음 보는 회차의 70 token은 새로운 조합이라서 그 기억은 엉뚱한 번호에 높은 확률을 줍니다. 실제 번호에서 차이가 늘 0 이상이었던 이유를 이렇게 해석했습니다. 이 해석은 이 README의 판단이며, 이를 직접 측정하지는 않았습니다.

**적중 개수보다 loss로 판단합니다.** 평균 적중 0.94개(실제 번호 seed 2)는 기댓값 0.8개보다 높아 보입니다. 같은 run에서 A의 검증 loss는 B보다 0.040 나빴습니다. 적중은 200회차의 번호 6개만 보는 거친 지표이고, 검증 loss는 번호마다 매긴 확률을 모두 쓰는 지표입니다. 12개 적중 값 중 하나가 이만큼 높게 나오는 일은 우연으로도 흔합니다.

**Transformer는 입력에 있는 관계를 찾아 쓰는 구조입니다.** 실험 1에서는 답이 입력에 있어서 99.4%를 맞혔고, 실험 2에서는 입력에 정보가 없어서 아무것도 얻지 못했습니다. 두 결과 모두 같은 성질을 보여 줍니다.

---

## 7. 데이터

- **출처:** 동행복권 회차별 당첨번호 조회 페이지가 쓰는 주소입니다. `fetch_lotto.py`가 회차를 겹치게 이동하며 받습니다.
- **형식:** `회차,n1,n2,n3,n4,n5,n6,보너스,추첨일`. n1~n6은 오름차순이고, 보너스 번호는 실험에 쓰지 않았습니다.
- **범위:** 1회(2002-12-07) ~ 1250회(2026-11-14), 빠진 회차 없음.
- **무작위 대조군:** `--csv`를 주지 않으면 `random.sample(range(1, 46), 6)`으로 1200회차를 만듭니다.

---

## 8. 한계와 주의사항

- **작은 model과 짧은 학습입니다.** d_model 64, 층 2개, 3,000 step입니다. 더 큰 model은 외울 용량만 늘어 검증 loss가 더 빨리 오를 것으로 예상하지만, 실험하지는 않았습니다.
- **seed는 3개입니다.** 차이의 부호와 크기를 보기에는 충분하지만, 통계 검정은 하지 않았습니다.
- **지난 10회차만 봅니다.** `--K`로 바꿀 수 있습니다. 회차 수를 바꾼 실험은 하지 않았습니다.
- **이 코드는 번호 추천 도구가 아닙니다.** 결과가 보여 주듯 이 model의 예측은 무작위로 고르는 것과 다르지 않습니다.

---

## 9. 참고 문헌

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need.* NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
