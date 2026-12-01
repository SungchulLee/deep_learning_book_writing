# 선형 학습 — 같은 피처, 트레인된 웨이트

<div class="leadbox" markdown>

**들어가는 이야기** — 피처는 그대로 두고 웨이트만 트레인한다

앞 쪽은 단어 빈도 벡터를 클래스마다 **평균** 내어 중심을 만들었다. 이 쪽은 **그 벡터를 그대로 쓴다.** 토큰화도, 어휘도, 차원도 바꾸지 않는다. 바꾸는 것은 하나뿐 — 평균 대신 **로스를 줄이도록 웨이트를 트레인한다.**

파라메터 수도 거의 같다. 40,000개에서 40,002개로 둘 늘 뿐이다.

그런데 웨이트가 가장 큰 단어가 통째로 바뀐다.

![두 줄로 나란히 적은 단어 열두 개씩. 왼쪽 평균 쪽은 and, is, of, great, in, as, the, his, very, a, best, love 인데 그 가운데 아홉이 뜻 없는 흔한 말이라 흐리게 적혀 있다. 오른쪽 트레인 쪽은 great, excellent, wonderful, best, love, perfect, amazing, well, beautiful, loved, highly, favorite 로 열둘이 모두 좋고 나쁨을 말하는 말이다](figures/lead_words.svg)

**왼쪽 열둘 가운데 아홉이 감성과 무관한 흔한 단어다.** `and`, `is`, `the`, `a` 따위가 위로 올라와 있다. 평균을 내면 **빈도가 높은 단어가 중심 좌표를 지배한다**. 긍정 평에도 부정 평에도 `the` 는 잔뜩 들어 있는데, 평균은 그 단어가 클래스를 가르지 못한다는 사실을 반영할 방법이 없다.

**오른쪽은 열둘이 모두 감성을 말한다.** 트레인은 그 단어가 「긍정 평에 더 많이 나오는가」를 보므로, 두 클래스에 똑같이 흔한 단어는 웨이트가 커지지 않는다.

같은 입력을 받고도 이렇게 갈린다. 정확도는 65.16%에서 **78.80%**로 오르고, **오차 감소율** — 앞 단계의 오차 가운데 이 단계가 줄인 비율 — 은 **39%**다. 3장의 MNIST 에서 같은 단계(평균 → 트레인)가 10.32%포인트를 올렸는데 여기서는 **13.64%포인트**다 — 텍스트에서 더 크게 오른다.

</div>

[1단계](01_counting.md)는 단어 빈도 벡터를 클래스마다 평균 냈다. 단어의 순서를 버리고 단어마다 나온 횟수만 남긴 이 표현을 **Bag-of-Words**(BoW)라 한다. 이 절은 **같은 벡터를 그대로 쓰되 웨이트를 트레인한다.**

바뀌는 것이 그것 하나뿐이다. 피처도 같고 파라메터 수도 사실상 같다.

| | 파라메터 | 그 값을 어떻게 정하는가 |
|---|---|---|
| [1단계 최근접 중심](01_counting.md) | 40,000 | 클래스마다 **평균**을 낸다 |
| 2단계 선형 학습 | 40,002 | 데이터에 맞추어 **트레인한다** |

둘 늘어난 것은 바이어스(bias)다. [3장 1→2단계](../ch03/mnist/01_template_learning.md)가 7,850개로 똑같았던 것과 같은 비교이며, 묻는 것도 같다. **평균 대신 트레인하면 정확도가 얼마나 오르는가.**

40,002는 코드가 **저장하는** 파라메터 수다. 모델은 `nn.Linear(20000, 2)` 라 출력이 둘이고, 출력마다 웨이트 20,000개와 바이어스 하나를 가진다 — $W$ 는 $2 \times 20{,}000$, $\mathbf{b}$ 는 2다. 입력 $\mathbf{x}$ 는 20,000차원이고, 40,000은 그 길이가 아니라 출력이 둘이라서 나온 수다.

이진 분류에는 출력 하나면 충분하다. 클래스가 둘인 소프트맥스는 두 로짓의 **차이**만 보기 때문이다.

$$
p(\text{좋게 봄} \mid \mathbf{x}) \;=\; \sigma\bigl((\mathbf{w}_1 - \mathbf{w}_0)^{\top}\mathbf{x} + (b_1 - b_0)\bigr)
$$

$\mathbf{a} = \mathbf{w}_1 - \mathbf{w}_0$, $b = b_1 - b_0$ 로 두면 출력 하나에 시그모이드를 건 $\sigma(\mathbf{a}^{\top}\mathbf{x} + b)$ 와 같은 판정이고, 그 모델의 파라메터는 $20{,}000 + 1 = 20{,}001$ 개다. 그러니 40,002개 가운데 **판정을 실제로 정하는 자유도는 20,001개**다 — 소프트맥스는 모든 로짓에 같은 수를 더해도 출력이 같으므로 나머지 20,001개는 중복이다. 1단계도 마찬가지로 중심 둘을 저장하지만, 가까운 쪽을 고르는 규칙을 풀어 쓰면 웨이트가 $\mathbf{c}_{\text{pos}} - \mathbf{c}_{\text{neg}}$, 바이어스가 $-\tfrac{1}{2}\bigl(\lVert\mathbf{c}_{\text{pos}}\rVert^2 - \lVert\mathbf{c}_{\text{neg}}\rVert^2\bigr)$ 인 선형 분류기다. 다만 그 바이어스는 두 중심에서 따라 나오므로 따로 고를 수 없다.

두 모델에는 이름이 따로 있다. 출력 하나에 시그모이드를 걸어 「1일 확률」 하나를 내는 것이 **로지스틱 회귀**(logistic regression)이고, 3장처럼 출력 $K$ 개에 소프트맥스를 걸어 $K$ 개 클래스의 확률을 내는 것이 **소프트맥스 회귀**(softmax regression)다 — [3장의 소프트맥스 쪽](../ch03/linear_softmax/02_softmax.md)이 그것을 로지스틱 회귀를 여러 클래스로 넓힌 것으로 세웠다. 0~9 를 분류하는 MNIST 는 소프트맥스 회귀, 0/1 을 분류하는 IMDB 는 로지스틱 회귀가 자연스러운 형태이고, 클래스가 둘이면 둘은 같은 판정 함수 집합을 나타낸다.

그래도 출력을 둘 두는 것은 **3장과 같은 구성을 장 내내 쓰기 위해서**다. 3장이 `nn.Linear(784, 10)` 에 `CrossEntropyLoss` 를 걸고 `argmax` 로 판정했듯, 이 장의 모든 단계가 클래스 수만 2로 바꾼 같은 출력 레이어를 쓴다. 출력 레이어가 단계마다 같아야 사다리를 오르며 바꾼 요인 하나에 정확도 차이를 귀속시킬 수 있다.

트레인이 줄이는 것은 트레인 집합 $N$ 편에 대한 평균 **크로스 엔트로피 로스**다.

$$
\mathcal{L}(W, \mathbf{b}) \;=\; -\frac{1}{N}\sum_{n=1}^{N} \log \operatorname{softmax}\bigl(W\mathbf{x}_n + \mathbf{b}\bigr)_{y_n}
$$

이 로스는 $W, \mathbf{b}$ 에 대해 **볼록**(convex)하다 — 국소 최소점이 곧 전역 최소점이다. 그래서 시드가 바꾸는 것은 초기값과 미니배치 순서뿐이고, 같은 에포크 수에서 결과가 크게 갈리지 않는다(아래 출력의 스프레드 0.23). 옵티마이저는 Adam, 정칙화(웨이트 감쇠 따위)는 쓰지 않는다. 그리고 5 에포크는 이 로스를 최소화하기에 모자라다 — 아래 3절의 경고 상자가 그 이야기다.

---

## 1. 코드

```python
"""2단계: 같은 단어 빈도 벡터에 웨이트를 트레인한다.

1단계와 피처가 같고 파라메터 수도 사실상 같다(40,000 대 40,002 — 바이어스 둘).
다른 것은 그 수를 평균으로 정하느냐 데이터에 맞추어 트레인하느냐뿐이다.
3장 1→2단계와 같은 실험이며, 데이터 전처리 부분은 1단계와 같다.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path("./data/aclImdb")   # 내려받아 압축을 푼 경로
VOCAB_SIZE = 20000

# =============================================================================
# 데이터: 영화평을 읽어 토큰 리스트로 바꾼다
# =============================================================================
TOKEN = re.compile(r"[a-z']+")          # 소문자 단어만. 숫자와 문장부호는 버린다

def tokenize(text):
    # HTML 줄바꿈이 원문에 그대로 남아 있다
    return TOKEN.findall(text.replace("<br />", " ").lower())

def load(split):
    """(토큰 리스트들, 라벨)을 돌려준다. 1 = 긍정, 0 = 부정."""
    docs, labels = [], []
    for label, name in ((1, "pos"), (0, "neg")):
        for f in sorted((ROOT/split/name).glob("*.txt")):
            docs.append(tokenize(f.read_text(encoding="utf-8")))
            labels.append(label)
    return docs, np.array(labels)

train_docs, train_y = load("train")
test_docs,  test_y  = load("test")
print(f"데이터 트레인 {len(train_docs):,}편  시험 {len(test_docs):,}편")
print(f"평 하나의 단어 수: 중앙값 {int(np.median([len(d) for d in train_docs]))}  "
      f"가장 짧은 것 {min(len(d) for d in train_docs)}  가장 긴 것 {max(len(d) for d in train_docs)}")

# =============================================================================
# 어휘: 빈도가 높은 단어 VOCAB_SIZE개만 남긴다
# =============================================================================
counts = Counter(w for d in train_docs for w in d)
vocab = [w for w, _ in counts.most_common(VOCAB_SIZE)]
index = {w: i for i, w in enumerate(vocab)}
print(f"단어 {len(counts):,}가지 가운데 {VOCAB_SIZE:,}개를 쓴다")


def to_counts(docs):
    """평 하나를 단어 빈도 벡터로. (문서 수, VOCAB_SIZE)"""
    X = np.zeros((len(docs), VOCAB_SIZE), dtype=np.float32)
    for r, d in enumerate(docs):
        for w in d:
            j = index.get(w)
            if j is not None:
                X[r, j] += 1
    return X

Xtr, Xte = to_counts(train_docs), to_counts(test_docs)

# 평마다 길이가 다르므로 어휘 밖 단어를 걸러 낸 뒤 남은 단어 수로 나눈다(상대 빈도).
# 3장에서는 이미지 크기가 모두 같아 이 정규화가 필요 없었다 — 텍스트의 첫 번째 차이다
def normalize(X):
    n = X.sum(1, keepdims=True)
    return X / np.maximum(n, 1)

Xtr_n, Xte_n = normalize(Xtr), normalize(Xte)

# =============================================================================
# 2단계: 웨이트를 트레인한다
# =============================================================================
device = torch.device("cpu")          # 선형 모델 하나라 CPU로 넉넉하다
EPOCHS, BATCH, LR = 5, 100, 1e-3      # 3장과 같은 규약

Xtr_t = torch.from_numpy(Xtr_n); ytr_t = torch.from_numpy(train_y).long()
Xte_t = torch.from_numpy(Xte_n); yte_t = torch.from_numpy(test_y).long()


def run(seed):
    torch.manual_seed(seed)
    model = nn.Linear(VOCAB_SIZE, 2)          # 클래스가 둘이다
    opt = optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=BATCH,
                        shuffle=True, generator=g)
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        acc = 100.0*(model(Xte_t).argmax(1) == yte_t).float().mean().item()
    return acc, sum(p.numel() for p in model.parameters()), model


# 시드 다섯 개로 재어 스프레드를 함께 적는다 (4.1절 규율)
accs = []
for s in range(5):
    acc, n_par, model = run(s)
    accs.append(acc)
    print(f"  시드 {s}  {acc:.2f}%", flush=True)

print(f"\n2단계 선형 학습  평균 {sum(accs)/len(accs):.2f}%  스프레드 {max(accs)-min(accs):.2f} "
      f"({min(accs):.2f}~{max(accs):.2f})  파라메터 {n_par:,}")

# 트레인된 웨이트가 어떤 단어를 강조하는가. 긍정 쪽 웨이트에서 부정 쪽을 뺀다(a = w1 - w0)
W = model.weight.detach().numpy()
score = W[1] - W[0]
print("\n트레인이 고른 좋은 쪽 단어:", ", ".join(vocab[i] for i in np.argsort(score)[-12:][::-1]))
print("트레인이 고른 나쁜 쪽 단어:", ", ".join(vocab[i] for i in np.argsort(score)[:12]))
```

**출력:**

```
데이터 트레인 25,000편  시험 25,000편
평 하나의 단어 수: 중앙값 173  가장 짧은 것 10  가장 긴 것 2462
단어 85,680가지 가운데 20,000개를 쓴다
  시드 0  78.69%
  시드 1  78.85%
  시드 2  78.76%
  시드 3  78.92%
  시드 4  78.79%

2단계 선형 학습  평균 78.80%  스프레드 0.23 (78.69~78.92)  파라메터 40,002

트레인이 고른 좋은 쪽 단어: great, excellent, wonderful, best, love, perfect, amazing, well, beautiful, loved, highly, favorite
트레인이 고른 나쁜 쪽 단어: worst, bad, awful, waste, no, poor, worse, boring, nothing, terrible, even, money
```

---

## 2. 65.16% → 78.80%

**13.64%포인트가 오른다.** 피처는 전혀 바꾸지 않았다.

| | 정확도 | 오차 | 오차 감소율 |
|---|---|---|---|
| [1단계 최근접 중심](01_counting.md) | 65.16% | 34.84% | — |
| 2단계 선형 학습 | **78.80%** | 21.20% | **39%** |

시드 다섯 개의 스프레드가 0.23이므로([4.1절](../ch04/01_two_ladders.md)의 규율) 13.64%포인트는 스프레드의 쉰 배가 넘는다. 의심할 여지가 없는 차이다. 오차 감소율은 $(34.84 - 21.20)/34.84 \approx 39\%$ 다.

3장에서 같은 단계가 10.32%포인트를 올렸다. **텍스트에서 더 크게 오른다.**

---

## 3. 웨이트가 큰 단어가 무엇을 학습했는지 말해 준다

이 절의 요점은 정확도가 아니라 아래 두 줄이다. 트레인 쪽은 판정을 정하는 웨이트 차 $\mathbf{a} = \mathbf{w}_1 - \mathbf{w}_0$ 가 가장 큰 열두 단어다(코드의 `score`).

| | 위쪽 단어 열둘 |
|---|---|
| [1단계 평균](01_counting.md) | **and, is, of,** great, **in, as, the, his,** very, **a,** best, love |
| 2단계 트레인 | great, excellent, wonderful, best, love, perfect, amazing, well, beautiful, loved, highly, favorite |

**굵게 칠한 것이 사라졌다.** 평균이 위로 올린 `and`, `is`, `of`, `the`, `a` 가 트레인 쪽에서는 하나도 남지 않는다. 열둘이 전부 감성을 담은 단어다. 나쁜 쪽도 마찬가지다 — `this`, `was`, `to`, `i`, `have`가 빠지고 `awful`, `waste`, `poor`, `boring`, `terrible`이 들어온다.

까닭은 그래디언트에서 보인다. 로지스틱 회귀 형태로 적으면 $\mathbf{a}$ 의 $j$ 번째 성분에 대한 그래디언트는

$$
\frac{\partial \mathcal{L}}{\partial a_j} \;=\; \frac{1}{N}\sum_{n} x_{nj}\,\bigl(p_n - y_n\bigr)
$$

이다. $p_n$ 은 모델이 낸 긍정 확률, $p_n - y_n$ 은 그 평의 잔차다. `the` 처럼 긍정 평과 부정 평에 비슷한 비율로 나오는 단어는 잔차가 양인 평과 음인 평에서 거의 같은 $x_{nj}$ 로 곱해져 합이 상쇄되므로 $a_j$ 가 크게 움직이지 않는다. `excellent` 처럼 한 클래스에 몰린 단어는 상쇄되지 않아 $a_j$ 가 커진다. 평균은 단어마다의 빈도를 그대로 중심 좌표로 쓸 뿐이라, 자주 나오는 단어가 판정을 좌우하는 것을 막을 방법이 없었다.

!!! warning "13.64%포인트를 「트레인한 덕」으로만 읽으면 안 된다"
    흔한 단어의 영향을 낮추는 일은 **트레인 없이도** 할 수 있다. [1단계 쪽의 연습문제 2](01_counting.md)가 같은 피처에 TF-IDF 가중치를 곱하고 — 많은 평에 나오는 단어일수록 낮은 가중치를 주는 역문서 빈도(IDF) 가중이며, 라벨을 쓰지 않는다 — 최근접 중심을 그대로 걸어 **84.04%**를 얻는다. 이 쪽의 78.80%보다 높다.

    그러니 이 단계의 개선을 「트레인」 자체의 공으로만 읽을 수 없다. 핵심은 **단어마다 웨이트를 달리 주는 일**이다. 트레인이 다른 점은 그 웨이트를 손으로 정한 식이 아니라 라벨에 맞춰 정한다는 것이고, 그 최적화는 5 에포크로는 수렴하지 않는다 — [장 개요](index.md)가 적은 대로 이 모델은 30 에포크까지 계속 올라 83.53%에 닿는다. 한 가지 설명은 스텝 수다. Adam 은 스텝마다 웨이트 성분을 대략 러닝레이트($10^{-3}$) 크기만큼만 움직이므로, 5 에포크(25,000편 ÷ 배치 100 × 5 = 1,250 스텝) 동안 웨이트 하나가 움직일 수 있는 거리는 1 남짓이다. 입력이 상대 빈도라 성분의 합이 1이므로 로짓 차도 그 정도에 머문다. 다만 이것이 정확도를 얼마나 제한하는지는 이 쪽이 재지 않았다.

!!! note "3장에서도 같은 일이 있었다"
    [3장 2단계](../ch03/linear_softmax/06_implementation.md)에서 트레인된 웨이트에 **음수**가 섞여 있는 것을 보았다. 클래스 평균은 "3은 이렇게 생겼다"만 담을 수 있는데 트레인된 웨이트는 **"이 픽셀이 켜져 있으면 3이 아니다"**를 담는다 — 다른 클래스와 **판별**하는 정보다.

    여기서도 같다. 평균은 "긍정 평에는 이런 단어가 있다"만 담고, 트레인된 웨이트는 **"이 단어는 두 클래스에 다 있으니 판정에 쓰지 마라"**를 담는다. 평균은 각 클래스를 따로 요약하는 **생성적** 요약이고, 트레인은 두 클래스의 차이만 맞추는 **판별적** 모델이다.

---

## 4. 이 모델의 한계

78.80%는 우연 수준(50%)보다 28.80%포인트 높다. 그런데 이 모델은 아직 **순서를 전혀 모른다.**

"좋지 않다"와 "않다 좋지"가 같은 벡터이고, 더 나쁘게는 **"훌륭하다고 말하고 싶지만 지루했다"와 "지루하다고 말하고 싶지만 훌륭했다"가 같은 벡터다.** 두 평의 판정은 반대인데 BoW 벡터가 같다. 단어 쌍(bigram) 같은 n-gram 피처를 넣으면 「않다 좋지」처럼 가까운 순서는 일부 잡지만, 어휘가 크게 늘고 먼 거리의 관계는 여전히 못 잡는다.

단어 빈도만 쓰는 한 이 한계를 넘을 수 없다. 다음 단계가 먼저 단어의 **표현**을 임베딩으로 바꾸고, 그다음 4단계 LSTM이 순서를 읽는다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
1단계와 2단계의 파라메터 수가 40,000과 40,002로 거의 같다. 그런데 둘은 정말 같은 것을 담고 있는가?

</div>

??? success "풀이"
    **아니다. 담을 수 있는 것의 범위가 다르다.**

    1단계의 40,000개는 **두 중심의 좌표**다. 모두 0 이상이다. 단어를 세어 평균을 냈으므로 음수가 나올 수 없다.

    2단계의 40,002개는 크로스 엔트로피 로스를 줄이도록 **하나하나 따로** 조정된다.

    다만 차이를 「2단계는 음수 웨이트를 쓸 수 있다」로 적으면 틀린다. 1단계도 풀어 쓰면 선형 분류기다 — 두 거리의 차를 전개하면 웨이트가 $\mathbf{c}_{\text{pos}} - \mathbf{c}_{\text{neg}}$ 인 선형 점수가 되고, 그 웨이트에는 음수도 있다. 진짜 차이는 **고를 수 있느냐**다. 1단계의 웨이트는 두 클래스 평균의 차로 정해져 버리고, 2단계는 같은 형태의 웨이트를 로스에 맞춰 자유롭게 고른다.

    파라메터 수는 같지만 1단계가 가질 수 있는 웨이트는 그 공간의 **한 점**뿐이다. 이것이 두 단계의 차이를 설명하는 한 가지 까닭이며, [3장 2단계](../ch03/linear_softmax/06_implementation.md)가 같은 이야기를 그림으로 보인다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span>
본문은 "훌륭하다고 말하고 싶지만 지루했다"와 그 반대가 같은 벡터가 된다고 했다. 정말 같은가? 같다면 그것이 실제 데이터에서 얼마나 문제가 되는가?

</div>

??? success "풀이"
    **BoW 로는 정말 같다.** 두 문장에 나오는 단어가 같고 횟수도 같으므로 빈도 벡터의 성분이 하나도 다르지 않다.

    그러므로 이 모델은 둘을 **원리적으로** 구별할 수 없다. 더 오래 트레인하거나 단어를 더 많이 넣어도 안 된다. 두 입력이 같은 벡터이면 같은 출력이 나온다.

    다만 평 전체가 그렇게 겹치는 일은 실제로는 없다. 트레인과 시험 5만 편의 빈도 벡터를 비교하면 서로 다른 것이 49,576가지이고, **빈도 벡터가 같은데 라벨이 다른 쌍은 하나도 없다** — 같은 벡터는 모두 같은 평이 두 번 실린 중복이다(이 계산의 코드는 쪽에 싣지 않았다). 평 하나가 수백 단어이니 우연히 같아지기 어렵다.

    손해는 평 전체가 아니라 **문장 안에서** 난다. "재미없지 않다"와 "재미없다"는 단어 하나 차이이고, 빈도 벡터는 그 `않다` 가 무엇을 부정하는지 — 부정의 **범위**(scope)를 — 나타내지 못한다. 그런 자리가 얼마나 되는지는 연습문제 3이 거칠게 잰다.

    4단계 LSTM이 이 자리를 다룬다. 다만 미리 짚어 두면, 순서를 읽을 수 있다고 해서 반드시 정확도가 오르는 것은 아니다. **데이터에 그 능력이 필요한 사례가 얼마나 있는지**와 **그 모델이 안정적으로 트레인되는지**가 함께 정한다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff hard" title="어려움"></span>
본문은 "단어 빈도만 쓰는 한 이 한계를 넘을 수 없다"고 말한다. 그 한계가 얼마나 많은 평에 걸리는지 재어라.

1절 출력의 긍정 쪽 단어 열두 개와 부정 쪽 단어 열두 개를 집합으로 두고(1절 프로그램의 `test_docs`, `test_y` 를 그대로 쓴다), 시험 평 25,000편을 넷으로 나누어라 — **양쪽이 함께 있는 평**, 좋은 쪽만, 나쁜 쪽만, 어느 쪽도 없음. 그리고 한쪽만 있는 평에서 그 신호가 정답과 맞는 비율도 계산하라.

</div>

??? success "풀이"
    ```python
    POS = {"great","excellent","wonderful","best","love","perfect",
           "amazing","well","beautiful","loved","highly","favorite"}
    NEG = {"worst","bad","awful","waste","no","poor",
           "worse","boring","nothing","terrible","even","money"}

    both = onlyp = onlyn = neither = agree = 0
    for d, y in zip(test_docs, test_y):
        w = set(d)
        p, q = bool(w & POS), bool(w & NEG)
        if p and q:   both += 1
        elif p:       onlyp += 1; agree += (y == 1)
        elif q:       onlyn += 1; agree += (y == 0)
        else:         neither += 1

    n = len(test_docs)
    print(f"시험 평 {n:,}편")
    print(f"  양쪽 단어가 함께 있는 평 : {both:6,}  {100 * both / n:5.1f}%")
    print(f"  좋은 쪽만               : {onlyp:6,}  {100 * onlyp / n:5.1f}%")
    print(f"  나쁜 쪽만               : {onlyn:6,}  {100 * onlyn / n:5.1f}%")
    print(f"  어느 쪽도 없음          : {neither:6,}  {100 * neither / n:5.1f}%")
    print(f"\n한쪽만 있는 {onlyp + onlyn:,}편에서 그 신호가 정답과 맞는 비율: {100 * agree / (onlyp + onlyn):.1f}%")
    ```

    ```
    시험 평 25,000편
      양쪽 단어가 함께 있는 평 : 12,080   48.3%
      좋은 쪽만               :  5,286   21.1%
      나쁜 쪽만               :  5,692   22.8%
      어느 쪽도 없음          :  1,942    7.8%

    한쪽만 있는 10,978편에서 그 신호가 정답과 맞는 비율: 82.2%
    ```

    **좋은 쪽 단어와 나쁜 쪽 단어가 한 평에 함께 나오는 일이 48.3%다.** 상반된 단어가 섞이는 것이 예외가 아니라 절반이라는 뜻이다. 다만 이 48.3%를 「순서를 알아야만 풀리는 평의 비율」이나 「모델이 틀리는 비율」로 읽으면 안 된다.

    증거가 엇갈리지 않는 43.9%(21.1 + 22.8)에서도 그 신호가 맞는 비율은 82.2%다. 곧 가장 강한 신호만 골라 엇갈림이 없는 평에만 써도 열에 둘 가까이 틀린다. `well`, `no`, `even`, `money` 처럼 감성과 직접 관계없이 한 클래스에 조금 더 자주 나오는 단어도 목록에 들어 있기 때문이다.

    이 두 수가 모델의 78.80%를 설명해 주지도 않는다. 모델은 이 스물넷 밖의 단어도 쓰고, 단어마다 웨이트와 상대 빈도의 곱을 합한다.

    **그리고 개선의 여지가 어디에 있는지도 말해 준다.** 양쪽 단어가 함께 있는 12,080편이 곧 **순서와 부정(否定)이 도움이 될 수 있는 사례**다. `but` 이 어디에 놓였는지, `not` 이 무엇을 부정하는지를 읽을 수 있다면 이 절반에서 정확도를 올릴 여지가 있다. [4단계 LSTM](04_lstm.md)이 그것을 하러 가는데, 실제로 어떻게 되는지는 그 쪽이 보인다.

    !!! note "이 계산은 모델이 아니라 거친 진단이다"
        위에서 쓴 것은 웨이트가 가장 큰 단어 **스물넷**뿐이고, 실제 모델은 40,002개의 파라메터를 모두 써서 판정한다. 그래서 82.2%는 모델의 정확도가 아니며(모델은 78.80%다), 48.3%도 모델이 실제로 틀리는 평의 비율이 아니다.

        이 계산이 말해 주는 것은 **엇갈리는 증거가 드문 일이 아니라는 것**뿐이다. 모델이 그 엇갈림을 실제로 어떻게 푸는지는 웨이트 전체를 보아야 한다.

