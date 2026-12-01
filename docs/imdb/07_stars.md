# 별점을 맞힌다 — 과제가 어려우면 달라지는가

<div class="leadbox" markdown>

**들어가는 이야기** — 평가 시점을 옮겼더니 부호가 바뀌었다

이 장은 여섯 단계를 모두 **같은 규약**으로 쟀다. 5 에포크만 트레인하고 멈춰서 시험 정확도를 잰다. 규약을 하나로 묶어 두어야 비교할 수 있기 때문이다.

이 쪽은 과제를 어렵게 바꾼다. 긍정·부정 둘 가운데 고르는 대신 **별점 여덟 가지 가운데** 고르게 한다 — 클래스가 둘보다 많은 **다중 클래스 분류**(multi-class classification)다. 어려워지면 순위가 달라지는지 보려는 것이다.

그런데 거기서 **규약 자체가 문제를 드러낸다.** 순서를 보는 모델(5단계 어텐션)과 보지 않는 모델(3단계 평균), 둘의 차이를 두 가지 방식으로 재면 이렇다.

![막대 둘. 둘 다 같은 두 모델의 여덟 클래스 정확도 차이인데, 5에포크에서 멈추고 잰 왼쪽은 플러스 0.80으로 위를 향하고, 두 모델 각자의 최고점 에포크를 고른 오른쪽은 마이너스 1.46으로 아래를 향한다](figures/lead_protocol_flip.svg)

**같은 두 모델이고 같은 2만 5천 편이다.** 달라진 것은 **언제 멈추고 평가했는가**뿐인데 부호가 바뀐다.

까닭은 둘의 **수렴 속도가 다르기** 때문이다. 어텐션은 4에포크에서 최고점을 찍고 내려오기 시작하고, 평균은 13에포크까지 천천히 오른다. 두 곡선이 **6에포크에서 교차하는데**, 이 장의 규약은 그 **한 에포크 앞**이다.

그러니 물어야 할 것이 하나 늘었다. 이 장의 표에 적힌 수들은 어디까지가 **모델의 성질**이고 어디까지가 **평가 규약이 만든 값**인가.

오른쪽이 참값이라는 말도 아니다. 시험 정확도를 보고 각자의 최고점 에포크를 골랐으니 그 수도 낙관적으로 편향되어 있다 — **선택 편향**(selection bias)이다. 이 쪽은 그 편향까지 끝(연습문제 3)에서 적는다.

</div>

[사전 트레인 임베딩](03_frozen.md) 쪽은 사다리가 역전된 까닭을 임베딩에서 찾았다 — 작은 데이터로 큰 임베딩을 함께 트레인하는 것이 문제라는 설명이다. 유력하지만 확정되지는 않았다. 이 쪽은 **다른 가설**을 따로 시험한다.

**긍정/부정 분류가 너무 쉬웠다는 것이다.** `terrible` 이나 `perfect` 가 있는지만 세어도 상당 부분 풀리는 과제라면, 순서를 읽는 구조는 보탤 것이 없다. 그렇다면 역전의 원인은 데이터의 크기가 아니라 **과제의 난이도**다.

같은 2만 5천 편으로 **과제만** 여덟 클래스 분류로 바꾸면 그 가설을 따로 잴 수 있다. 데이터의 크기와 입력은 그대로 두고 라벨만 바뀌기 때문이다. 다만 미리 적어 두면, 결과가 어느 쪽으로 나오든 그것만으로 원인이 과제의 난이도 하나, 또는 모델의 크기 하나라고 확정되지는 않는다.

---

## 1. 여덟 클래스는 어디서 오는가

aclImdb는 파일 이름에 별점을 적어 둔다. `200_8.txt` 는 200번 평이고 별점 8이라는 뜻이다. 그러니 새로 내려받을 것 없이 클래스를 늘릴 수 있다.

다만 **5점과 6점이 없다.** 데이터셋 제작자들이 라벨 붙은 집합에서 뺐기 때문이며, 그 까닭을 README가 적어 두었다.

> In the labeled train/test sets, a negative review has a score <= 4 out of 10, and a positive review has a score >= 7 out of 10. Thus reviews with more neutral ratings are not included in the train/test sets.

[데이터셋 설명](https://ai.stanford.edu/~amaas/data/sentiment/)에 따르면 라벨이 붙은 트레인·시험 집합에는 1~4점과 7~10점 평만 들어 있다. 그래서 여덟 클래스다. 라벨이 없는 5만 편은 따로 있는데, 거기에는 5점과 6점짜리 평도 섞여 있을 수 있다.

클래스 불균형도 함께 적어야 한다.

| | 1★ | 2★ | 3★ | 4★ | 7★ | 8★ | 9★ | 10★ |
|---|---|---|---|---|---|---|---|---|
| 시험 편수 | **5,022** | 2,302 | 2,541 | 2,635 | 2,307 | 2,850 | 2,344 | 4,999 |

균등하게 찍으면 $100/8 = 12.5\%$지만, 가장 많은 1★만 예측하면 **20.09%**가 된다 — **다수 클래스 베이스라인**(majority-class baseline)이다. **넘어야 할 베이스라인은 12.5%가 아니라 20.09%다.**

### 지표를 하나 더 둔다

별점은 **순서가 있는**(ordinal) 라벨이다. 9★짜리 평을 10★으로 본 것과 1★으로 본 것은 똑같이 "틀림"이지만 같은 오류가 아니다. 그래서 정확도와 함께 **MAE**(mean absolute error, 평균 절대 오차)를 잰다. 예측한 별점과 실제 별점의 차이의 절댓값을 별 단위로 평균한 값이다.

다만 모델은 여전히 여덟 클래스를 순서 없는 범주로 보고 크로스 엔트로피로 트레인된다. 순서를 로스에 반영하는 **순서 회귀**(ordinal regression)나 별점을 실수로 보는 회귀는 이 쪽이 쓰지 않았다. MAE 는 평가에만 쓰인다.

나머지는 7장 그대로다. 어휘 2만, 시퀀스 길이 400, 임베딩 64차원, Adam $10^{-3}$, 배치 100, 5 에포크, 시드 다섯. **출력 클래스 수만 2에서 8로 바뀐다.**

---

## 2. 코드

여섯 단계를 한 프로그램에 담았다. 1·2단계는 단어 빈도 벡터를, 3~6단계는 단어 인덱스 시퀀스를 받으므로 입력을 두 가지로 만든다.

```python
"""여덟 클래스 별점 사다리. 같은 평 2만 5천 편, 어려운 과제.

7장의 사다리는 3단계에서 멈춘다. 가설이 둘이었다.
  (a) 평 2만 5천 편에 비해 128만 개짜리 임베딩이 너무 크다
  (b) 긍정/부정이 단어 빈도로 거의 풀려서 순서가 보탤 것이 없다

데이터 크기를 그대로 두고 과제만 어렵게 하면 (b)를 따로 잴 수 있다.
규약은 7장 그대로이고 출력 클래스 수만 8이다.
"""

import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path("./data/aclImdb")
VOCAB_SIZE, MAX_LEN, EMB_DIM, HIDDEN, HEADS = 20000, 400, 64, 64, 4
FF_DIM = 4 * EMB_DIM
EPOCHS, BATCH, LR, PAD = 5, 100, 1e-3, 0
SEEDS = range(5)

STARS = [1, 2, 3, 4, 7, 8, 9, 10]        # 5★, 6★은 라벨이 없다
N_CLASS = len(STARS)
S2I = {s: i for i, s in enumerate(STARS)}  # 별점 -> 0~7

torch.set_num_threads(1)          # 스레드 수가 바뀌면 부동소수점 덧셈 순서가 바뀐다

TOKEN = re.compile(r"[a-z']+")


def tokenize(t):
    return TOKEN.findall(t.replace("<br />", " ").lower())


# === 데이터: 파일 이름에서 별점을 읽는다 ======================================
def load(split):
    """'id_rating.txt'의 rating을 그대로 라벨로 쓴다."""
    docs, stars = [], []
    for pol in ("pos", "neg"):
        for f in sorted((ROOT / split / pol).glob("*.txt")):
            docs.append(tokenize(f.read_text(encoding="utf-8")))
            stars.append(int(f.stem.split("_")[1]))
    return docs, np.array([S2I[s] for s in stars])


train_docs, ytr_np = load("train")
test_docs, yte_np = load("test")
counts = Counter(w for d in train_docs for w in d)
vocab = ["<pad>"] + [w for w, _ in counts.most_common(VOCAB_SIZE - 1)]
index = {w: i for i, w in enumerate(vocab)}

maj = np.bincount(yte_np).max() / len(yte_np) * 100
print(f"데이터 트레인 {len(train_docs):,}편  시험 {len(test_docs):,}편  클래스 {N_CLASS}개")
print(f"  우연 {100/N_CLASS:.2f}%   가장 많은 클래스 {maj:.2f}%  <- 넘어야 할 베이스라인")
print("  클래스별 시험 편수 " +
      "  ".join(f"{STARS[i]}★:{c:,}" for i, c in enumerate(np.bincount(yte_np))),
      flush=True)


def to_counts(docs):
    """1·2단계용. 단어 빈도를 평의 (어휘 안) 토큰 수로 나눈 상대 빈도."""
    X = np.zeros((len(docs), VOCAB_SIZE), dtype=np.float32)
    for r, d in enumerate(docs):
        for w in d:
            j = index.get(w)
            if j is not None:
                X[r, j] += 1
    return X / np.maximum(X.sum(1, keepdims=True), 1)


def to_ids(docs):
    """3~6단계용. 단어 인덱스를 길이 400 시퀀스에 담는다. 짧으면 0(PAD)으로 채운다."""
    X = np.zeros((len(docs), MAX_LEN), dtype=np.int64)
    for r, d in enumerate(docs):
        ids = [index[w] for w in d if w in index][:MAX_LEN]
        X[r, :len(ids)] = ids
    return torch.from_numpy(X)


# === 순서가 있는 라벨이라 지표를 하나 더 둔다 ================================
def mae_stars(pred):
    """예측한 별점과 실제 별점의 평균 절대 오차. 9★을 10★으로 본 것과 1★으로 본 것을 구별한다."""
    s = np.array(STARS)
    return float(np.abs(s[pred] - s[yte_np]).mean())


# === 1단계: 최근접 중심 (트레인이 없으므로 시드도 없다) =======================
def rung1(Ctr, Cte):
    cent = np.vstack([Ctr[ytr_np == c].mean(0) for c in range(N_CLASS)])
    # ||x-c||^2 = ||x||^2 - 2x·c + ||c||^2 로 편다. 그냥 빼면
    # (25000, 8, 20000)짜리 float32 배열이 생겨 16GB가 든다.
    # ||x||^2은 클래스마다 같으므로 빼도 argmin이 바뀌지 않는다.
    d = (-2.0 * (Cte @ cent.T)) + (cent ** 2).sum(1)[None, :]
    return 100.0 * (d.argmin(1) == yte_np).mean()


# === 2단계: 단어 빈도 위의 선형 학습 ========================================
def rung2(Ctr, Cte, seed):
    torch.manual_seed(seed)
    m = nn.Linear(VOCAB_SIZE, N_CLASS)
    opt = optim.Adam(m.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    ld = DataLoader(TensorDataset(torch.from_numpy(Ctr),
                                 torch.from_numpy(ytr_np).long()),
                    batch_size=BATCH, shuffle=True, generator=g)
    for _ in range(EPOCHS):
        m.train()
        for xb, yb in ld:
            opt.zero_grad(); crit(m(xb), yb).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        p = m(torch.from_numpy(Cte)).argmax(1).numpy()
    return 100.0 * (p == yte_np).mean(), p


# === 3~6단계: 7장 그대로, 출력 클래스만 8 =====================================
def safe_mask(pad):
    """키가 전부 패딩인 행은 어텐션의 softmax 가 -inf 만 보고 NaN 을 낸다.

    위치 0 하나는 열어 둔다. 3단계의 clamp(min=1), 4단계의 lengths.clamp(min=1)과
    같은 역할이다. IMDB에는 빈 평이 없지만 다른 데이터로 옮기면 NaN 이 난다
    ([5단계](05_attention.md)의 경고 참고).
    """
    m = pad.clone(); m[:, 0] = False
    return m


class MeanEmbedding(nn.Module):
    """단계3. 단어 벡터를 평균낸다 — 순서를 버린다."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, EMB_DIM, padding_idx=PAD)
        self.fc = nn.Linear(EMB_DIM, N_CLASS)

    def forward(self, x):
        e = self.emb(x)
        m = (x != PAD).unsqueeze(-1).float()      # 패딩 위치는 평균에서 뺀다
        return self.fc((e * m).sum(1) / m.sum(1).clamp(min=1))


class LSTMClassifier(nn.Module):
    """단계4. 왼쪽에서 오른쪽으로 한 스텝씩 읽는다."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, EMB_DIM, padding_idx=PAD)
        self.lstm = nn.LSTM(EMB_DIM, HIDDEN, batch_first=True)
        self.fc = nn.Linear(HIDDEN, N_CLASS)

    def forward(self, x):
        e = self.emb(x)
        # 실제 길이만큼만 읽는다. 안 그러면 짧은 평에서 패딩 토큰을 수백 스텝 더 읽어
        # 은닉 상태를 덮어쓴다. 길이 텐서는 CPU에 있어야 한다.
        lengths = (x != PAD).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths, batch_first=True,
                                                   enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(h[-1])


class AttentionClassifier(nn.Module):
    """단계5. 모든 위치 쌍을 어텐션 웨이트로 직접 잇는다."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, EMB_DIM, padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(1, MAX_LEN, EMB_DIM) * 0.02)
        self.attn = nn.MultiheadAttention(EMB_DIM, HEADS, batch_first=True)
        self.norm = nn.LayerNorm(EMB_DIM)
        self.fc = nn.Linear(EMB_DIM, N_CLASS)

    def forward(self, x):
        e = self.emb(x) + self.pos                # 위치 임베딩을 더한다
        pad = (x == PAD)
        a, _ = self.attn(e, e, e, key_padding_mask=safe_mask(pad))
        h = self.norm(e + a)                      # 잔차 연결
        m = (~pad).unsqueeze(-1).float()
        return self.fc((h * m).sum(1) / m.sum(1).clamp(min=1))   # 다시 평균이다


class TransformerClassifier(nn.Module):
    """단계6. 어텐션 뒤에 피드포워드 네트워크를 얹어 블록을 완성한다."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, EMB_DIM, padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(1, MAX_LEN, EMB_DIM) * 0.02)
        self.attn = nn.MultiheadAttention(EMB_DIM, HEADS, batch_first=True)
        self.n1 = nn.LayerNorm(EMB_DIM)
        self.ff = nn.Sequential(nn.Linear(EMB_DIM, FF_DIM), nn.ReLU(),
                                nn.Linear(FF_DIM, EMB_DIM))
        self.n2 = nn.LayerNorm(EMB_DIM)
        self.fc = nn.Linear(EMB_DIM, N_CLASS)

    def forward(self, x):
        h = self.emb(x) + self.pos
        pad = (x == PAD)
        a, _ = self.attn(h, h, h, key_padding_mask=safe_mask(pad))
        h = self.n1(h + a)                        # 여기까지가 5단계
        h = self.n2(h + self.ff(h))               # 이 한 줄이 6단계이다
        m = (~pad).unsqueeze(-1).float()
        return self.fc((h * m).sum(1) / m.sum(1).clamp(min=1))


DEEP = [("3 평균", MeanEmbedding), ("4 LSTM", LSTMClassifier),
        ("5 어텐션", AttentionClassifier), ("6 트랜스포머", TransformerClassifier)]


def train_deep(Model, seed, Xtr, ytr, Xte):
    torch.manual_seed(seed)
    m = Model()
    opt = optim.Adam(m.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    ld = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH,
                    shuffle=True, generator=g)
    for _ in range(EPOCHS):
        m.train()
        for xb, yb in ld:
            loss = crit(m(xb), yb)
            # NaN 은 예외를 내지 않고 정확도를 조용히 베이스라인 수준으로 굳힌다. 여기서 멈춘다.
            if not torch.isfinite(loss):
                raise RuntimeError("로스가 NaN이다")
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        p = torch.cat([m(Xte[i:i + 500]).argmax(1)
                       for i in range(0, len(Xte), 500)]).numpy()
    return 100.0 * (p == yte_np).mean(), p


if __name__ == "__main__":
    # --- 1·2단계: 단어 빈도 ------------------------------------------------
    print("\n=== 1·2단계: 단어 빈도 ===", flush=True)
    Ctr, Cte = to_counts(train_docs), to_counts(test_docs)
    t0 = time.time()
    print(f"  1 최근접중심  {rung1(Ctr, Cte):.2f}%  ({time.time()-t0:.0f}초)", flush=True)
    for s in SEEDS:
        t0 = time.time()
        acc, p = rung2(Ctr, Cte, s)
        print(f"  2 선형  시드 {s}  {acc:.2f}%  MAE {mae_stars(p):.2f}★  "
              f"({time.time()-t0:.0f}초)", flush=True)
    del Ctr, Cte                       # (25000, 20000) float32 가 각 2GB라 바로 해제한다

    # --- 3~6단계: 단어 인덱스 ------------------------------------------------
    print("\n=== 3~6단계 ===", flush=True)
    Xtr, Xte = to_ids(train_docs), to_ids(test_docs)
    ytr = torch.from_numpy(ytr_np).long()
    for name, Model in DEEP:
        accs = []
        for s in SEEDS:
            t0 = time.time()
            acc, p = train_deep(Model, s, Xtr, ytr, Xte)
            accs.append(acc)
            print(f"  {name}  시드 {s}  {acc:.2f}%  MAE {mae_stars(p):.2f}★  "
                  f"({time.time()-t0:.0f}초)", flush=True)
        print(f"  >> {name}  평균 {sum(accs)/5:.2f}%  "
              f"스프레드 {max(accs)-min(accs):.2f}\n", flush=True)
```

**출력:**

```
데이터 트레인 25,000편  시험 25,000편  클래스 8개
  우연 12.50%   가장 많은 클래스 20.09%  <- 넘어야 할 베이스라인
  클래스별 시험 편수 1★:5,022  2★:2,302  3★:2,541  4★:2,635  7★:2,307  8★:2,850  9★:2,344  10★:4,999

=== 1·2단계: 단어 빈도 ===
  1 최근접중심  24.75%  (1초)
  2 선형  시드 0  30.79%  MAE 2.88★  (3초)
  2 선형  시드 1  29.24%  MAE 3.13★  (2초)
  2 선형  시드 2  30.56%  MAE 2.91★  (2초)
  2 선형  시드 3  30.27%  MAE 2.96★  (2초)
  2 선형  시드 4  30.20%  MAE 2.97★  (2초)

=== 3~6단계 ===
  3 평균  시드 0  40.52%  MAE 1.69★  (6초)
  3 평균  시드 1  40.34%  MAE 1.69★  (6초)
  3 평균  시드 2  39.92%  MAE 1.74★  (6초)
  3 평균  시드 3  40.28%  MAE 1.71★  (6초)
  3 평균  시드 4  40.34%  MAE 1.71★  (6초)
  >> 3 평균  평균 40.28%  스프레드 0.59

  4 LSTM  시드 0  35.89%  MAE 1.82★  (1096초)
  4 LSTM  시드 1  35.10%  MAE 1.96★  (1191초)
  4 LSTM  시드 2  36.24%  MAE 1.91★  (1041초)
  4 LSTM  시드 3  36.38%  MAE 1.92★  (994초)
  4 LSTM  시드 4  35.60%  MAE 2.07★  (993초)
  >> 4 LSTM  평균 35.84%  스프레드 1.28

  5 어텐션  시드 0  41.22%  MAE 1.53★  (478초)
  5 어텐션  시드 1  41.34%  MAE 1.53★  (466초)
  5 어텐션  시드 2  40.91%  MAE 1.50★  (465초)
  5 어텐션  시드 3  40.80%  MAE 1.51★  (464초)
  5 어텐션  시드 4  41.12%  MAE 1.52★  (464초)
  >> 5 어텐션  평균 41.08%  스프레드 0.54

  6 트랜스포머  시드 0  41.41%  MAE 1.50★  (520초)
  6 트랜스포머  시드 1  41.52%  MAE 1.55★  (519초)
  6 트랜스포머  시드 2  41.18%  MAE 1.50★  (519초)
  6 트랜스포머  시드 3  41.22%  MAE 1.50★  (548초)
  6 트랜스포머  시드 4  41.34%  MAE 1.52★  (554초)
  >> 6 트랜스포머  평균 41.33%  스프레드 0.33
```

---

## 3. 사다리를 다시 오른다

| 단계 | 정확도 | 스프레드 | MAE | 이진에서는 |
|---|---|---|---|---|
| 베이스라인 (가장 많은 클래스) | 20.09 | — | — | 50.00 |
| [1 최근접 중심 분류기](01_counting.md) | 24.75 | — | — | 65.16 |
| [2 선형 학습](02_linear.md) | 30.21 | 1.55 | 2.97★ | 78.80 |
| [3 평균](03_embedding.md) | **40.28** | 0.59 | 1.71★ | **87.03** |
| [4 LSTM](04_lstm.md) | 35.84 | 1.28 | 1.94★ | 81.51 |
| [5 어텐션](05_attention.md) | **41.08** | 0.54 | 1.52★ | 86.11 |
| [6 트랜스포머](06_transformer.md) | **41.33** | 0.33 | 1.51★ | 85.98 |

**첫눈에는 역전이 풀린 것처럼 보인다.** 어텐션이 평균보다 0.80, 트랜스포머가 1.05 높다. 어텐션과 평균의 시드 범위도 겹치지 않는다(39.92\~40.52 대 40.80\~41.34). MAE도 같은 쪽을 가리킨다.

그리고 단계 사이가 훨씬 넓게 벌어졌다. 이진에서는 3·5·6단계가 87.03, 86.11, 85.98로 1점 안에 몰려 있어 가릴 것이 거의 없었다. 여기서는 2단계에서 3단계로 **10.07%포인트**가 오른다. 임베딩의 효과가 처음으로 크게 보인다.

**여기서 멈췄다면 "어려운 과제에서는 순서가 도움이 된다"고 적었을 것이다.** 그런데 이 장은 트레인 예산을 의심하는 습관이 있다.

---

## 4. 5 에포크가 공정한 평가 시점인가

[장 개요](index.md)가 이진 과제에서 이미 겪은 일이다. 3단계는 9에포크에서 최고점을 찍고 내려오는데 2단계는 30에포크까지 올랐다. 그래서 5 에포크는 3단계에 유리했다.

같은 것을 여기서도 잰다. 3단계와 5단계를 30에포크까지 돌리며 **에포크마다** 시험 정확도를 재어 곡선으로 본다. 위 프로그램에서 바뀌는 것은 세 군데뿐이다. 이 블록은 위 프로그램의 정의(`MeanEmbedding`, `Xtr`, `mae_stars` 따위)를 그대로 쓴다.

```python
"""여덟 클래스 별점에서 3단계와 5단계의 30에포크 곡선.

위 프로그램에서 달라지는 것:
  1. EPOCHS = 30 (5가 아니라)
  2. 에포크마다 evaluate()를 불러 곡선을 모은다
  3. 시드 하나를 인수로 받아 한 번만 돌린다 — 시드마다 프로세스를 따로 띄워
     병렬로 돌릴 수 있다. 프로세스마다 스레드가 하나라 덧셈 순서는 바뀌지 않으므로
     병렬로 돌려도 값이 달라지지 않는다.

모델과 데이터 준비는 위와 같으므로 여기서는 달라지는 부분만 적는다.
실행: 위 프로그램에 이어 붙여 파일로 갈무리하고, 인수로 시드(0~4)를 준다.
"""

import json
import sys

EPOCHS = 30                    # <- 5가 아니다


@torch.no_grad()
def evaluate(m):
    """에포크마다 부른다. 정확도와 MAE를 함께 돌려준다."""
    m.eval()
    p = torch.cat([m(Xte[i:i + 500]).argmax(1)
                   for i in range(0, len(Xte), 500)]).numpy()
    return float(100.0 * (p == yte_np).mean()), mae_stars(p)


def curve(Model, seed):
    """train_deep과 같지만 에포크마다 재어 곡선을 모은다."""
    torch.manual_seed(seed)
    m = Model()
    opt = optim.Adam(m.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    ld = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH,
                    shuffle=True, generator=g)
    accs, maes = [], []
    for _ in range(EPOCHS):
        m.train()
        for xb, yb in ld:
            loss = crit(m(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError("로스가 NaN이다")
            opt.zero_grad(); loss.backward(); opt.step()
        a, e = evaluate(m)         # <- 여기가 요점이다
        accs.append(a); maes.append(e)
    return accs, maes


if __name__ == "__main__":
    seed = int(sys.argv[1])
    res = {}
    for name, Model in (("3 평균", MeanEmbedding),
                        ("5 어텐션", AttentionClassifier)):
        t0 = time.time()
        accs, maes = curve(Model, seed)
        res[name] = {"acc": accs, "mae": maes}
        b = int(np.argmax(accs))
        print(f"  시드 {seed} {name}  5에포크 {accs[4]:.2f}%  "
              f"30에포크 {accs[-1]:.2f}%  최고점 {accs[b]:.2f}% ({b+1}에포크)  "
              f"({time.time()-t0:.0f}초)", flush=True)
    json.dump(res, open(f"curve_seed{seed}.json", "w"), indent=1)
```

**출력** (시드 다섯을 병렬로 돌린 것). `curve_seed{시드}.json` 에 저장한 에포크별 값은 싣지 않았고, 아래 표와 그림이 그 다섯 파일의 평균이다:

```
  시드 0 3 평균  5에포크 40.52%  30에포크 39.97%  최고점 42.77% (12에포크)  (133초)
  시드 1 3 평균  5에포크 40.34%  30에포크 39.54%  최고점 42.87% (14에포크)  (133초)
  시드 2 3 평균  5에포크 39.92%  30에포크 40.18%  최고점 42.52% (13에포크)  (133초)
  시드 3 3 평균  5에포크 40.28%  30에포크 39.85%  최고점 42.79% (14에포크)  (133초)
  시드 4 3 평균  5에포크 40.34%  30에포크 39.91%  최고점 42.97% (12에포크)  (132초)

  시드 0 5 어텐션  5에포크 41.22%  30에포크 33.61%  최고점 41.69% (4에포크)  (9502초)
  시드 1 5 어텐션  5에포크 41.34%  30에포크 32.40%  최고점 41.34% (5에포크)  (9489초)
  시드 2 5 어텐션  5에포크 40.91%  30에포크 32.12%  최고점 41.12% (4에포크)  (9499초)
  시드 3 5 어텐션  5에포크 40.80%  30에포크 32.46%  최고점 41.20% (4에포크)  (9505초)
  시드 4 5 어텐션  5에포크 41.12%  30에포크 32.50%  최고점 41.27% (4에포크)  (9497초)
```

곡선으로 그리면 이렇다.

![여덟 클래스 별점에서 3단계와 5단계의 30에포크 곡선. 어텐션은 4에포크에서 최고점을 찍고 가파르게 내려오고, 평균은 13에포크까지 천천히 오른다. 두 곡선이 6에포크에서 교차하며, 이 장의 규약인 5에포크는 그 바로 앞이다](figures/stars_crossover.svg)

에포크별 평균값(시드 다섯)을 표로 옮기면 이렇다.

| 에포크 | 3 평균 | 5 어텐션 | 차이 |
|---|---|---|---|
| 1 | 28.89 | 36.64 | **+7.75** |
| 3 | 36.75 | 41.09 | +4.34 |
| **5** (이 장의 규약) | 40.28 | 41.08 | **+0.80** |
| **6** | 41.15 | 40.82 | **−0.33** |
| 13 | 42.71 | 35.25 | −7.47 |
| 20 | 41.99 | 32.91 | **−9.08** |
| 30 | 39.89 | 32.62 | −7.27 |

**두 곡선이 6에포크에서 교차하고, 이 장의 규약은 그 바로 한 에포크 앞이다.**

그리고 평가 시점에 따라 같은 두 모델의 차이가 **+7.75(1에포크)에서 −9.09(22에포크)까지** 움직인다. 16.8%포인트짜리 폭이다. 부호도 크기도 **언제 멈추었느냐가 정한다.**

각자의 최고점끼리 비교하면 이렇게 된다. 시드마다 최고점을 고른 뒤 평균한 값이다.

| | 최고점 | 에포크 | 범위 |
|---|---|---|---|
| 3 평균 | **42.78** | 13에포크 | 42.52\~42.97 |
| 5 어텐션 | 41.32 | **4에포크** | 41.12\~41.69 |

**−1.46으로 뒤집힌다.** 범위가 42.52와 41.69로 겹치지 않는다(다만 둘 다 시험 집합으로 고른 값이라 선택 편향이 있다 — 연습문제 3). 곧 3절의 +0.80은 **평가 시점이 만든 값**이었다.

---

## 5. 어텐션은 더 나은 것이 아니라 더 빨리 수렴하는 것이다

곡선의 모양이 설명을 준다.

**어텐션은 1에포크에서 이미 36.64%다.** 평균은 그때 28.89%로 한참 뒤에 있다. 7.75%포인트를 앞선 채 출발한다. 그러고는 4에포크에 최고점을 찍고 **급락한다.** 30에포크에서 32.62%이니 최고점에서 **8.70%포인트** 떨어졌다.

평균은 느리게 오른다. 13에포크까지 꾸준히 올라 42.78%에 닿고, 그 뒤로도 30에포크까지 2.89%포인트만 떨어진다.

곧 어텐션은 **빨리 맞추고 빨리 과적합한다** — 트레인 집합의 잡음까지 맞춰 시험 성능이 떨어지는 것이다. 다만 이 코드는 트레인 정확도와 트레인 로스를 기록하지 않았으므로, 「과적합」은 시험 곡선의 모양에서 내린 해석이다. 트레인 로스가 계속 내려가는 것을 함께 보여야 확정된다.

### 용량이 문제인가 — 두 가지를 재어 보았다

"어텐션이 이 데이터에 비해 용량이 너무 크다"가 자연스러운 해석이다. 그렇다면 정칙화하거나 용량을 줄이면 최고점이 올라야 한다. 두 가지로 해 보았다. 이 두 변형의 코드와 출력은 쪽에 싣지 않았다.

| | 파라메터 | 최고점 | 범위 | 최고점 에포크 |
|---|---|---|---|---|
| 5 어텐션 (그대로) | 1,322,888 | 41.32 | 41.12\~41.69 | 4 |
| **+ 드롭아웃 0.3** | 1,322,888 | 41.51 | 41.28\~41.68 | 4\~5 |
| **− 위치 임베딩** | **1,297,288** | 41.40 | 41.21\~41.74 | 4\~5 |
| [3 평균](03_embedding.md) | 1,280,520 | **42.78** | 42.52\~42.97 | **13** |

**둘 다 거의 바꾸지 못한다.** 세 행이 0.19 안에 몰려 있고 범위가 거의 겹친다. 최고점 에포크도 4\~5에서 움직이지 않으며, 20에포크에서 33% 언저리로 떨어지는 것도 똑같다. 그리고 셋 다 평균의 42.78에 1.4쯤 못 미치는데, 평균의 범위는 셋 모두와 겹치지 않는다.

다만 이 두 실험이 배제한 범위는 좁다. 드롭아웃은 강도 하나(0.3)만 걸어 보았고, 덜어 낸 것도 위치 임베딩 하나뿐이다. 그것으로 「정칙화가 모자랐다」나 「용량이 과했다」는 설명을 통째로 배제할 수는 없다. 웨이트 감쇠, 조기 종료, 더 작은 러닝레이트는 재지 않았다.

위치 임베딩을 뺀 줄도 조심해서 읽는다. 위치 임베딩이 **이득을 주지 못했다**는 것까지는 보였지만, 원래 모델이 순서를 전혀 쓰지 않았다고 증명한 것은 아니다. 그리고 위치 정보가 없는 셀프 어텐션도 문맥에 따라 웨이트를 달리 주는 결합을 하므로 단순 평균과 같은 함수가 아니다.

그렇다면 42.78과 41.40의 차이를 만드는 것은 **순서가 아니다** — 41.40은 순서를 아예 볼 수 없는 모델의 값이다. 3단계는 **균등하게** 평균 내고 5단계는 **어텐션 웨이트를 트레인해서** 가중 평균한다(그리고 레이어 정규화와 잔차 연결이 더해진다). 둘의 차이는 그 웨이트를 학습하는 일과 그에 딸린 구성 요소다.

!!! note "이 쪽이 얻은 읽기"
    **어느 단어에 주목할지 정하는 일도 과적합할 수 있다.** 평 2만 5천 편에서는 문맥별 어텐션 웨이트를 트레인하는 것보다 **균등하게 평균 내는 편이 낫다.** 균등 평균은 그 부분에 트레인할 파라메터가 없으니 과적합할 것도 없다 — 강한 귀납적 편향(inductive bias)이 작은 데이터에서 이기는 경우다.

    드롭아웃 0.3이 왜 효과가 없었는지는 이 결과만으로 가려지지 않는다. 한 가지 추측은 이렇다 — 드롭아웃은 엑티베이션(또는 어텐션 웨이트)을 무작위로 0으로 만들어 특정 유닛에 기대는 것을 막는데, 여기서 과적합하는 것이 **어텐션 웨이트의 패턴 자체**라면 그것을 막지 못한다. 드롭아웃을 어디에 걸었는지는 코드가 쪽에 없어 이 쪽에서 확인할 수 없다.

    다만 이것은 두 점(균등 평균, 트레인된 어텐션 웨이트)으로 그은 해석이다. 어텐션 웨이트의 자유도를 줄이는 중간 모델(예: 어텐션 온도를 크게 두어 균등에 가깝게 하는 것)을 재면 더 단단해질 것이고, 이 책은 아직 그것을 하지 않았다.


!!! warning "하마터면 적을 뻔한 것"
    이 쪽을 5 에포크에서 끝냈다면 **"어려운 과제에서는 순서가 도움이 된다"**고 적었을 것이다. 그리고 그 문장은 [앞 쪽들](03_frozen.md)의 결론과 어긋나므로, 장 전체를 고쳐 썼을 것이다.

    막은 것은 새로운 방법이 아니라 **이미 있던 습관**이다. 이진 과제에서 한 번 겪었기에 예산을 의심했고, [4단계 6절](04_lstm.md)이 30에포크 곡선을 그리는 코드를 이미 갖고 있었다.

    **틀린 결론을 막는 것은 대개 새 방법이 아니라 지난번에 틀렸던 자리를 기억하는 일이다.**

---

## 6. 데이터 규모는 중요한 후보지만 원인은 아직 열려 있다

두 축을 따로 움직여 보았다.

| 데이터 | 과제 | 비교한 두 단계 | 차이 | 평가 시점 |
|---|---|---|---|---|
| IMDB 2만 5천 | 이진 | 3 평균 → 5 어텐션 | **−0.92** | 5에포크 |
| IMDB 2만 5천 | 여덟 클래스 | 3 평균 → 5 어텐션 | **−1.46** | 각자의 최고점 |
| **Yelp 2만 5천** | **다섯 클래스** | 3 평균 → 5 어텐션 | **−1.60** | 각자의 최고점 |
| Yelp 56만 | 이진 | 3 평균 → **4 LSTM** | **+1.85** | 5에포크 |

**과제를 어렵게 해도 역전은 풀리지 않는다.** 다수 클래스 베이스라인이 20.09%이고 단어 빈도로는 30% 남짓에 그치는 과제에서도 순서를 버린 평균이 더 높다(각자의 최고점 기준).

**데이터셋이 달라도 마찬가지다.** 별점 다섯 클래스 Yelp를 **같은 2만 5천 편**으로 잘라 재면 −1.60이다. 그리고 그쪽에서는 어텐션의 최고점이 **정확히 5에포크**에 있었다. 5에포크로 재면 어텐션이 +1.96으로 높아 보이고, 각자의 최고점으로 재면 −1.60으로 뒤집힌다. Yelp 실험의 코드와 출력은 이 책에 싣지 않았다. **이 절이 방금 겪은 일이 다른 데이터에서 한 번 더 일어난 것이다.**

**큰 데이터의 한 비교에서는 순위가 달랐다.** 이진 과제라도 Yelp에서 56만 편을 주면 LSTM이 평균보다 1.85 높다. 다만 이 행만 **다른 단계**를 비교한 값이다. 앞의 세 행은 3단계와 5단계(어텐션)를 비교하는데, 56만 편에서 어텐션을 잰 값은 아직 없다 — 그때 돌린 것이 시퀀스 전체가 패딩일 때 NaN을 내는 [마스킹 버그](05_attention.md)에 걸렸고, 고친 뒤로 다시 재지 않았다. 그러므로 **역전이 풀린 행 하나는 단계 하나로만 뒷받침된다.**

정리하면, 작은 데이터에서는 트레인 조건과 모델 구조가 맞물려 결과를 정한다는 것까지가 이 표의 단서다. 「데이터가 크면 풀린다」를 확정하기에는 모자란다. Yelp 56만 행은 과제도 비교한 단계도 다르고, 행마다 평가 시점까지 섞여 있다 — 어떤 행은 각자의 최고점, 어떤 행은 고정된 5 에포크다. 데이터 크기의 효과만 따로 보려면 **같은 데이터셋 · 같은 과제에서 표본 수만** 단계적으로 바꾸어 학습 곡선(learning curve)을 그려야 한다.

!!! note "그래도 남은 것"
    이 쪽이 헛일은 아니다. 어려운 과제는 **단계 사이의 차이를 벌려 놓았다.** 2단계에서 3단계로 10.07%포인트를 오르고, MAE가 2.97★에서 1.71★로 줄어든다. 이진에서는 8.23%포인트였고 MAE라는 지표는 아예 없었다.

    곧 어려운 과제가 바꾼 것은 **역전이 아니라 해상도**다. 사다리는 여전히 역전되어 있지만, 이제 단계마다 정확도가 얼마나 바뀌는지가 훨씬 또렷하게 보인다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span>
이 쪽은 균등 추측(12.5%)이 아니라 다수 클래스(20.09%)를 베이스라인으로 삼는다. 왜 그런가? 클래스가 고르다면 둘이 같아지는가?

</div>

??? success "풀이"
    **입력을 전혀 보지 않고도 20.09%를 얻을 수 있기 때문이다.** 늘 1★이라고만 예측하면 된다. 그러므로 12.5%를 넘었다는 것은 의미가 없다. 20.09%를 넘어야 입력에서 무언가를 학습한 것이다.

    클래스가 균형이면 둘이 같아진다. 클래스마다 $1/8$씩이면 다수 클래스도 12.5%이므로 어느 클래스를 찍어도 12.5%다.

    이 데이터는 불균형하다. 1★이 5,022편이고 9★이 2,344편이니 두 배가 넘게 차이 난다. **불균형 데이터에서 정확도만 보면 속기 쉽다.** 큰 클래스만 잘 맞혀도 정확도가 오르기 때문이다. 클래스별 재현율의 평균(balanced accuracy)이나 매크로 F1 이 그것을 보정하는 지표인데, 이 쪽은 대신 MAE 를 함께 싣는다.

---

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff easy" title="쉬움"></span>
2단계에서 3단계로 갈 때 정확도가 10.07%포인트 오르고 MAE가 2.97★에서 1.71★로 준다. 두 수가 같은 말을 하는가, 다른 말을 하는가?

</div>

??? success "풀이"
    **비슷한 말이지만 같은 말은 아니다.**

    정확도는 **정확히 맞혔는가**만 센다(0-1 로스). 8★짜리 평을 7★으로 본 것과 1★으로 본 것이 똑같이 0점이다. MAE는 그 둘을 오차 1★과 7★으로 구별한다.

    두 수가 함께 좋아졌으므로 3단계는 **더 자주 맞히면서 틀릴 때도 덜 멀리 틀린다.** 만약 정확도만 오르고 MAE가 그대로였다면, 쉬운 평 몇 개를 더 맞혔을 뿐 어려운 평에서는 여전히 크게 빗나간다는 뜻이 된다.

    단어 빈도에서 임베딩으로 갈 때 무엇이 달라지는지에 대한 한 가지 가설도 여기서 나온다. 빈도 모델은 `great` · `superb` · `decent` 에 클래스별 웨이트를 단어마다 독립적으로 트레인한다. 임베딩 모델은 세 단어가 공유하는 저차원 공간에서 **감성의 강도**를 하나의 방향으로 나타낼 수 있다. 별점 예측에 필요한 것이 그런 순서 정보라면 MAE 가 크게 줄어드는 것과 맞는다. 다만 정확도(+10.07%포인트)와 MAE(−1.26★)는 단위가 달라 「어느 쪽이 더 크게 좋아졌다」고 직접 비교할 수 없고, 이 가설도 재지 않았다.

---

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff med" title="중간"></span>
4절의 표에서 어텐션과 평균의 차이가 +7.75(1에포크)에서 −9.09(22에포크)까지 움직인다. 그렇다면 "각자의 최고점끼리 비교한다"는 것이 언제나 옳은 규칙인가?

</div>

??? success "풀이"
    **아니다. 그것도 하나의 조건이며, 비용이 따른다.**

    최고점끼리 비교하려면 **시험 데이터를 보고 멈출 에포크를 골라야** 한다. 그런데 시험 데이터는 원래 한 번만 보는 것이다. 30에포크를 돌며 에포크마다 시험 정확도를 재고 가장 높은 것을 고르는 것은, 시험 데이터로 하이퍼파라메터(에포크 수)를 30개 후보 가운데서 고르는 일이다. 그렇게 고른 값은 **낙관적으로 편향된다.**

    제대로 하려면 트레인 데이터에서 검증 집합을 떼어 거기서 멈출 에포크를 고르고(**조기 종료**, early stopping), 시험은 마지막에 한 번만 보아야 한다. 이 책은 그 절차를 [10장](../ch09/index.md)에서 다룬다.

    −1.46도 시험 곡선의 최고점끼리 비교한 값이다. 두 모델을 같은 방식으로 골랐다고 해서 선택 편향(selection bias)이 서로 지워지는 것도 아니다 — 편향의 크기는 곡선이 얼마나 출렁이는지와 후보 에포크가 몇 개인지에 따라 모델마다 다르다. 그러니 크기뿐 아니라 **부호까지도**, 검증 집합으로 에포크를 고른 뒤 따로 떼어 둔 시험 집합에서 확인해야 확정된다.

    요점은 이렇다. **고정된 예산도 어느 한쪽에 유리하고, 각자의 최고점도 어느 한쪽에 유리하다.** 어느 쪽도 중립이 아니므로, 어느 규약으로 쟀는지를 반드시 적어야 한다.

---

<div class="drillbox" markdown>

**연습문제 4.** <span class="diff hard" title="어려움"></span>
어텐션은 평균보다 파라메터가 3.3%(42,368개) 많을 뿐인데 최고점에서 8.70%포인트나 떨어진다. 평균은 2.89%포인트만 떨어진다. 3.3%가 그 차이를 만들 수 있는가?

</div>

??? success "풀이"
    **파라메터의 수만으로는 설명되지 않는다.** 1,322,888과 1,280,520은 거의 같은 크기의 모델이다.

    두 가지를 나누어 보아야 한다.

    **하나, 수렴과 하락의 속도.** 어텐션은 1에포크에 36.64%다. 평균이 28.89%일 때다. 곧 어텐션은 같은 데이터를 **훨씬 빨리 맞춘다.** 빨리 맞추는 모델은 빨리 과적합하기도 한다. 이것은 파라메터의 수가 아니라 **최적화 속도**의 문제다. 다만 그 까닭을 출력까지의 경로 길이로 돌릴 수는 없다 — 평균도 경로 길이가 1이다. 후보는 문맥에 따른 가중 결합이 주는 추가 표현력과, 레이어 정규화가 바꾸는 로스 지형이다. 이 쪽은 어느 것도 재지 않았다.

    **둘, 최고점의 높이.** 41.32와 42.78이다. 이쪽은 속도로 설명되지 않는다. 각자의 최고점을 주었는데도 어텐션이 낮다.

    둘째에 대한 후보는 **위치 임베딩**이었다. `self.pos` 는 $400 \times 64 = 25{,}600$개로 어텐션이 평균 위에 더하는 42,368개의 60%이고, 길이 400을 다 채우는 평이 12.5%뿐이라 뒤쪽 위치의 벡터는 적은 평에서만 그래디언트를 받는다. **잘 추정되기 어려운 파라메터**다.

    **재어 보니 아니었다.** 5절의 표대로 `self.pos` 를 빼도 최고점이 41.32에서 41.40으로 움직일 뿐이고(범위가 겹친다), 드롭아웃을 걸어도 41.51이다. 셋 다 평균의 42.78에 1.4쯤 못 미친다.

    곧 위치 임베딩을 빼는 것도, 드롭아웃 0.3도 평균과의 차이를 메우지 못했다. 남은 후보는 「문맥에 따라 어텐션 웨이트를 트레인하는 일 자체가 이 데이터에서는 과적합한다」이다. 다만 이것도 아직 가설이고, 최적화 · 정칙화 · 트레인 기간을 더 바꾸어 비교해야 확인된다.

    **가설을 재어서 배제한 것도 결과다.** 만약 재지 않고 넘어갔다면 이 책은 "위치 임베딩이 범인일 것이다"라는 그럴듯한 문장을 남겼을 것이고, 그것은 틀린 문장이었다.
