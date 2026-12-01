# fastText — 단어를 쪼개면 모르는 단어도 벡터가 생긴다

<div class="leadbox" markdown>

**들어가는 이야기** — 사전에 없는 단어를 만나면

앞의 두 절이 만든 단어 임베딩 표는 **단어마다 행이 하나씩** 있다. 그러니 표에 없는 단어 — **어휘 밖 단어**(OOV, out-of-vocabulary) — 가 오면 할 수 있는 일이 없다. 아무것도 돌려주지 못하거나, 「모름」을 뜻하는 행 하나(흔히 `<unk>` 토큰의 행)를 모든 낯선 단어에 똑같이 내주거나다.

그런데 이 장은 그 구멍을 이미 재어 두었다. 남이 **60억 단어**로 만든 표조차 우리 어휘 8,000개 가운데 **163개를 못 덮었고**, 그 가운데 150개가 이런 것들이었다.

```
it's, don't, i'm, doesn't, didn't, that's, can't, i've, he's, isn't
```

어려운 단어라서가 아니다. **텍스트를 토큰으로 자르는 방식 — 토큰화 — 이 달랐을 뿐**이다. 열 개 모두 축약형(contraction)이다. 나머지 13개는 영화 제목과 등장인물 이름이었다.

이 쪽이 보는 **fastText**의 생각은 단순하다 — **단어를 통째로 두지 말고 문자 n-gram으로 쪼개자.** 문자 n-gram은 단어 안에서 이어진 문자 $n$ 개를 말한다. n-gram은 여러 단어가 공유하므로, 처음 보는 단어도 그 n-gram만 알면 벡터를 얻는다. 단어보다 작은 이런 단위를 통틀어 **서브워드**(subword)라 한다.

되기는 된다. 그런데 **다섯 가운데 셋만** 되고, 안 되는 둘이 왜 안 되는지가 이 쪽에서 가장 볼 만한 자리다.

</div>

[6.1절](03_context.md)의 Skip-gram 은 가운데 단어의 벡터를 **표에서 꺼내** 썼다. fastText 는 그 한 줄만 바꾼다 — 단어를 문자 n-gram으로 쪼개고, **그 n-gram들의 벡터를 평균 내어** 단어 벡터로 삼는다.

$$
\mathbf{v}_w \;=\; \frac{1}{|G_w|} \sum_{g \in G_w} \mathbf{z}_g
$$

$G_w$ 는 단어 $w$ 의 n-gram 집합이고, 어휘 안의 단어라면 여기에 **단어 자신도 들어간다**(어휘 밖 단어는 n-gram만 쓴다). $\mathbf{z}_g$ 는 n-gram $g$ 의 벡터다. 로스도, 데이터도, 네거티브 샘플링도 6.1 그대로다. 주위 단어 $c$ 의 벡터를 $\mathbf{u}_c$, 네거티브 샘플을 $n_1, \dots, n_k$ 라 하면 짝 하나의 로스는

$$
\ell(w, c) \;=\; -\log \sigma\big(\mathbf{v}_w^\top \mathbf{u}_c\big) \;-\; \sum_{i=1}^{k} \log \sigma\big(-\mathbf{v}_w^\top \mathbf{u}_{n_i}\big)
$$

이고, 6.1 과 다른 것은 $\mathbf{v}_w$ 가 위의 평균이라는 것뿐이다. **바꾸는 것은 하나뿐이다.** 그래디언트는 평균을 거쳐 $G_w$ 의 모든 $\mathbf{z}_g$ 에 $1/|G_w|$ 씩 나뉘어 흘러가므로, 한 단어를 트레인하면 그 n-gram을 공유하는 다른 단어의 벡터도 함께 움직인다. 논문은 점수를 n-gram 벡터의 **합**으로 적는다. 평균과는 $|G_w|$ 배의 크기 차이일 뿐이고, 이 쪽의 코드는 평균을 쓴다.

---

## 1. 코드

```python
"""fastText — 단어를 쪼개면 모르는 단어도 벡터가 생긴다.

6.1절의 Skip-gram 쪽은 단어마다 행을 하나씩 가진 표를 트레인한다.
표에 없는 단어가 오면 할 수 있는 일이 없다. 6.2절의 사용법 쪽이 그
구멍을 재어 두었다 — GloVe 가 우리 어휘의 98.0% 만 덮었고, 못 덮은 것이
거의 다 축약형이었다(it's, don't, i'm ...).

fastText 는 단어를 통째로 두지 않고 문자 n-gram 으로 쪼갠 뒤, 그 n-gram 들의
벡터를 평균 내어 단어 벡터를 만든다. n-gram 은 여러 단어가 공유하므로, 처음 보는
단어도 n-gram 만 알면 벡터가 나온다.

바꾸는 것은 하나뿐이다. 6.1 의 Skip-gram 에서 「가운데 단어의 벡터를
표에서 꺼내는」 한 줄을 「그 단어의 n-gram 들을 모아 평균 내는」 것으로
바꾼다. 로스도, 데이터도, 네거티브 샘플링도 그대로 둔다.

재는 것 넷.
  (가) n-gram 이 실제로 어떻게 생겼는가
  (나) 처음 보는 단어에 벡터가 나오는가 — 트레인에서 빼고 물어본다
  (다) 이웃이 6.1·6.2 와 얼마나 겹치는가 — 같은 자로 잰다
  (라) 그래서 반대말은 갈라지는가 — 이 장이 되풀이해 물은 것

(라)가 이 쪽의 한계다. n-gram 은 어휘 구멍을 메울 뿐 분포 가설 자체의
한계는 고치지 않는다.

실행: 이 쪽의 코드를 파일로 갈무리해 저장소 뿌리에서 돌린다.
"""
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED, VOCAB, DIM, WINDOW = 42, 8000, 64, 4
STEPS, BATCH, NEG, LR = 6000, 1024, 5, 3e-3
NMIN, NMAX, BUCKETS = 3, 6, 50_000      # 문자 n-gram 의 길이와 버킷의 개수
ROOT = Path("./data/aclImdb")
TOKEN = re.compile(r"[a-z']+")
torch.set_num_threads(4)


def load_tokens(n_docs=6000):
    out = []
    for name in ("pos", "neg"):
        for f in sorted((ROOT / "train" / name).glob("*.txt"))[: n_docs // 2]:
            out += TOKEN.findall(f.read_text(encoding="utf-8")
                                 .replace("<br />", " ").lower())
    return out


toks = load_tokens()
counts = Counter(toks)
words = [w for w, _ in counts.most_common(VOCAB)]
stoi = {w: i for i, w in enumerate(words)}
ids = torch.tensor([stoi[w] for w in toks if w in stoi], dtype=torch.long)


# === 단어를 n-gram 으로 ========================================================
def ngrams(word):
    """단어 하나를 문자 n-gram 으로 쪼갠다.

    앞뒤에 < > 를 붙이는 것이 fastText 의 방식이다. 그래야 단어의 처음과
    끝이 가운데에 묻힌 같은 글자와 구별된다 - <her> 와 w<her>e 처럼.
    """
    s = "<" + word + ">"
    return [s[i:i + n] for n in range(NMIN, NMAX + 1)
            for i in range(len(s) - n + 1)]


def bucket(g):
    """n-gram 을 버킷 하나에 넣는다(해싱 트릭). n-gram 이 늘어도 표가 안 커진다."""
    h = 2166136261
    for ch in g.encode():                      # FNV-1a
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h % BUCKETS


# 단어마다 「자기 행 인덱스 + n-gram 버킷 인덱스들」을 미리 만들어 둔다
PIECES = [[i] + [VOCAB + bucket(g) for g in ngrams(w)]
          for i, w in enumerate(words)]
MAXP = max(len(p) for p in PIECES)
PIECE_IDX = torch.zeros(VOCAB, MAXP, dtype=torch.long)
PIECE_MSK = torch.zeros(VOCAB, MAXP)
for i, p in enumerate(PIECES):
    PIECE_IDX[i, :len(p)] = torch.tensor(p)
    PIECE_MSK[i, :len(p)] = 1.0


class FastText(nn.Module):
    """6.1 의 Skip-gram 에서 가운데 단어의 벡터를 만드는 법만 바꾼 것.

    표가 VOCAB + BUCKETS 행이다. 앞쪽 VOCAB 행은 단어 자신의 행이고
    뒤쪽 BUCKETS 행은 n-gram 들이 나눠 쓴다.
    """

    def __init__(self):
        super().__init__()
        self.mid = nn.Embedding(VOCAB + BUCKETS, DIM)
        self.ctx = nn.Embedding(VOCAB, DIM)
        nn.init.normal_(self.mid.weight, std=0.1)
        nn.init.zeros_(self.ctx.weight)

    def word_vec(self, idx, msk):
        """n-gram 벡터를 모아 평균 낸다. 이 한 줄이 6.1 과 다른 전부다."""
        v = self.mid(idx) * msk.unsqueeze(-1)
        return v.sum(1) / msk.sum(1, keepdim=True)

    def mid_vec(self, w):                      # 어휘 안의 단어
        return self.word_vec(PIECE_IDX[w], PIECE_MSK[w])


def train_fasttext():
    freq = torch.tensor([counts[w] for w in words], dtype=torch.float)
    p = freq ** 0.75; p /= p.sum()
    torch.manual_seed(SEED)
    m = FastText()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(SEED)
    for _ in range(STEPS):
        c = torch.randint(WINDOW, len(ids) - WINDOW, (BATCH,), generator=g)
        off = torch.randint(1, WINDOW + 1, (BATCH,), generator=g)
        off *= torch.where(torch.rand(BATCH, generator=g) < 0.5, -1, 1)
        cc, oo = ids[c], ids[c + off]
        v = m.mid_vec(cc)
        pos = (v * m.ctx(oo)).sum(-1)
        ni = torch.multinomial(p, BATCH * NEG, True, generator=g)
        ng = torch.bmm(m.ctx(ni).view(BATCH, NEG, -1), v.unsqueeze(-1)).squeeze(-1)
        loss = -(F.logsigmoid(pos).mean() + F.logsigmoid(-ng).sum(1).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


# === 6.1 의 Skip-gram (비교 기준) ===========================================
def train_skipgram():
    freq = torch.tensor([counts[w] for w in words], dtype=torch.float)
    p = freq ** 0.75; p /= p.sum()
    torch.manual_seed(SEED)
    mid, ctx = nn.Embedding(VOCAB, DIM), nn.Embedding(VOCAB, DIM)
    nn.init.normal_(mid.weight, std=0.1); nn.init.zeros_(ctx.weight)
    opt = torch.optim.Adam([mid.weight, ctx.weight], lr=LR)
    g = torch.Generator().manual_seed(SEED)
    for _ in range(STEPS):
        c = torch.randint(WINDOW, len(ids) - WINDOW, (BATCH,), generator=g)
        off = torch.randint(1, WINDOW + 1, (BATCH,), generator=g)
        off *= torch.where(torch.rand(BATCH, generator=g) < 0.5, -1, 1)
        v = mid(ids[c])
        pos = (v * ctx(ids[c + off])).sum(-1)
        ni = torch.multinomial(p, BATCH * NEG, True, generator=g)
        ng = torch.bmm(ctx(ni).view(BATCH, NEG, -1), v.unsqueeze(-1)).squeeze(-1)
        loss = -(F.logsigmoid(pos).mean() + F.logsigmoid(-ng).sum(1).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    return mid.weight.detach()


@torch.no_grad()
def unseen_vec(m, word):
    """어휘에 없는 단어의 벡터. n-gram 만으로 만든다."""
    gs = [VOCAB + bucket(g) for g in ngrams(word)]
    idx = torch.tensor(gs).unsqueeze(0)
    msk = torch.ones(1, len(gs))
    return m.word_vec(idx, msk)[0]


def neighbours(W, w, k=6):
    Wn = F.normalize(W, dim=1)
    q = Wn[stoi[w]] if isinstance(w, str) else F.normalize(w, dim=0)
    s = Wn @ q
    if isinstance(w, str):
        s[stoi[w]] = -2
    return [words[i] for i in s.topk(k).indices.tolist()]


if __name__ == "__main__":
    probe = ["good", "terrible", "movie", "she", "funny"]

    # === (가) n-gram 이 어떻게 생겼나 =======================================
    print(f"  어휘 {VOCAB:,}개 · 차원 {DIM} · 문자 {NMIN}~{NMAX}-gram · "
          f"버킷 {BUCKETS:,}개")
    for w in ("good", "unbelievable"):
        g = ngrams(w)
        print(f"    {w!r} -> n-gram {len(g)}개: "
              f"{', '.join(g[:6])}{' ...' if len(g) > 6 else ''}")
    print(f"    표의 행 수: 단어 {VOCAB:,} + n-gram 버킷 {BUCKETS:,} "
          f"= {VOCAB + BUCKETS:,}")

    t = time.perf_counter(); m = train_fasttext(); t_ft = time.perf_counter() - t
    with torch.no_grad():
        W_ft = m.mid_vec(torch.arange(VOCAB))
    t = time.perf_counter(); W_sg = train_skipgram(); t_sg = time.perf_counter() - t

    # === (나) 처음 보는 단어 ============================================
    print(f"\n  어휘에 없는 단어에 물어본다 (Skip-gram 은 답이 없다)")
    unseen = ("rewatchable", "hitchcockian", "disappointingly", "blandness",
              "zzzzz")
    for w in unseen:
        assert w not in stoi, f"{w} 는 어휘 안에 있다 - 시연이 성립하지 않는다"
        print(f"    {w:<16} 이웃: "
              f"{', '.join(neighbours(W_ft, unseen_vec(m, w), 5))}")
    print(f"    다섯 다 어휘 {VOCAB:,}개 밖이다 (위 assert 가 그것을 확인한다)")

    # 셋은 되고 둘은 안 된다. 어근의 빈도 탓인가, 겹치는 n-gram 의 탓인가
    print(f"\n  되는 것과 안 되는 것을 가르는 것")
    print(f"    {'시험한 단어':<17}{'어근':<16}{'어근 빈도':>9}{'공유 n-gram':>12}")
    for test, root in (("hitchcockian", "hitchcock"),
                       ("disappointingly", "disappointing"),
                       ("rewatchable", "watchable"),
                       ("blandness", "bland")):
        a, b = set(ngrams(test)), set(ngrams(root))
        print(f"    {test:<17}{root:<16}{counts[root]:>9}"
              f"{len(a & b):>7} / {len(a):<4} ({100 * len(a & b) / len(a):.0f}%)")
    print(f"    어근 빈도는 넷이 비슷하다. 갈리는 것은 n-gram 을 얼마나 공유하는가다")

    # === (다) 이웃이 얼마나 겹치나 ======================================
    print(f"\n  이웃 여섯")
    for w in probe:
        print(f"    {w}")
        print(f"      Skip-gram  {', '.join(neighbours(W_sg, w))}")
        print(f"      fastText   {', '.join(neighbours(W_ft, w))}")
    k = [len(set(neighbours(W_sg, w)) & set(neighbours(W_ft, w))) for w in probe]
    print(f"\n    함께 고른 수  "
          + "  ".join(f"{w}:{v}" for w, v in zip(probe, k))
          + f"   평균 {sum(k) / len(k):.1f}/6")

    # === (라) 반대말은 갈라지는가 ========================================
    print(f"\n  코사인 유사도 — n-gram 이 반대말을 갈라 주는가")
    sim = lambda W, a, b: float(F.normalize(W, dim=1)[stoi[a]]
                                @ F.normalize(W, dim=1)[stoi[b]])
    print(f"    {'쌍':<18}{'Skip-gram':>12}{'fastText':>12}")
    for a, b in [("good", "great"), ("good", "bad"), ("movie", "film"),
                 ("movie", "kitchen")]:
        print(f"    {a + ' - ' + b:<18}{sim(W_sg, a, b):>+12.3f}"
              f"{sim(W_ft, a, b):>+12.3f}")

    print(f"\n  드는 시간")
    print(f"    Skip-gram  {t_sg:6.1f}초")
    print(f"    fastText   {t_ft:6.1f}초   ({t_ft / t_sg:.1f}배)")
```

**출력:**

```
  어휘 8,000개 · 차원 64 · 문자 3~6-gram · 버킷 50,000개
    'good' -> n-gram 10개: <go, goo, ood, od>, <goo, good ...
    'unbelievable' -> n-gram 42개: <un, unb, nbe, bel, eli, lie ...
    표의 행 수: 단어 8,000 + n-gram 버킷 50,000 = 58,000

  어휘에 없는 단어에 물어본다 (Skip-gram 은 답이 없다)
    rewatchable      이웃: watchable, unwatchable, rewarded, improbable, laughable
    hitchcockian     이웃: hitchcock, hitchcock's, supermarket, participation, superhero
    disappointingly  이웃: disappointing, disappointment, disappoint, disappointed, stunned
    blandness        이웃: cheyenne, aquarium, magazines, predecessor, principal
    zzzzz            이웃: landscapes, trees, stalks, wrapped, funeral
    다섯 다 어휘 8,000개 밖이다 (위 assert 가 그것을 확인한다)

  되는 것과 안 되는 것을 가르는 것
    시험한 단어           어근                  어근 빈도   공유 n-gram
    hitchcockian     hitchcock              67     26 / 42   (62%)
    disappointingly  disappointing          97     42 / 54   (78%)
    rewatchable      watchable              71     26 / 38   (68%)
    blandness        bland                  73     10 / 30   (33%)
    어근 빈도는 넷이 비슷하다. 갈리는 것은 n-gram 을 얼마나 공유하는가다

  이웃 여섯
    good
      Skip-gram  decent, great, solid, fine, nice, classical
      fastText   goody, great, nice, scary, decent, goodbye
    terrible
      Skip-gram  awful, bad, horrible, pitiful, chuckle, laughable
      fastText   horrible, terribly, horribly, awful, amateur, shoddy
    movie
      Skip-gram  film, drivel, thing, btw, preposterous, stinker
      fastText   movie's, film, filth, show, sequel, sequels
    she
      Skip-gram  her, she's, husband, he, phillip, marie
      fastText   she's, she'd, her, shekhar, herself, sheen
    funny
      Skip-gram  kinda, scary, quite, amusing, damn, appealing
      fastText   unfunny, unpleasant, scary, provoking, boring, unintentionally

    함께 고른 수  good:3  terrible:2  movie:1  she:2  funny:1   평균 1.8/6

  코사인 유사도 — n-gram 이 반대말을 갈라 주는가
    쌍                    Skip-gram    fastText
    good - great            +0.748      +0.803
    good - bad              +0.594      +0.696
    movie - film            +0.801      +0.790
    movie - kitchen         +0.348      +0.446

  드는 시간
    Skip-gram    13.9초
    fastText     70.2초   (5.1배)
```

---

## 2. n-gram이 표를 어떻게 바꾸는가

`good` 은 n-gram **10개**, `unbelievable` 은 **42개**로 쪼개진다. 길이 $L$ 인 단어에 경계 기호 `<` `>` 를 붙이면 문자 $L+2$ 개가 되고, 길이 $n$ 인 n-gram은 $L+3-n$ 개 나오므로 $n = 3, \dots, 6$ 을 합하면 $4L - 6$ 개다($L \ge 4$ 일 때). 경계 기호가 요점인데, 그래야 단어의 **처음과 끝에 붙은 n-gram**과 가운데에 묻힌 같은 문자열이 구별된다 — `<her>`(대명사)와 `w<her>e` 의 `her` 는 다른 것이어야 한다.

n-gram마다 행을 따로 주면 표가 n-gram 종류 수만큼 커진다. 그래서 **해시 함수** $h$ 로 n-gram $g$ 를 인덱스 $h(g) \bmod B$ 에 대응시키고 그 인덱스의 행을 쓴다. 이 행 하나하나를 **버킷**(bucket)이라 하고, 이 방식을 **해싱 트릭**(hashing trick)이라 한다. 코드는 FNV-1a 해시를 쓰고 $B = 50{,}000$ 이다. 논문은 이보다 훨씬 많은 버킷(기억으로는 2백만 개)을 쓴다.

| | 행 수 |
|---|---|
| 단어 자신의 행 | 8,000 |
| n-gram이 나눠 쓰는 버킷 | 50,000 |
| 합 | **58,000** |

버킷이 5만이니 **서로 다른 n-gram이 같은 버킷을 쓰는 일 — 충돌**(collision) — **이 생긴다.** 그것을 막지 않는 것이 이 방식의 성격이다 — n-gram은 어차피 혼자 뜻을 지니지 않고 여럿이 모여 단어 벡터를 만들므로, 몇 개가 충돌해도 평균 안에서 그 영향이 묽어진다는 것이 이 설계의 전제다. 이 쪽은 충돌이 몇 번 일어나는지 재지 않았다.

값도 적어 둔다. 입력 쪽 표의 파라메터는 $(V + B)\,d = 58{,}000 \times 64 = 3{,}712{,}000$ 개로 Skip-gram 의 $V d = 512{,}000$ 개보다 7배 남짓 많고, 단어 벡터 하나를 만드는 계산도 $O(d)$ 조회 하나에서 $O(|G_w|\, d)$ 로 는다.

---

## 3. 처음 보는 단어에 답이 나온다

어휘 8,000개 **밖**의 단어(OOV) 다섯을 물어보았다. 코드의 `assert` 가 다섯이 모두 어휘 밖임을 확인한다.

| 처음 보는 단어 | 가장 가까운 단어들 | |
|---|---|---|
| `rewatchable` | watchable, unwatchable, rewarded, improbable | 됨 |
| `hitchcockian` | **hitchcock, hitchcock's**, supermarket | 됨 |
| `disappointingly` | **disappointing, disappointment, disappoint, disappointed** | 됨 |
| `blandness` | cheyenne, aquarium, magazines, predecessor | **안 됨** |
| `zzzzz` | landscapes, trees, stalks, wrapped | **안 됨** |

**`disappointingly` 가 가장 깨끗하다.** 어휘에 행이 없는 단어인데 `disappointing`·`disappointment`·`disappoint`·`disappointed` 를 — 같은 어근에서 나온 단어를 — **한꺼번에** 끌어왔다. `hitchcockian` 도 `hitchcock` 과 `hitchcock's` 를 1·2등으로 집는다.

**Skip-gram 은 이 다섯에 아무 답도 못 낸다.** 표에 행이 없으니 물어볼 수조차 없다.

### 그런데 둘은 안 된다

`zzzzz` 는 당연하다 — 뜻이 없는 글자 묶음이다. 다만 **모델이 그렇게 말해 주지는 않는다.** 벡터를 내놓고 이웃도 내놓는다. **fastText 에는 「모르겠다」가 없다.** n-gram이 있으면 언제나 답이 나오고, 그 답이 쓸모없을 때도 겉보기는 같다.

`blandness` 는 다르다. 접미사를 뗀 기본 형태 — 아래에서는 **어근**(root)이라 부른다 — 인 `bland` 는 말뭉치에 **73번**이나 나오는데도 못 찾았다.

| 시험한 단어 | 어근 | 어근 빈도 | 어근과 공유한 n-gram |
|---|---|---|---|
| `hitchcockian` | `hitchcock` | 67 | 26 / 42 (**62%**) |
| `disappointingly` | `disappointing` | 97 | 42 / 54 (**78%**) |
| `rewatchable` | `watchable` | 71 | 26 / 38 (**68%**) |
| **`blandness`** | **`bland`** | **73** | **10 / 30 (33%)** |

**어근 빈도는 넷이 다 비슷하다.** 67, 97, 71, 73. 갈리는 것은 **단어의 n-gram 가운데 어근과 공유하는 비율**이다. `blandness` 는 n-gram 30개 가운데 어근과 겹치는 것이 10개뿐이다. 나머지 20개는 두 갈래다. `ness`·`nes`·`ess>`·`ness>` 처럼 **많은 단어가 공유하는 접미사 n-gram**과, `andn`·`dnes`·`ndne` 처럼 **어근과 접미사의 경계에 걸친 n-gram**이다. 앞엣것은 다른 단어들의 뜻 쪽으로 평균을 끌고, 뒤엣것은 말뭉치에 드물어 초기화 값에서 별로 움직이지 않았을 수 있다(이 쪽은 그것을 재지 않았다). 어느 쪽이든 평균 안에서 어근 쪽 n-gram 10개의 비중이 33%로 묽어진다.

그러니 이 방식이 잘 듣는 자리는 **긴 어근에 짧은 접미사**(suffix)**가 붙은 단어**이고, 짧은 어근에 긴 접미사가 붙으면 약해진다. 넷 가운데 셋이 이 설명과 맞을 뿐이라, 이것은 가설로 읽는다.

---

## 4. 이웃이 바뀐다 — 뜻에서 철자로

같은 자로 재면 Skip-gram 과 fastText 가 이웃 여섯 가운데 **평균 1.8개**만 함께 고른다. [6.1절의 Skip-gram 쪽](03_context.md)·[6.2절의 트레인 쪽](04_glove.md)과 같은 자다.

눈으로 보면 어디서 갈리는지 바로 보인다.

| 단어 | Skip-gram | fastText |
|---|---|---|
| `good` | decent, great, solid, fine | **goody**, great, nice, scary, decent, **goodbye** |
| `terrible` | awful, bad, horrible, pitiful | horrible, **terribly**, **horribly**, awful |
| `she` | her, she's, husband, he | she's, **she'd**, her, **shekhar**, herself, **sheen** |
| `movie` | film, drivel, thing, btw | **movie's**, film, filth, show, sequel, **sequels** |

**fastText 쪽에 굵게 칠한 것들이 핵심이다.** `she` 의 이웃에 **`shekhar`** 와 **`sheen`** 이 들어왔다. 뜻이 가까워서가 아니라 **`she` 로 시작해서**다. `good` 의 이웃에 `goodbye` 가 있는 것도 마찬가지다.

n-gram을 공유하는 것은 **철자가 닮은 단어를 가깝게 만든다.** 공유한 n-gram의 벡터가 두 단어의 평균에 똑같이 들어가기 때문이다. 그것이 `disappointingly` 를 구한 바로 그 힘이고, 동시에 `shekhar` 를 `she` 옆에 앉힌 힘이다. **같은 메커니즘의 양면**이다.

---

## 5. 반대말은 오히려 더 붙는다

이 장이 되풀이해 물은 것으로 돌아간다.

| 쌍 | Skip-gram | fastText |
|---|---|---|
| `good` — `great` | +0.748 | +0.803 |
| `good` — **`bad`** | +0.594 | **+0.696** |
| `movie` — `film` | +0.801 | +0.790 |
| `movie` — **`kitchen`** | +0.348 | **+0.446** |

**반대말이 더 가까워졌다.** 0.594에서 0.696이다. 아무 상관 없는 `movie`–`kitchen` 도 0.348에서 0.446으로 올랐다.

까닭은 4절과 같은 것으로 보인다. n-gram을 공유하면 **철자가 조금이라도 닮은 단어끼리 조금씩 가까워진다.** 영어 단어는 어차피 같은 알파벳 스물여섯 자로 되어 있으니, 흔한 n-gram의 공유가 바닥에 깔려 코사인 유사도 전체를 끌어올린다는 설명이다. 다만 이 쪽이 본 것은 쌍 네 개라, 전체가 올라갔는지는 연습문제 3의 방법으로 따로 재야 한다.

**그러니 fastText 는 어휘 구멍을 메우지, 분포 가설의 한계를 고치지 않는다.** `good` 과 `bad` 가 같은 자리에 들어간다는 사실은 그대로이고, 이 쌍에서는 오히려 더 붙었다.

!!! note "그러면 왜 쓰는가"
    고르는 기준은 **어느 쪽이 더 나은가**가 아니라 **무엇이 아쉬운가**다.

    어휘가 자주 바뀌는 자리 — 사람 이름, 오타, 새로 생기는 말, 그리고 한국어처럼 **어근에 조사·어미가 붙어 형태가 늘어나는 교착어** — 에서는 표에 없는 단어가 끊임없이 들어온다. 거기서는 「언제나 무언가는 돌려준다」가 「아무것도 못 한다」보다 낫다.

    반대로 어휘가 닫혀 있고 **뜻의 미세한 차이**가 중요한 자리라면 n-gram이 섞어 놓는 것이 손해다. 5절의 0.594 → 0.696 이 그 손해의 한 예다.

---

## 6. 값은 얼마인가

| | 시간 | 표의 행 수 |
|---|---|---|
| [Skip-gram](03_context.md) | 13.9초 | 8,000 |
| fastText | **70.2초 (5.1배)** | **58,000** |

같은 스텝 수에 **5.1배**가 든다(한 번 잰 시간이다). 단어 하나를 볼 때마다 n-gram 열 개에서 수십 개를 모아 평균 내기 때문이다. 표도 7배 넘게 크다.

!!! note "그런데 왜 이름이 fastText 인가"
    더 느린 모델에 fast 가 붙어 있으니 이상해 보인다. **이름의 fast 는 「Skip-gram 보다 빠르다」는 뜻이 아니다.** 이 모델을 내놓은 글도 그렇게 말하지 않는다 — 영어 데이터에서 문자 n-gram을 쓰는 모델이 Skip-gram 베이스라인보다 **약 1.5배 느리다**고 스스로 적는다(스레드 하나가 1초에 105,000 단어 대 145,000 단어).

    이름은 다른 데서 왔다.

    | fast 가 가리키는 것 | 무엇과 비교해 빠른가 |
    |---|---|
    | **텍스트 분류기** — fastText 라는 이름이 붙은 또 하나의 모델 | 딥러닝 분류기 |
    | **구현** — C++ 로 짠 공개 도구 | GPU 없이 멀티코어 CPU 만으로 돈다는 것 |

    - **fastText 는 라이브러리의 이름이다.** Facebook AI Research 가 2016년에 공개한 도구이고 그 안에 둘이 들어 있다. 하나가 이 쪽이 다룬 **서브워드 임베딩**이고, 다른 하나가 **텍스트 분류기**다.
    - **fast 는 그 분류기의 주장이다.** 단어와 n-그램의 임베딩을 평균 내 선형 분류기에 넣는 단순한 모델인데, 그 글은 정확도가 딥러닝 분류기와 대개 맞먹으면서 트레인과 평가가 **여러 자릿수 빠르다**고 적는다 — 10억 단어 넘는 데이터를 보통의 멀티코어 CPU 로 10분 안에 트레인한다는 것이다. **비교한 상대가 Skip-gram 이 아니다.**
    - **임베딩 쪽이 산 것은 속도가 아니다.** 위 표가 보이는 대로 값을 더 치르고 「처음 보는 단어에도 답이 나온다」를 산 것이다.

    **이 쪽의 5.1배와 그 글의 1.5배를 나란히 놓으면 안 된다.** 자가 다르다. 그 글은 C++ 구현에서 스레드 하나가 1초에 넘기는 단어 수를 쟀고, 이 쪽은 PyTorch 로 작게 다시 짠 것을 같은 스텝 수로 돌려 걸린 시간을 쟀다. 두 수가 함께 말해 주는 것은 방향 하나뿐이다 — **n-gram을 모으는 일은 공짜가 아니다.**

    _확인한 곳 — P. Bojanowski 외, arXiv:1607.04606, 4.3절 — 1.5배와 초당 단어 수, C++ 구현; A. Joulin, E. Grave, P. Bojanowski, T. Mikolov, "Bag of Tricks for Efficient Text Classification", arXiv:1607.01759, 초록 — 분류기의 속도 주장_

그 값으로 사는 것은 **처음 보는 단어에도 답이 나온다**는 것 하나다. 그것이 값을 하는지는 **쓸 자리가 정한다.**

---

## 7. 이 장에서 이 쪽의 자리

세 방법을 모두 보았다. 6.2절의 내려받은 GloVe를 빼면 같은 말뭉치, 같은 어휘, 같은 자로 쟀다.

| | 무엇을 고쳤나 | 무엇을 못 고쳤나 |
|---|---|---|
| [6.1 세기 · Skip-gram](02_counting.md) | 사람이 만든 사전 없이 말뭉치에서 뜻을 학습한다 | 표에 없는 단어, 반대말, 뜻이 여럿인 단어 |
| [6.2 GloVe](04_glove.md) | 60억 단어까지 키운다 | 같음 — 반대말은 **오히려 더 붙었다** |
| 6.3 fastText | **표에 없는 단어** | 반대말(더 나빠짐), 뜻이 여럿인 단어 |

**셋이 못 고친 것이 같다.** 데이터를 수천 배 늘려도, 단어를 n-gram으로 쪼개도, `good` 과 `bad` 는 갈라지지 않는다. 셋 다 **「주위에 같이 나오는 단어끼리 가깝게」**라는 분포 가설 하나를 목표로 트레인되기 때문이다.

[다음 절](07_what_it_holds.md)이 그 못 고친 것들을 한자리에 모아 재고, [8장](../transformer/index.md)이 기준 자체를 바꾼다 — 거기서는 단어의 벡터가 **표에서 나오지 않고 그 문장 안에서 만들어진다.**

_확인한 곳 — P. Bojanowski, E. Grave, A. Joulin, T. Mikolov, "Enriching Word Vectors with Subword Information", *TACL* 5 (2017), arXiv:1607.04606. 문자 n-gram을 3~6으로 두는 것과 앞뒤에 `<` `>` 를 붙이는 것, n-gram을 해시로 버킷에 넣는 것이 그 글의 방식이다. 이 쪽은 그 생각을 이 책의 말뭉치에 맞게 작게 다시 짠 것이고, 그 글이 보고한 수와는 무관한 이 책의 측정이다._

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span> `good` 이 n-gram 10개로 쪼개진다. $n$ 을 3에서 6까지 쓰고 앞뒤에 `<` `>` 를 붙인다는 규칙에서 그 10을 셈으로 보이라.

</div>

??? success "풀이"

    `<good>` 은 문자 6개다. 길이 $n$ 짜리 n-gram은 $6 - n + 1$ 개 나온다.

    $$
    \underbrace{4}_{n=3} + \underbrace{3}_{n=4} + \underbrace{2}_{n=5} + \underbrace{1}_{n=6} \;=\; 10
    $$

    여기에 **단어 자신**의 행이 하나 더 들어가므로 평균을 내는 벡터는 11개다(코드의 `PIECES` 가 `[i] + n-gram들`인 까닭).

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span> 3절은 `blandness` 가 실패한 까닭을 「n-gram의 33%만 어근과 겹친다」로 설명했다. 같은 설명이 맞는다면, **`blandly`** 는 어떻게 될지 예상하고 까닭을 적으라.

</div>

??? success "풀이"

    **더 잘될 것이라 예상한다.** `<blandly>` 는 9문자라 n-gram이 30개가 아니라 **22개**이고($4 \times 7 - 6$), 어근과 겹치는 n-gram은 그대로 10개다. 접미사 `-ly` 가 두 글자뿐이라 `-ness` 보다 접미사 쪽 n-gram을 덜 만들기 때문이다. 비율이 33%에서 **45%**로 오른다.

    위 프로그램 끝에 이어 붙여 잰다. `blandly` 는 말뭉치에 세 번 나와 어휘 8,000개 밖이다.

    ```python
    w = "blandly"
    assert w not in stoi
    a, b = set(ngrams(w)), set(ngrams("bland"))
    print(f"    {w:<16} 공유 n-gram {len(a & b)} / {len(a)} ({100 * len(a & b) / len(a):.0f}%)   "
          f"이웃: {', '.join(neighbours(W_ft, unseen_vec(m, w), 5))}")
    ```

    ```
        blandly          공유 n-gram 10 / 22 (45%)   이웃: bland, incompetent, manipulative, equally, terri
    ```

    **예상대로 된다.** 1등이 `bland` 다. 같은 어근인데 접미사만 짧아지니 찾았다. 다만 45%는 본문에서 된 셋(62~78%)보다 낮은 값이라, 「몇 %를 넘으면 된다」는 문턱을 이 다섯 단어로 정할 수는 없다.

    **다만 「겹치는 비율이 높으면 반드시 된다」로 읽으면 안 된다.** 이 쪽이 본 것은 다섯 단어뿐이고, 비율과 성공이 함께 움직인 것을 보았을 뿐 **비율이 원인임을 가린 것은 아니다.** 가리려면 비율만 다르고 어근 빈도·접미사 빈도가 같은 쌍을 여럿 만들어야 한다.

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff hard" title="어려움"></span> 5절은 fastText 에서 `movie`–`kitchen` 이 0.348에서 0.446으로 올랐다고 했다. 「n-gram을 공유하면 단어들이 조금씩 가까워진다」가 맞는다면, **아무 단어 쌍이나 많이 뽑아 코사인 유사도의 평균**을 두 모델에서 재면 무엇이 보여야 하는가. 그리고 그 결과가 나와도 **말할 수 없는 것**은 무엇인가.

</div>

??? success "풀이"

    **fastText 쪽의 평균이 더 높아야 한다.** 바닥이 올라갔다는 주장이므로, 특정 쌍이 아니라 **분포 전체가 오른쪽으로 밀렸는지**를 보아야 한다. 어휘에서 쌍을 만 개쯤 무작위로 뽑아 코사인 유사도의 평균과 히스토그램을 두 모델에서 그려 비교하면 된다.

    **말할 수 없는 것** — 평균이 올라갔다고 해서 **쓸모가 떨어졌다**는 뜻은 아니다. 유사도를 쓸 때 보통 중요한 것은 절댓값이 아니라 **순위**다. 바닥이 고르게 올라갔을 뿐이라면 순위는 그대로이고, 이웃 목록도 안 바뀐다.

    그러니 4절처럼 **이웃 목록이 실제로 바뀌었는지**를 따로 보아야 한다. 이 쪽에서 그 둘이 함께 일어났지만(평균도 오르고 이웃도 바뀜), 둘은 **다른 주장**이고 따로 재야 한다.
