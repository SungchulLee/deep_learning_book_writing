# GloVe 트레인 방법 — 세는 길과 배우는 길이 만나는 자리

<div class="leadbox" markdown>

**들어가는 이야기** — 같은 장부를 보고 셋이 서로 다른 답을 냈다

앞의 두 쪽은 단어에 수를 붙이는 길을 둘 보였다. 하나는 **단어 동시 출현 행렬** — 누가 누구 옆에 몇 번 나왔는가를 적은 장부 — 를 **그냥 세어서** 풀었고, 하나는 (가운데 단어, 주위 단어) 짝을 맞히는 과제를 수천 스텝 되풀이해 **트레인했다.**

이 쪽은 셋째 길인 **GloVe**(Global Vectors)를 다룬다. 이 길은 앞의 둘을 한 번에 한다 — **먼저 세고, 그 단어 동시 출현 행렬을 맞춘다.**

셋 다 같은 장부를 본다. 그러니 셋이 같은 데 닿아야 할 것 같다. 그런데 같은 말뭉치로 셋을 다 만들어 이웃 여섯을 뽑아 보면, **두 방법이 함께 고른 이웃이 여섯 가운데 평균 1.8개에서 3.0개**다.

그리고 셋째 길에는 더 이상한 일이 하나 있다. 종이에서 식을 따라가면 「이 수는 저 수가 되어야 한다」가 깔끔하게 나오는데, **정말로 만들어서 재어 보면 되지 않는다.** 그런데도 나온 물건은 멀쩡히 쓸 만하다.

식이 약속한 것과 손에 쥔 것이 다를 때, 무엇을 믿어야 하는가.

</div>

[6.1절의 세는 길 쪽](02_counting.md)은 동시 출현을 **세었고**, [6.1절의 Skip-gram 쪽](03_context.md)은 짝 맞히기를 되풀이해 **트레인했다**. 이 장이 「세는 길」·「배우는 길」이라 부르는 둘은 표준 용어로 **카운트 기반 방법**(count-based method)과 **예측 기반 방법**(prediction-based method)이다. 세는 길 쪽은 두 길이 「뿌리가 같다 — 둘 다 같은 단어 동시 출현 행렬을 본다」고 적고 닫았다.

GloVe는 그 말을 끝까지 밀어붙인 방법이다. 먼저 행렬을 세고(6.1의 세는 길처럼), 그 행렬을 경사 하강법으로 맞춘다(6.1의 배우는 길처럼).

세 방법을 **단어 동시 출현 행렬을 만드는가**와 **그것을 무엇으로 푸는가** 둘로 나누면 이렇게 놓인다.

| 방법 | 단어 동시 출현 행렬 | 벡터를 얻는 방법 |
|---|---|---|
| [PPMI + SVD](02_counting.md) (6.1의 세는 길) | **만든다** | SVD로 분해한다 |
| [Skip-gram + 네거티브 샘플링](03_context.md) (6.1의 배우는 길) | 만들지 않는다 — 말뭉치에서 짝을 샘플링한다 | 경사 하강법 |
| GloVe (이 쪽) | **만든다** | 경사 하강법 |

GloVe는 둘째 열을 세는 길에서, 셋째 열을 배우는 길에서 가져왔다. 표의 빈 조합은 넷째, 곧 「행렬 없이 SVD」인데 분해할 행렬이 없으니 있을 수 없다.

걸음으로 풀어 적으면 이렇다. 먼저 **PPMI + SVD** 는 세 걸음이다.

1. **경험적 확률에서 PMI를 만든다.** 단어 동시 출현 행렬 $X$ 를 세고, 센 수를 전체 합 $N$ 으로 나누어 경험적 확률 $P(a,b) = X_{ab}/N$, $P(a) = X_a/N$ 을 얻는다. 「경험적」은 가정한 분포가 아니라 데이터에서 센 비율이라는 뜻이다. 거기서 $\mathrm{PMI}(a,b) = \log \dfrac{P(a,b)}{P(a)\,P(b)}$ 를 만들고, 음수를 0으로 자른 $\mathrm{PPMI}(a,b) = \max\big(0,\ \mathrm{PMI}(a,b)\big)$ 를 성분으로 하는 행렬 $M$ 을 쓴다.
2. **SVD로 분해한다.** $M = U \Sigma V^\top$.
3. **자른다.** 큰 특잇값 $d$ 개만 남겨 $W = U_d\,\Sigma_d^{1/2}$ 를 단어 벡터로 쓴다. 이 쪽의 코드는 $d = 64$ 다.

**Skip-gram + 네거티브 샘플링** 은 행렬을 만들지 않는다. (1) 말뭉치에서 (가운데 단어, 주위 단어) 짝을 샘플링하고, (2) 짝마다 틀린 주위 단어를 몇 개 샘플링해, (3) 맞는 짝의 내적은 키우고 틀린 짝의 내적은 줄이는 로스를 경사 하강법으로 줄인다.

**GloVe** 는 앞의 것의 첫 걸음과 뒤의 것의 마지막 걸음을 잇는다. (1) 단어 동시 출현 행렬 $X$ 를 세고, (2) $w_i^\top \tilde w_j + b_i + \tilde b_j$ 가 $\log X_{ij}$ 에 가까워지도록 웨이트를 곱한 제곱 오차를 경사 하강법으로 줄인다. 1절이 그 식을 세운다.

<div class="storybox" markdown>

**그림으로 보는 AI 1.** 얼음과 김 — 횟수 둘을 나누면 보이는 것

GloVe를 만든 사람들이 논문을 여는 자리에 둔 것은 식이 아니라 **표 한 장**이다. 단어 둘을 고른다 — `ice`(얼음)와 `steam`(김). 그리고 다른 단어 넷이 그 둘 **옆에** 얼마나 자주 나오는지를 60억 단어에서 센다.

![패널이 둘인 그림. 위는 solid, gas, water, fashion 네 단어가 ice 옆과 steam 옆에 나오는 빈도를 로그 눈금 막대로 그린 것이다. 아래는 그 둘을 나눈 값으로, solid 는 8.9, gas 는 0.085 로 1 에서 멀리 떨어져 초록으로 칠해져 있고, water 는 1.36, fashion 은 0.96 으로 1 근처라 회색이다](figures/ice_steam.svg)

위 패널만 보면 고를 수가 없다. `water`는 둘 다 옆에 자주 나오고 `fashion`은 둘 다 드물다. 둘을 가르는 것처럼 보이는 것은 `solid`와 `gas`인데, 막대 높이만으로는 「얼마나 갈리는지」가 눈에 안 들어온다.

아래 패널이 그 일을 한다. **두 횟수를 나누기만 하면** 된다. `solid`는 8.9라 얼음 쪽으로 한참 기울고, `gas`는 0.085라 김 쪽으로 기운다. 그런데 `water`는 1.36, `fashion`은 0.96으로 **둘 다 1 언저리**다. 양쪽에 다 붙는 단어와 양쪽에 다 안 붙는 단어가, 나누고 나면 **똑같이 「쓸모없음」으로 모인다.**

그러니까 단어의 성격을 말해 주는 것은 **몇 번 나왔나가 아니라 어느 쪽에 몇 배 더 나왔나**다. 이 쪽의 방법은 이 생각 하나를 식으로 옮긴 것이다.

**다만 이것이 말해 주지 않는 것이 있다.** 이 표는 단어 둘과 이웃 넷, 곧 **사람이 미리 골라 둔** 여섯 단어의 이야기다. 수만 개 단어를 놓고 「무엇과 무엇을 비교할지」는 아무도 골라 주지 않는다. 그 고르는 일을 없애는 것이 뒤에 나올 식이 하는 일이다.

_확인한 곳 — Pennington, Socher, Manning, 「GloVe: Global Vectors for Word Representation」, EMNLP 2014, Table 1. 수는 그 표에 실린 그대로이며, 「옆에 나오는 빈도」는 논문의 동시 출현 확률 $P(k \mid \text{ice})$ 다. 말뭉치는 Wikipedia 2014 + Gigaword 5, 60억 단어._

</div>

---

## 1. 식은 어디서 왔는가

PMI에서 시작한다. [6.1절의 세는 길 쪽](02_counting.md)이 SVD로 분해한 양이 PMI(Pointwise Mutual Information, 점별 상호정보량)였다 — 두 단어가 **따로 나올 확률의 곱에 비해 몇 배나 같이 나왔는가**의 로그다.

$$\mathrm{PMI}(i, j) = \log \frac{P(i, j)}{P(i)\,P(j)}$$

위 상자의 비도 PMI로 적힌다. $P_{ik} = P(i,k)/P(i)$ 는 $i$ 옆에 $k$ 가 나올 확률인데, 두 단어의 것을 나누고 로그를 취하면 $P(k)$ 가 약분되어 $\log(P_{ik}/P_{jk}) = \mathrm{PMI}(i,k) - \mathrm{PMI}(j,k)$ 다. 상자가 본 것은 **PMI의 차**였다. 그러니 PMI를 담는 벡터를 만들면 상자의 비도 따라온다.

**첫째 — PMI를 센 수로 적는다.** 먼저 「옆에」를 정한다. 6.1절의 말 그대로다 — 말뭉치의 위치 하나를 골라 거기 있는 단어를 **가운데 단어**라 하고, 그 **좌우 몇 단어 안**에 있는 단어들을 **주위 단어**라 한다. 그 단어 수가 **윈도 크기**다. 이 쪽의 코드는 6.1절의 두 쪽과 같이 윈도 크기 4(`WINDOW = 4`)를 쓰므로 왼쪽 네 단어와 오른쪽 네 단어가 주위 단어다. GloVe는 여기에 하나를 더한다 — 거리가 $d$ 인 짝(사이에 단어 $d-1$ 개를 둔 짝)은 한 번이 아니라 $1/d$ 번으로 센다. 바로 옆은 1, 거리 4인 단어는 $1/4$ 이다. 가까운 단어일수록 관계가 깊다고 보는 것이다(논문 4.2절). 그래서 「횟수」 $X_{ij}$ 는 정수가 아닐 수 있다.

이렇게 세어, **첫째 첨자가 가운데 단어이고 둘째 첨자가 주위 단어**다 — $X_{ij}$ 는 가운데 단어가 $i$ 일 때 그 윈도 안에 주위 단어 $j$ 가 나온 횟수다. 윈도가 좌우 대칭이라 $j$ 가 $i$ 의 윈도 안에 있으면 $i$ 도 $j$ 의 윈도 안에 있으므로 $X_{ij} = X_{ji}$ 이고, 어느 쪽을 가운데라 부를지는 행렬의 값을 바꾸지 않는다.

$X_i = \sum_j X_{ij}$ 를 가운데 단어 $i$ 의 행을 모두 더한 합, $N = \sum_{i,j} X_{ij}$ 를 행렬 전체의 합이라 하면 $P(i, j) = X_{ij}/N$, $P(i) = X_i/N$, $P(j) = X_j/N$ 이므로

$$\mathrm{PMI}(i, j) = \log \frac{X_{ij}/N}{(X_i/N)(X_j/N)} = \log X_{ij} - \log X_i - \log X_j + \log N$$

**둘째 — 내적이 PMI가 되게 한다.** 세는 길은 PMI 행렬을 SVD로 분해했는데, 그것은 곧 **내적이 PMI에 가까운 벡터**를 찾는 일이었다. 같은 것을 식으로 요구한다. 가운데 단어 $i$ 의 벡터를 $w_i$, 주위 단어 $j$ 의 벡터를 $\tilde w_j$ 라 하면 — 물결표가 주위 단어 쪽 표시이고, 단어마다 두 벡터를 다 갖는다 —

$$w_i^\top \tilde w_j = \log X_{ij} - \log X_i - \log X_j + \log N$$

**셋째 — 한 단어에만 달린 항을 바이어스로 옮긴다.** 오른쪽 네 항 가운데 두 단어가 **함께** 정하는 것은 $\log X_{ij}$ 하나뿐이다. $\log X_i$ 는 $i$ 에만, $\log X_j$ 는 $j$ 에만 달렸고 $\log N$ 은 상수다. GloVe는 이 셋을 센 값으로 고정하지 않고, 단어마다 수 하나씩인 **바이어스 $b_i$, $\tilde b_j$ 를 트레인되는 파라메터로** 둔다. $b_i$ 가 $\log X_i$ 를, $\tilde b_j$ 가 $\log X_j$ 를 맡고 상수는 어느 쪽에 넣어도 된다. 왼쪽으로 옮기면

$$w_i^\top \tilde w_j + b_i + \tilde b_j = \log X_{ij} \tag{7}$$

읽으면 이렇다 — **내적에 단어별 바이어스 둘을 더한 것이 같이 나온 횟수의 로그가 되게 하라.** 식 번호 (7)~(9)는 GloVe 논문의 번호 그대로다.

!!! note "오른쪽이 확률이 아니라 횟수여도 되는 까닭"
    $\log X_{ij}$ 는 말뭉치가 커지면 같이 커진다. 그러면 벡터도 따라 커져야 하는가. **아니다 — 그 증가분은 바이어스가 흡수한다.**

    확률로 적어 보면 보인다. $P(i,j) = X_{ij}/N$ 이므로 $\log X_{ij} = \log P(i,j) + \log N$ 이다. 횟수와 확률의 차이는 **모든 성분에 똑같이 붙는 상수 $\log N$ 하나**이고, 식 (7)의 왼쪽에는 상수를 받아 줄 $b_i + \tilde b_j$ 가 있다. 말뭉치를 두 배로 늘려 모든 $X_{ij}$ 가 두 배가 되었다고 하자. 오른쪽은 성분마다 $\log 2$ 씩 늘지만, $b_i$ 를 모두 $\log 2$ 만큼 올리면 식이 그대로 맞고 **$w_i$, $\tilde w_j$ 는 하나도 바뀌지 않아도 된다.**

    그래서 오른쪽을 $\log P(i,j)$ 로 적은 모델과 $\log X_{ij}$ 로 적은 모델은 바이어스가 상수만큼 다를 뿐 같은 모델이다. 논문이 횟수로 적은 것은 그래서다. 바이어스가 없었다면 사정이 다르다 — 그때는 내적이 $\log N$ 까지 떠맡아야 하므로 확률로 적어야 한다.

    횟수의 크기가 정말로 쓰이는 자리는 따로 있다. 바로 아래 식 (8)의 웨이트 $f(X_{ij})$ 다. 「이 성분을 얼마나 믿을까」는 비율이 아니라 **몇 번 보았는가**에 달렸기 때문이다.

**이 셋째 걸음이 이 쪽의 요점이 된다.** 트레인이 끝난 바이어스가 정말 $\log X_i$ 가 된다면 내적은 PMI(에서 상수를 뺀 것)가 된다. 그런데 식 (7)은 바이어스에게 그것을 시키지 않는다 — 5절에서 재어 본다.

??? note "논문은 같은 식에 다른 길로 닿는다 — 비에서 출발하는 네 걸음, 식 (1)~(6)"

    위 상자의 생각을 그대로 적으면 이렇다. $X_{ik}$ 를 가운데 단어 $i$ 의 윈도 안에 주위 단어 $k$ 가 나온 횟수, $X_i = \sum_k X_{ik}$ 를 그 줄의 합이라 하면, $i$ 옆에 $k$ 가 나올 확률은 $P_{ik} = X_{ik} / X_i$ 다. 단어 $i$, $j$ 를 비교하는데 세 번째 단어 $k$ 를 기준으로 쓴다 — 상자의 `ice`, `steam`, `solid` 가 차례로 $i$, $j$, $k$ 다. 단어 벡터 $w_i$, $w_j$ 와 주위 단어 벡터 $\tilde w_k$ 로부터 그 비를 내놓는 함수 $F$ 를 찾는 것이 목표다.

    $$F(w_i, w_j, \tilde w_k) = \frac{P_{ik}}{P_{jk}} \tag{1}$$

    논문은 (1)에서 출발해 네 걸음으로 $F$ 를 좁혀 식 (6)에 닿는다. $F$ 가 무엇이든 될 수 있는 (1)에서, 걸음마다 조건을 하나씩 걸어 선택지를 줄이는 것이다.

    **첫째 걸음 — 벡터 차를 쓴다.** 오른쪽은 $i$ 와 $j$ 의 **차이**를 재는 비다. 벡터 공간에서 두 단어의 차이를 나타내는 가장 단순한 것은 벡터의 차이므로, $F$ 가 $w_i$ 와 $w_j$ 를 따로 받지 않고 $w_i - w_j$ 만 받게 한다.

    $$F(w_i - w_j,\ \tilde w_k) = \frac{P_{ik}}{P_{jk}} \tag{2}$$

    **둘째 걸음 — 내적을 취한다.** 왼쪽의 입력은 벡터 둘인데 오른쪽은 수 하나다. 두 벡터를 수 하나로 만드는 가장 단순한 쌍선형 연산이 내적이다(같은 인덱스의 성분끼리 곱해서 모두 더한다).

    $$F\big((w_i - w_j)^\top \tilde w_k\big) = \frac{P_{ik}}{P_{jk}} \tag{3}$$

    이제 $F$ 는 수 하나를 받아 수 하나를 내놓는 함수다.

    **셋째 걸음 — 두 벡터 집합의 역할이 바뀌어도 같아야 한다.** 「$i$ 옆에 $k$ 가 나왔다」와 「$k$ 옆에 $i$ 가 나왔다」는 같은 사건이라 $X_{ik} = X_{ki}$ 다. 그러니 어느 쪽을 단어라 부르고 어느 쪽을 주위 단어라 부를지는 임의이고, $w \leftrightarrow \tilde w$ 를 맞바꾸어도 모델이 같아야 한다. 식 (3)은 그렇지 않다. 논문은 이것을 두 단계로 고친다. 먼저 $F$ 에 다음을 요구한다.

    $$F\big((w_i - w_j)^\top \tilde w_k\big) = \frac{F(w_i^\top \tilde w_k)}{F(w_j^\top \tilde w_k)} \tag{4}$$

    왼쪽 괄호 안은 $w_i^\top \tilde w_k - w_j^\top \tilde w_k$ 이므로, (4)는 $F(a - b) = F(a) / F(b)$, 곧 **뺄셈을 나눗셈으로 바꾸는 함수**여야 한다는 조건이다. (3)과 (4)의 왼쪽이 같으니 오른쪽끼리도 같아야 하고, 분자는 분자끼리 분모는 분모끼리 맞추면 된다.

    $$F(w_i^\top \tilde w_k) = P_{ik} = \frac{X_{ik}}{X_i} \tag{5}$$

    **넷째 걸음 — $F$ 를 푼다.** $F(a - b) = F(a)/F(b)$ 를 만족하는 함수는 지수 함수다 — $e^{a-b} = e^a / e^b$. $F = \exp$ 를 (5)에 넣고 양쪽에 로그를 취하면 식 (6)이 나온다.

    $$w_i^\top \tilde w_k = \log(P_{ik}) = \log(X_{ik}) - \log(X_i) \tag{6}$$

    읽으면 이렇다 — **두 벡터의 내적이 동시 출현 확률의 로그가 되게 하라.** (1)에 있던 셋째 단어 $j$ 와 정체 모를 $F$ 가 사라지고, 단어 둘과 센 수만 남았다. 네 걸음 가운데 어느 것도 증명이 아니라 **가장 단순한 것을 고른 선택**이라는 점은 적어 둘 만하다.

    이 식 (6)이 위 본문의 PMI 식과 같은 것이다 — $\log X_{ik} - \log X_i$ 에서 $\log X_k$ 와 상수가 빠져 있을 뿐이고, 그 빠진 것까지 바이어스 둘이 받아 식 (7)이 된다.

이것을 최소제곱으로 풀되, 성분마다 웨이트를 달리 준 것 — **가중 최소제곱**(weighted least squares) — 이 GloVe다.

$$J = \sum_{i,j=1}^{V} f(X_{ij})\left(w_i^\top \tilde w_j + b_i + \tilde b_j - \log X_{ij}\right)^2 \tag{8}$$

$$f(x) = \begin{cases} (x / x_{\max})^{\alpha} & x < x_{\max} \\ 1 & \text{그 밖} \end{cases} \tag{9}$$

$x_{\max}$ 와 $\alpha$ 는 둘 다 **하이퍼파라메터**다 — 트레인으로 정해지는 값이 아니라 트레인 전에 사람이 정해 두는 값이다. $x_{\max}$ 는 「이만큼 같이 나왔으면 충분히 믿는다」는 횟수의 문턱이다. $X_{ij}$ 가 $x_{\max}$ 에 못 미치는 성분은 웨이트가 1보다 작고, 넘는 성분은 얼마나 넘든 모두 1이다. $\alpha$ 는 문턱 아래에서 웨이트가 오르는 곡선의 휘는 정도를 정한다.

논문은 모든 실험에서 $x_{\max} = 100$, $\alpha = 3/4$ 를 쓰고(논문은 $x_{\max}$ 의 선택이 성능에 주는 영향은 약하다고 적는다), AdaGrad — 파라메터마다 지금까지 받은 그래디언트 제곱합의 제곱근으로 러닝레이트를 나누어, 자주 갱신된 파라메터일수록 스텝을 줄이는 옵티마이저 — 로 0이 아닌 성분을 무작위로 뽑아 가며 줄인다. 이 쪽의 코드도 같은 값을 쓴다(`X_MAX, ALPHA = 100.0, 0.75`). 다만 알맞은 $x_{\max}$ 는 말뭉치 크기에 달렸다 — 말뭉치가 작으면 횟수가 100에 닿는 성분이 드물어 거의 모든 성분이 1보다 작은 웨이트를 받는다.

계산량도 여기서 정해진다. $f(0) = 0$ 이므로 식 (8)의 합은 $V^2$ 개 성분 전부가 아니라 **0이 아닌 성분 위에서만** 돈다. 한 바퀴(epoch)의 비용은 $O(\mathrm{nnz}(X)\cdot d)$ 다 — $\mathrm{nnz}(X)$ 는 0이 아닌 성분의 수, $d$ 는 벡터 차원이다. 이 쪽에서는 $\mathrm{nnz}(X) = 2{,}252{,}835$ 로 $V^2$ 의 3.5%다(3절 출력의 첫 줄). Skip-gram 의 비용이 말뭉치 길이에 비례하는 것과 달리, GloVe는 행렬을 한 번 세고 나면 말뭉치 길이와 무관하게 nnz 에 비례한다. 그리고 논문은 트레인이 끝난 뒤 두 벡터의 합 $W + \tilde W$ 를 단어 벡터로 쓴다(4.2절). $X$ 가 대칭이라 $W$ 와 $\tilde W$ 는 초기화만 다를 뿐 같은 역할을 하고, 논문은 둘을 더하면 성능이 조금 오른다고 적는다(기억에 의존한 요약이다). 이 쪽의 코드도 합을 쓴다.

!!! note "웨이트 함수 $f$ 가 있는 까닭"
    논문이 $f$ 에 건 조건은 셋이다. $f(0) = 0$ 이어야 하고(안 나온 짝은 아예 안 본다), 드문 짝이 **과대평가되지 않도록** 증가 함수여야 하며, 흔한 짝이 **과대평가되지 않도록** 큰 $x$ 에서 작아야 한다.

    셋째가 $x_{\max}$ 로 자르는 까닭이다. 웨이트를 주지 않으면 0이 아닌 성분의 로그 잔차를 고르게 맞추게 되고, 반대로 횟수에 비례하는 웨이트를 주면 `the` 가 낀 짝이 모든 것을 먹는다. $f$ 는 그 **둘 사이**를 고른 것이다.

---

## 2. 3/4 제곱이 이 장에 두 번째로 나온다

$\alpha = 3/4$ 를 보고 [6.1절의 Skip-gram 쪽](03_context.md)을 떠올렸다면 맞다. 그 쪽의 네거티브 샘플링은 단어를 **빈도의 3/4 제곱**에 비례해 뽑았다. 아래에서는 웨이트 함수 $f$ 와 헷갈리지 않게 단어 $w$ 의 빈도를 $c(w)$ 로 적는다.

| | 3/4 제곱이 쓰인 자리 |
|---|---|
| [6.1 Skip-gram](03_context.md) | 틀린 짝을 **뽑는 분포**를 $c(w)^{3/4}$ 에 비례하게 둔다 |
| 6.2 GloVe | 로스에 주는 **웨이트**를 $(X_{ij}/x_{\max})^{3/4}$ 로 둔다 |

자리는 다르다. 하나는 무엇을 보여 줄지 고르는 데 쓰고, 하나는 본 것을 얼마나 믿을지 정하는 데 쓴다. **하는 일은 같다 — 흔한 것의 힘을 눌러 준다.**

그리고 이것은 우연의 일치가 아니라 **논문이 스스로 적어 둔 것**이다. 3/4 를 고른 데에는 경험적 근거밖에 없다고 밝히면서, 「word2vec에서도 비슷한 분수 거듭제곱이 가장 좋았다는 것이 흥미롭다」고 덧붙인다.

---

## 3. 코드

```python
"""GloVe 트레인 방법 — 세는 길과 배우는 길이 만나는 자리.

6.1 의 Skip-gram 은 짝 맞히기를 되풀이해 「트레인했고」, 같은 절의 세는 길은
동시 출현을 「세었다」.
GloVe 는 둘을 한 자리에서 한다 — 먼저 세고(6.1 의 세는 길처럼), 그 행렬을
경사 하강법으로 맞춘다(6.1 의 배우는 길처럼).

맞추는 식은 Pennington 외 (2014) 의 식 (8) 이다.

  J = sum_ij f(X_ij) ( w_i . w~_j + b_i + b~_j - log X_ij )^2
  f(x) = (x/x_max)^alpha  if x < x_max  else  1          (식 9)

재는 것 다섯.
  (가) 세 길의 이웃이 얼마나 겹치는가 — 같은 행렬을 읽고 같은 데 닿는가
  (나) 바이어스가 정말 log X_i 를 빨아들이는가 (식 7 이 기대하는 것)
  (다) 그래서 내적이 PMI 가 되는가 — 6.1 의 세는 길이 분해한 바로 그 행렬이다
  (라) 웨이트 f 를 떼면 무엇이 달라지는가
  (마) 드는 시간

(다)가 이 쪽의 요점이다. 식을 따라가면 되어야 하는데, 재어 보면 안 된다.

어휘 8,000 · 윈도 4 · 차원 64 를 6.1 의 두 길과 똑같이 두어 세 길을 맞댈 수
있게 했다. CPU 로 돌린다 — 이웃 목록을 세는 쪽이라 되풀이되어야 한다.
실행: 이 쪽의 코드를 파일로 갈무리해 저장소 뿌리에서 돌린다.
"""
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED, VOCAB, DIM, WINDOW = 42, 8000, 64, 4
STEPS, BATCH, NEG, LR = 6000, 1024, 5, 3e-3            # 6.1 의 설정
X_MAX, ALPHA, G_LR, G_ITER, G_BATCH = 100.0, 0.75, 0.05, 50, 100_000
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


# === 세기 ==================================================================
def cooccurrence(decay):
    """윈도 안에 같이 나온 횟수를 쌓는다.

    decay=True 면 거리 d 인 짝에 1/d 만 준다 - GloVe 논문 4.2 절의 방식.
    decay=False 면 윈도 안을 고르게 센다 - 6.1 의 세는 길이 쓴 방식.
    """
    C = torch.zeros(VOCAB, VOCAB)
    for off in range(1, WINDOW + 1):
        a, b = ids[:-off], ids[off:]
        v = torch.full((len(a),), 1.0 / off if decay else 1.0)
        C.index_put_((a, b), v, accumulate=True)
        C.index_put_((b, a), v, accumulate=True)
    return C


def ppmi(C):
    total = C.sum()
    pa = C.sum(1, keepdim=True) / total
    pb = C.sum(0, keepdim=True) / total
    return ((C / total) / (pa * pb + 1e-12) + 1e-12).log().clamp_min(0)


# === GloVe =================================================================
def train_glove(C, bias_mode="learn", weighted=True, iters=G_ITER):
    """0 이 아닌 성분만 모아 AdaGrad 로 식 (8) 을 줄인다.

    bias_mode 가 이 쪽의 실험 손잡이다.
      learn  - 논문 그대로, 바이어스도 트레인한다
      fixed  - 바이어스를 log X_i 의 절반씩으로 고정한다
      none   - 바이어스를 아예 두지 않는다
    """
    I, J = C.nonzero(as_tuple=True)
    X = C[I, J]
    logX = X.log()
    f = (X / X_MAX).clamp(max=1.0) ** ALPHA if weighted else torch.ones_like(X)
    half = 0.5 * C.sum(1).log()

    torch.manual_seed(SEED)
    w, wt = nn.Embedding(VOCAB, DIM), nn.Embedding(VOCAB, DIM)
    for e in (w, wt):
        nn.init.uniform_(e.weight, -0.5 / DIM, 0.5 / DIM)
    ps = [w.weight, wt.weight]
    if bias_mode == "learn":
        b, bt = nn.Embedding(VOCAB, 1), nn.Embedding(VOCAB, 1)
        nn.init.zeros_(b.weight); nn.init.zeros_(bt.weight)
        ps += [b.weight, bt.weight]
        bias = lambda i, j: b(i).squeeze(-1) + bt(j).squeeze(-1)
    elif bias_mode == "fixed":
        bias = lambda i, j: half[i] + half[j]
    else:
        bias = lambda i, j: torch.zeros(len(i))

    opt = torch.optim.Adagrad(ps, lr=G_LR)
    g = torch.Generator().manual_seed(SEED)
    n = len(I)
    for _ in range(iters):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, G_BATCH):
            k = perm[s:s + G_BATCH]
            pred = (w(I[k]) * wt(J[k])).sum(-1) + bias(I[k], J[k])
            loss = (f[k] * (pred - logX[k]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    learned_b = (b.weight + bt.weight).squeeze(-1).detach() \
        if bias_mode == "learn" else None
    # 논문 4.2 절: "the sum W + W~ as our word vectors"
    return ((w.weight + wt.weight).detach(), w.weight.detach(),
            wt.weight.detach(), bias, learned_b)


# === Skip-gram (6.1 과 같은 것) =============================================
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


# === 자 =====================================================================
def neighbours(W, word, k=6):
    Wn = F.normalize(W, dim=1)
    s = Wn @ Wn[stoi[word]]
    s[stoi[word]] = -2
    return [words[i] for i in s.topk(k).indices.tolist()]


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


# 흔한 단어가 이웃을 먹는지 재려면 probe 다섯으로는 이웃 자리가 30개뿐이라
# 모자란다. 빈도 200~1200 위 사이에서 100 단어를 고루 뽑아 600자리로 센다.
WIDE = words[200:1200:10]


def frequent_share(W, top=20, probe=None):
    """이웃 자리 가운데 「가장 흔한 단어 top 개」가 차지한 비율(%)."""
    common = set(words[:top])
    slots = [n for p in (probe or WIDE) for n in neighbours(W, p)]
    return 100.0 * sum(n in common for n in slots) / len(slots)


if __name__ == "__main__":
    probe = ["good", "terrible", "movie", "she", "funny"]

    # === 행렬을 센다 =========================================================
    t = time.perf_counter()
    C = cooccurrence(decay=True)
    t_count = time.perf_counter() - t
    I, J = C.nonzero(as_tuple=True)
    X = C[I, J]
    fw = (X / X_MAX).clamp(max=1.0) ** ALPHA
    print(f"  단어 동시 출현 행렬 {VOCAB}x{VOCAB} - 0 이 아닌 성분 {len(I):,}개 "
          f"({100 * len(I) / VOCAB ** 2:.1f}%)")
    print(f"  GloVe 논문처럼 거리 d 인 짝에 1/d 만 준다")
    print(f"  웨이트 f 의 중앙값 {fw.median():.4f} - 성분의 "
          f"{100 * (fw > 0.5).float().mean():.1f}% 만 f > 0.5 다\n")

    # === 세 길을 깐다 ======================================================
    t = time.perf_counter()
    W_glove, Wa, Wb, bias_fn, learned_b = train_glove(C)
    t_glove = time.perf_counter() - t

    C_flat = cooccurrence(decay=False)
    t = time.perf_counter()
    # 6.1 세는 길 쪽과 같은 희소 Lanczos(svds)다. torch.svd_lowrank(q=DIM,
    # niter=7) 은 이 행렬에서 수렴하지 않는다 — 64·65번째 특잇값이 0.2%
    # 차이라서다. 다른 길과 그 값은 그 쪽 4절의 표가 비교한다.
    A = sp.csr_matrix(ppmi(C_flat).numpy().astype(np.float64))
    U, S, _ = sla.svds(A, k=DIM, random_state=SEED)
    order = np.argsort(-S)                       # svds 는 작은 것부터 돌려준다
    W_count = torch.from_numpy(U[:, order] * np.sqrt(S[order])).float()
    t_svd = time.perf_counter() - t

    t = time.perf_counter()
    W_learn = train_skipgram()
    t_sg = time.perf_counter() - t

    # === (가) 세 길의 이웃 =================================================
    print("  이웃 여섯")
    for word in probe:
        print(f"    {word}")
        for tag, W in (("세기 (PPMI+SVD)", W_count),
                       ("배우기 (Skip-gram)", W_learn),
                       ("GloVe", W_glove)):
            print(f"      {tag:<19s} {', '.join(neighbours(W, word))}")

    print("\n  이웃 여섯 가운데 두 길이 함께 고른 수")
    for na, A, nb, B in (("세기", W_count, "배우기", W_learn),
                         ("세기", W_count, "GloVe", W_glove),
                         ("배우기", W_learn, "GloVe", W_glove)):
        k = [len(set(neighbours(A, p)) & set(neighbours(B, p))) for p in probe]
        print(f"    {na:<6s}- {nb:<8s} "
              + "  ".join(f"{p}:{v}" for p, v in zip(probe, k))
              + f"   평균 {sum(k) / len(k):.1f}/6")
    print(f"    우연이라면 {6 * 6 / VOCAB:.4f}/6 이다")

    # === (나)(다) 바이어스를 어떻게 두느냐에 따라 =========================
    keep = torch.randperm(len(I),
                          generator=torch.Generator().manual_seed(1))[:300_000]
    Is, Js = I[keep], J[keep]
    Xi, tot = C.sum(1), C.sum()
    pmi = ((C[Is, Js] / tot) / ((Xi[Is] / tot) * (Xi[Js] / tot))).log()
    logX_s = C[Is, Js].log()

    print(f"\n  식 (7) 은 b_i 가 log X_i 를 빨아들이기를 기대한다")
    print(f"    트레인된 b_i + b~_i 와 log X_i 의 상관  "
          f"{corr(learned_b, Xi.log()):+.4f}")

    print(f"\n  그러면 내적이 PMI 가 되는가 - 바이어스를 세 가지로 두고 본다")
    print(f"    {'바이어스':<22s}{'맞춤 corr':>10s}{'내적-PMI corr':>15s}"
          f"{'  good 의 이웃 셋'}")
    for mode, tag in (("learn", "트레인한다 (논문대로)"),
                      ("fixed", "log X_i 로 고정한다"),
                      ("none", "두지 않는다")):
        if mode == "learn":
            Wg, wa, wb, bfn = W_glove, Wa, Wb, bias_fn
        else:
            Wg, wa, wb, bfn, _ = train_glove(C, bias_mode=mode)
        inner = (wa[Is] * wb[Js]).sum(-1)
        fit = inner + bfn(Is, Js)
        print(f"    {tag:<22s}{corr(fit, logX_s):>+10.3f}"
              f"{corr(inner, pmi):>+15.3f}   "
              f"{', '.join(neighbours(Wg, 'good', 3))}")

    # === (라) 웨이트 f 를 떼면 ==============================================
    W_flat, fa, fb, fbias, _ = train_glove(C, weighted=False)
    inner_f = (fa[Is] * fb[Js]).sum(-1)
    print(f"\n  웨이트 f 를 떼면 (f = 1)")
    print(f"    {'':<10s}{'맞춤 corr':>10s}{'내적-PMI':>12s}"
          f"{'흔한 20 단어가 먹은 이웃 자리':>28s}")
    print(f"    {'f 그대로':<10s}"
          f"{corr((Wa[Is] * Wb[Js]).sum(-1) + bias_fn(Is, Js), logX_s):>+10.3f}"
          f"{corr((Wa[Is] * Wb[Js]).sum(-1), pmi):>+12.3f}"
          f"{frequent_share(W_glove):>26.1f}%")
    print(f"    {'f = 1':<10s}{corr(inner_f + fbias(Is, Js), logX_s):>+10.3f}"
          f"{corr(inner_f, pmi):>+12.3f}{frequent_share(W_flat):>26.1f}%")
    for word in ("good", "movie"):
        print(f"      {word:<8s} f=1 일 때  {', '.join(neighbours(W_flat, word))}")

    print(f"\n  세 길에서 흔한 20 단어가 먹은 이웃 자리 "
          f"(단어 {len(WIDE)}개 x 이웃 6 = {6 * len(WIDE)}자리)")
    for tag, W in (("세기 (PPMI+SVD)", W_count), ("배우기 (Skip-gram)", W_learn),
                   ("GloVe", W_glove)):
        print(f"    {tag:<19s}{frequent_share(W):>8.1f}%")

    # === (마) 시간 ========================================================
    print(f"\n  드는 시간")
    print(f"    세기             {t_count:7.1f}초")
    print(f"    PPMI + SVD       {t_svd:7.1f}초")
    print(f"    Skip-gram        {t_sg:7.1f}초   ({STEPS:,}스텝)")
    print(f"    GloVe            {t_glove:7.1f}초   ({G_ITER}바퀴)")
```

**출력:**

```
  단어 동시 출현 행렬 8000x8000 - 0 이 아닌 성분 2,252,835개 (3.5%)
  GloVe 논문처럼 거리 d 인 짝에 1/d 만 준다
  웨이트 f 의 중앙값 0.0188 - 성분의 0.7% 만 f > 0.5 다

  이웃 여섯
    good
      세기 (PPMI+SVD)       great, also, very, pretty, really, but
      배우기 (Skip-gram)     decent, great, solid, fine, nice, classical
      GloVe               great, bad, some, nice, pretty, but
    terrible
      세기 (PPMI+SVD)       awful, acting, horrible, bad, laughable, inept
      배우기 (Skip-gram)     awful, bad, horrible, pitiful, chuckle, laughable
      GloVe               horrible, acting, script, writing, dialogue, bad
    movie
      세기 (PPMI+SVD)       this, it, thing, film, really, if
      배우기 (Skip-gram)     film, drivel, thing, btw, preposterous, stinker
      GloVe               this, film, it, but, i, just
    she
      세기 (PPMI+SVD)       her, he, when, him, she's, herself
      배우기 (Skip-gram)     her, she's, husband, he, phillip, marie
      GloVe               he, her, she's, when, does, him
    funny
      세기 (PPMI+SVD)       hilarious, amusing, comedy, scary, entertaining, it's
      배우기 (Skip-gram)     kinda, scary, quite, amusing, damn, appealing
      GloVe               quite, very, it's, interesting, pretty, good

  이웃 여섯 가운데 두 길이 함께 고른 수
    세기    - 배우기      good:1  terrible:4  movie:2  she:3  funny:2   평균 2.4/6
    세기    - GloVe    good:3  terrible:3  movie:3  she:5  funny:1   평균 3.0/6
    배우기   - GloVe    good:2  terrible:2  movie:1  she:3  funny:1   평균 1.8/6
    우연이라면 0.0045/6 이다

  식 (7) 은 b_i 가 log X_i 를 빨아들이기를 기대한다
    트레인된 b_i + b~_i 와 log X_i 의 상관  +0.6990

  그러면 내적이 PMI 가 되는가 - 바이어스를 세 가지로 두고 본다
    바이어스                     맞춤 corr    내적-PMI corr  good 의 이웃 셋
    트레인한다 (논문대로)              +0.837         -0.248   great, bad, some
    log X_i 로 고정한다            +0.777         +0.783   great, bad, there
    두지 않는다                    +0.833         -0.333   great, bad, nice

  웨이트 f 를 떼면 (f = 1)
                 맞춤 corr      내적-PMI          흔한 20 단어가 먹은 이웃 자리
    f 그대로         +0.837      -0.248                       2.5%
    f = 1         +0.889      -0.127                       1.8%
      good     f=1 일 때  great, very, pretty, work, cast, though
      movie    f=1 일 때  this, film, fact, only, it, made

  세 길에서 흔한 20 단어가 먹은 이웃 자리 (단어 100개 x 이웃 6 = 600자리)
    세기 (PPMI+SVD)           0.8%
    배우기 (Skip-gram)         0.0%
    GloVe                   2.5%

  드는 시간
    세기                 0.0초
    PPMI + SVD           2.7초
    Skip-gram           11.2초   (6,000스텝)
    GloVe               21.1초   (50바퀴)
```

!!! warning "이 쪽의 GloVe는 논문의 GloVe가 아니다"
    맞춘 식은 같지만 규모가 전혀 다르다. 논문은 **60억 단어**에 어휘 40만, 윈도 10, 300차원으로 돌렸고, 이 쪽은 **영화평 6,000편**에 어휘 8,000, 윈도 4, 64차원이다. 윈도를 4로 둔 것은 좋아서가 아니라 [6.1절의 Skip-gram 쪽](03_context.md)·[6.1절의 세는 길 쪽](02_counting.md)과 맞대려고 맞춘 것이다.

    그러니 아래에서 이웃 목록이 신통치 않은 것을 **방법의 성적으로 읽으면 안 된다.** [바로 다음 쪽](05_pretrained.md)이 같은 방법을 수천 배 데이터로 돌린 것을 가져와 연다.

---

## 4. 세 길이 같은 장부를 보고 다른 데 닿는다

| 두 길이 함께 고른 이웃 | 평균 |
|---|---|
| 세기 — 배우기 | 2.4/6 |
| 세기 — GloVe | 3.0/6 |
| 배우기 — GloVe | **1.8/6** |

우연이라면 0.0045/6이니 **셋이 서로 아주 멀지는 않다.** 400배에서 700배쯤 겹친다. 그런데 **여섯 가운데 절반 이상이 서로 다르다.**

눈으로 봐도 갈린다. `terrible` 에서 세기와 배우기는 둘 다 `awful, bad, horrible` 로 **뜻이 비슷한 단어**를 모으는데, GloVe는 `horrible, acting, script, writing, dialogue` 로 **같은 문장에 함께 나오는 단어**를 모은다. 「끔찍한 연기」, 「끔찍한 각본」이 영화평에 자주 붙어 다니기 때문이다. 언어학의 말로 앞엣것은 서로 바꿔 넣을 수 있는 **계열 관계**(paradigmatic relation), 뒤엣것은 한 문장 안에서 이어 나오는 **결합 관계**(syntagmatic relation)다. 다만 이것은 probe 단어 하나의 관찰이라, GloVe가 늘 결합 관계 쪽으로 기운다고까지 말할 수는 없다.

이것이 [6.1절의 세는 길 쪽](02_counting.md)이 열어 둔 물음에 붙는 답 하나다. 그 쪽은 두 길이 같은 단어 동시 출현 행렬을 본다고 적었다. 맞다. **그런데 같은 행렬을 보는 것과 같은 답을 내는 것은 다르다.** 무엇을 맞출지, 어느 성분에 웨이트를 줄지, 거리를 어떻게 잴지가 모두 다르면 결과도 다르다.

---

## 5. 식이 약속한 것과 잰 것이 다르다

여기가 이 쪽의 요점이다.

1절은 PMI에서 출발했다. PMI를 센 수로 적으면 $\log X_{ij} - \log X_i - \log X_j + \log N$ 이고, 그 가운데 한 단어에만 달린 항을 바이어스에 맡긴 것이 식 (7)이었다. 식 (7)을 내적에 대해 풀면

$$w_i^\top \tilde w_j = \log X_{ij} - b_i - \tilde b_j$$

이다. 이것은 식 (7)의 바이어스를 오른쪽으로 옮긴 것일 뿐 새 식이 아니다. 그리고 트레인이 직접 줄이는 것은 이 등식이 아니라 **식 (8)의 로스**다 — 식 (7)의 왼쪽과 오른쪽의 차를 제곱해 웨이트 $f(X_{ij})$ 를 곱하고 0이 아닌 모든 성분에 걸쳐 더한 것이다. 트레인되는 파라메터는 $w_i$, $\tilde w_j$, $b_i$, $\tilde b_j$ 넷이고 $\log X_{ij}$ 는 센 값이라 고정이다. 그러니 이 등식은 트레인이 **다가가려는 목표**이지, 트레인이 끝나면 성분마다 정확히 성립하는 식이 아니다.

등식이 성립한다고 치자. 바이어스가 맡은 일을 그대로 했다면, 곧 $b_i = \log X_i$ 이고 $\tilde b_j = \log X_j$ 라면

$$w_i^\top \tilde w_j \;=\; \log X_{ij} - \log X_i - \log X_j \;=\; \mathrm{PMI}(i, j) - \log N$$

**곧 내적이 PMI가 되어야 한다.** $\log N$ 은 모든 성분에 똑같이 붙는 상수라, 내적과 PMI는 상수만큼 밀려 있을 뿐 같이 오르내린다. 세는 길이 분해한 바로 그 양을 GloVe의 내적이 담는다는 것이므로, 세 길이 같은 행렬에서 같은 데 닿는다는 이야기가 여기서 닫히는 것처럼 보인다.

재어 보았다. 두 열은 모두 **피어슨 상관계수**다 — 두 수열을 각각 평균 0으로 옮긴 뒤 잰 코사인 유사도이고, 출력의 `corr` 가 그것이다. 0이 아닌 성분 225만 개 가운데 무작위로 고른 30만 개에서 잰다. 「맞춤」 열은 $w_i^\top \tilde w_j + b_i + \tilde b_j$ 와 $\log X_{ij}$ 의 상관이고, **웨이트 $f$ 를 곱하지 않고** 잰다. 그러니 식 (8)의 로스 그 자체가 아니라 그것을 대신하는 지표다.

| 바이어스를 | 식 (7)의 두 변의 상관 (맞춤) | 내적과 PMI의 상관 |
|---|---|---|
| **트레인한다** (논문 그대로) | +0.837 | **−0.248** |
| $\log X_i$ 로 **고정한다** | +0.777 | **+0.783** |
| 아예 **두지 않는다** | +0.833 | −0.333 |

![막대 셋 묶음 세 개. 회색 막대는 식을 얼마나 잘 맞추는지로 세 경우 모두 0.78에서 0.84 사이라 거의 같은 높이다. 색 막대는 내적이 PMI 를 따라가는 정도로, 바이어스를 트레인하면 마이너스 0.248, 고정하면 플러스 0.783, 두지 않으면 마이너스 0.333 이라 크게 달라진다](figures/bias_split.svg)

**회색 막대는 가만히 있고 색 막대만 뒤집힌다.** 논문 그대로 두면 상관이 음수다. 그런데 바이어스를 $\log X_i$ 로 손수 고정하면 +0.783으로 올라간다. 유도는 맞다 — **고정했을 때만 맞다.**

까닭은 식 (8)을 보면 보인다. 로스가 묶는 것은 $w_i^\top \tilde w_j + b_i + \tilde b_j$ **라는 합 하나**다. 그 합을 내적과 바이어스로 **어떻게 쪼개든 로스는 똑같다.** 그러니 경사 하강법에게는 쪼개는 방식을 고를 까닭이 없고, 실제로 트레인된 바이어스와 $\log X_i$ 의 상관은 **+0.699**에 그친다. 나머지는 벡터 쪽으로 흘러 들어갔다.

**표의 가운데 열이 그 증거다.** 세 가지 모두 식을 비슷하게 잘 맞춘다(+0.78 ~ +0.84). 목적 함수는 셋을 **구별하지 못한다.** 정확히 말하면 식 (8)은 $w_i^\top \tilde w_j + b_i + \tilde b_j$ 의 값에만 의존하므로, 그 값을 바꾸지 않는 재배치 — 한 단어에만 달린 양을 내적에서 바이어스로, 또는 그 반대로 옮기는 것 — 에 대해 로스가 불변이다. 그 재배치가 64차원 안에서 얼마나 가능한지는 연습문제 3이 따진다.

!!! note "그런데 쓸모는 셋 다 같다"
    출력의 마지막 열을 보면 `good` 의 이웃 셋이 세 경우 모두 `great, bad` 로 시작한다. **PMI 해석이 성립하든 안 하든 벡터는 똑같이 쓸 만하다.**

    그러니 「GloVe의 내적은 PMI다」는 **유도가 어디서 왔는지를 설명하는 말**이지, 트레인이 끝난 벡터가 지닌 성질이 아니다. 논문도 그렇게 적지는 않았다 — $\log X_i$ 를 바이어스로 **흡수시킨다**는 것은 식을 세우는 걸음이지, 풀고 나면 그렇게 된다는 주장이 아니다.

    이 간격은 이 책에서 처음이 아니다. [5.2절의 VAE 쪽](../ch05/latent_generative/01_vae.md)에서도 좌표마다 사후 분포가 사전 분포와 맞는데 표본은 진짜에 못 미쳤다. **식이 묶는 것과 묶지 않는 것을 갈라 보는 일**은 늘 해야 한다.

---

## 6. 웨이트 함수는 더 잘 맞추려고 있는 것이 아니다

$f$ 를 떼고 모든 성분에 똑같은 웨이트를 주면($f = 1$) 어떻게 되는가.

| | 맞춤 (웨이트 없는 상관) | 내적과 PMI | 흔한 20 단어가 먹은 이웃 자리 |
|---|---|---|---|
| $f$ 그대로 | +0.837 | −0.248 | 2.5% |
| $f = 1$ | **+0.889** | −0.127 | 1.8% |

**$f$ 를 떼니까 더 잘 맞춘다.** 당연하다 — 「맞춤」 열은 성분마다 웨이트 없이 잰 상관이다. $f = 1$ 은 바로 그 기준을 줄이도록 트레인된 모델이니, 그 기준으로 재면 이기는 것이 맞다.

**그러니 $f$ 는 더 잘 맞추려고 있는 것이 아니다.** 어느 성분을 맞출 값어치가 있는지를 정하려고 있다. 0이 아닌 성분 225만 개 가운데 $f > 0.5$ 인 성분은 **0.7%**뿐이고, 중앙값은 **0.0188**이다. 곧 GloVe는 **0이 아닌 성분의 99% 넘게에 0.5 미만의 웨이트를 주고**, 절반에는 0.0188 이하를 준다. 로스는 나머지 소수의 성분에 몰린다. 한 번밖에 같이 안 나온 짝은 믿을 것이 못 되기 때문이다.

흔한 단어 쪽은 차이가 작다. 2.5%와 1.8%는 이웃 자리 600개 가운데 15개와 11개라 **이 수로는 판정하지 않는 것이 옳다.**

같은 자로 세 길을 재면 **GloVe 쪽이 가장 많다.** 다만 15개 대 5개 대 0개라 이것도 시드 하나로 잰 작은 수이고, 방향만 읽어 둔다.

| 흔한 20 단어가 먹은 이웃 자리 (600개) | |
|---|---|
| [배우기 (Skip-gram)](03_context.md) | **0.0%** |
| [세기 (PPMI+SVD)](02_counting.md) | 0.8% |
| GloVe | **2.5%** |

6.1 의 네거티브 샘플링은 흔한 단어를 **뽑는 분포에서** 눌렀고, 같은 절의 PPMI는 주변 확률로 **나누어서** 걷어 냈다. GloVe의 $f$ 는 흔한 단어를 직접 누르지 않는다 — 흔한 짝의 웨이트가 $x_{\max}$ 에서 1로 잘려 더 커지지 못하게 할 뿐이고, 흔한 단어의 빈도는 바이어스가 흡수하기를 기대한다. 그 기대가 5절에서 본 대로 반만 이루어지니, 흔한 단어의 흔적이 벡터에 더 남을 수 있다. 이 쪽의 수는 그 방향과 어긋나지 않는다.

!!! note "논문이 PPMI를 두고 적어 둔 것"
    GloVe 논문은 각주에서 PPMI 같은 변환을 **시험해 보았다고** 밝힌다. 그러면서 PPMI는 $X$ 의 희소성을 깨뜨려 큰 어휘에서는 쓸 수 없고, 작은 어휘에서는 유사도 과제에 잘 듣지만 **유추 과제에서는 매우 나쁘다**고 적는다.

    곧 6.1 의 세는 길과 이 쪽의 길은 **어느 쪽이 낫다**가 아니라 **어디까지 키울 수 있나**에서 갈린다는 것이 논문의 판단이다. 8,000 어휘에서는 둘 다 돈다. 다만 PPMI 는 0인 성분을 0으로 남기므로 그 자체로 희소성을 깨지는 않는다 — 이 쪽의 코드도 PPMI 행렬을 희소 행렬로 바꾸어 `svds` 에 넣었다. 큰 어휘에서 어느 쪽이 실제로 안 도는지는 이 쪽이 재지 않았다.

---

## 7. 이 쪽이 남기는 것

| | 무엇을 하나 | 흔한 단어를 어떻게 누르나 | 시간 |
|---|---|---|---|
| [6.1 세기](02_counting.md) | 행렬을 **세고 분해한다** | 주변 확률로 나눈다 (PMI) | 2.7초 |
| [6.1 Skip-gram](03_context.md) | 짝 맞히기를 되풀이해 **트레인한다** | 뽑는 분포를 $c(w)^{3/4}$ 에 비례하게 | 11.2초 |
| 6.2 GloVe | **세고 나서 맞춘다** | 로스 웨이트를 $(X/100)^{3/4}$ 로 | 21.1초 |

셋 다 같은 단어 동시 출현 행렬을 읽는다. 그런데 **이웃 여섯 가운데 평균 1.8~3.0개만 겹친다.** 시간 열은 한 번 잰 값이고 세는 시간은 빠져 있다. 같은 재료에서 같은 물건이 나오지 않는다.

그리고 이 쪽이 하나 더 보탠다. **유도를 믿고 「내적은 PMI다」라고 적었다면 틀렸을 것이다.** 재어 보니 상관이 음수였고, 손으로 고정해야 비로소 +0.783이 되었다. 식이 묶는 것은 합이지 쪼개는 방식이 아니다.

[다음 쪽](05_pretrained.md)은 같은 GloVe를 **60억 단어**로 돌려 놓은 것을 내려받아 연다. 우리가 6,000편으로 만든 것과 같은 방법, 같은 식인데 데이터만 수천 배다. 그러고 나서 [6.4절](07_what_it_holds.md)이 둘을 맞대어 **무엇이 고쳐지고 무엇이 안 고쳐지는지**를 가른다.

---

## 연습문제

<div class="drillbox" markdown>

**연습문제 1.** <span class="diff easy" title="쉬움"></span> 이 쪽의 단어 동시 출현 행렬은 0이 아닌 성분이 3.5%다. 웨이트 $f$ 가 0.5를 넘는 성분은 그 가운데 0.7%다. 8,000×8,000 행렬에서 **GloVe가 실질적으로 보는 성분**은 몇 개인가.

</div>

??? success "풀이"

    0이 아닌 성분이 2,252,835개이고 그 가운데 $f > 0.5$ 인 성분이 0.7%이므로 약 **15,800개**다.

    전체 성분 $8{,}000^2 = 64{,}000{,}000$ 과 비교하면 **0.025%**다. 행렬 성분의 1만분의 2.5만 제대로 보고 64차원 벡터 8,000개를 정한다는 뜻이다.

    다만 $f$ 가 0.5 아래인 성분도 0은 아니므로 **아예 안 본다는 말은 아니다.** 웨이트가 작을 뿐이고, 수가 많아 합치면 영향이 남는다. 「실질적으로 본다」를 어디서 자르느냐에 따라 답이 달라지는 물음이다.

<div class="drillbox" markdown>

**연습문제 2.** <span class="diff med" title="중간"></span> 식 (8)에서 바이어스를 $b_i$ 하나만 두고 $\tilde b_j$ 를 없애면 무엇이 깨지는가. 논문이 $\tilde b_j$ 를 붙인 까닭을 식 (7)을 보고 말하라.

</div>

??? success "풀이"

    **대칭이 깨진다.**

    단어 동시 출현 행렬 $X$ 는 대칭이다($X_{ij} = X_{ji}$). 그러니 모델도 $i$ 와 $j$ 를 바꾸었을 때 같은 값을 내야 한다. $w_i^\top \tilde w_j$ 는 벡터 집합 둘을 함께 바꾸면($w \leftrightarrow \tilde w$) 보존되지만, $b_i$ 만 있으면

    $$w_i^\top \tilde w_j + b_i \neq w_j^\top \tilde w_i + b_j$$

    가 되어 왼쪽과 오른쪽이 다르다. $\tilde b_j$ 를 붙이면 양쪽 모두 $b_i + \tilde b_j$ 와 $b_j + \tilde b_i$ 가 되어, 두 집합을 함께 바꾸는 연산 아래 식이 같은 형태로 남는다.

    논문의 걸음도 그 순서다 — 식 (6)의 $\log(X_i)$ 를 $b_i$ 로 흡수시키니 대칭이 깨졌고, 「대칭을 회복하려 $\tilde b_k$ 를 하나 더 붙인다」고 적는다.

<div class="drillbox" markdown>

**연습문제 3.** <span class="diff hard" title="어려움"></span> 5절은 「로스가 묶는 것은 합 하나뿐이라 쪼개는 방식이 정해지지 않는다」고 했다. 그렇다면 **임의의** 쪼개기가 다 가능한가. 벡터가 64차원이라는 사실이 여기에 어떤 제약을 거는지 말하라.

</div>

??? success "풀이"

    **임의는 아니다.** 제약이 둘 있다.

    쪼개기를 바꾼다는 것은 어떤 $c_i$, $d_j$ 를 골라

    $$b_i \to b_i + c_i, \qquad \tilde b_j \to \tilde b_j + d_j, \qquad w_i^\top \tilde w_j \to w_i^\top \tilde w_j - c_i - d_j$$

    로 옮기는 것이다. 합은 그대로이니 로스도 그대로다. 그런데 **마지막 줄이 되려면 행렬 $[-c_i - d_j]_{ij}$ 가 $W \tilde W^\top$ 형태로 표현될 수 있어야 한다.**

    그 행렬은 열벡터 $-c$ 와 1벡터, 1벡터와 행벡터 $-d$ 로 만든 것이라 **랭크가 2 이하**다. 그런데 64차원 벡터가 만드는 $W \tilde W^\top$ 은 랭크가 많아야 64이므로, 거기에 랭크 2짜리를 얹은 것도 64차원 안에 들어가려면 **64차원 가운데 두 차원쯤을 이 용도에 내주어야** 한다. 곧 재배치는 가능하지만 공짜가 아니다 — 단어 사이의 관계를 담는 데 쓸 차원 둘을 바이어스 역할에 쓰는 대가를 치른다. 64 가운데 둘이라 그 대가가 작으니, 트레인이 그쪽으로 흘러갈 여지는 넉넉하다.

    제약은 다른 데서 온다. 쪼개기를 옮기면 내적이 바뀌고, 내적이 바뀌면 **벡터 사이의 코사인 거리도 바뀐다.** 그런데 이 쪽이 잰 바로는 세 경우의 이웃 목록이 거의 같았다. 로스가 자유롭게 두는 방향과 이웃 목록이 실제로 움직이는 방향이 일치하지 않는다는 뜻이고, 어느 쪼개기가 나올지는 **초기값과 AdaGrad의 경로**가 정한다.

    그러니 정확히 말하면 「쪼개기가 정해지지 않는다」가 아니라 **「로스가 정해 주지 않는다」**이다. 실제로 나오는 쪼개기는 하나뿐이고, 그것을 고른 것은 식이 아니라 최적화 과정이다.
