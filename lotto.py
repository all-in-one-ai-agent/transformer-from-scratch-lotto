"""로또 6/45 다음 회차 번호 예측 실험.

encoder는 지난 K회차 번호를 읽고, decoder는 다음 회차 번호 6개를 작은 수부터 한 개씩 생성한다.
진짜 추첨 결과로 하려면 --csv 파일(열: 회차,n1,n2,n3,n4,n5,n6)을 준다.
파일이 없으면 공정한 추첨을 흉내 낸 무작위 data(45개 중 6개 비복원 추출)를 쓴다.

판단 기준: 지난 회차를 보지 못하는 model과 비교한다(ablation).
- 같은 구조와 설정의 model을 두 번 학습한다. 하나는 지난 K회차를 읽고, 하나는 encoder 입력을 SEP로 채워 아무것도 읽지 못한다.
- 지난 회차에 다음 회차를 알려 주는 정보가 있다면 앞 model의 검증 loss가 더 낮아야 한다.
- 맞힌 개수: 무작위로 6개를 골라도 평균 6 × 6 / 45 = 0.8개를 맞힌다.
"""
import argparse, csv, math, random
import torch
import torch.nn as nn
from transformer import Transformer, make_optimizer

PAD, BOS, EOS, SEP = 0, 1, 2, 3           # 번호 1~45는 token 4~48
V = 49
tok = lambda n: n + 3
p = argparse.ArgumentParser()
p.add_argument('--csv'); p.add_argument('--draws', type=int, default=1200)
p.add_argument('--K', type=int, default=10); p.add_argument('--steps', type=int, default=3000)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
torch.manual_seed(args.seed); random.seed(args.seed)

if args.csv:
    with open(args.csv, encoding='utf-8') as f:
        rows = [r for r in csv.reader(f) if r and r[0].strip().isdigit()]
    draws = [sorted(int(x) for x in r[1:7]) for r in sorted(rows, key=lambda r: int(r[0]))]
    print('실제 추첨', len(draws), '회차')
else:
    draws = [sorted(random.sample(range(1, 46), 6)) for _ in range(args.draws)]
    print('무작위 추첨', len(draws), '회차')


def example(i):                                  # i회차를 맞히는 학습 예시 하나
    src = []
    for d in draws[i - args.K:i]:
        src += [tok(n) for n in d] + [SEP]
    return src, [BOS] + [tok(n) for n in draws[i]] + [EOS]


idx = list(range(args.K, len(draws)))
n_val = 200                                      # 가장 최근 200회차를 검증용으로 떼어 둔다(시간순)
train_idx, val_idx = idx[:-n_val], idx[-n_val:]
batch = lambda ids: tuple(torch.tensor(x) for x in zip(*[example(i) for i in ids]))
Xv, Yv = batch(val_idx)



def run(history):
    """history=False면 encoder 입력을 SEP로 채워 지난 회차를 가린다."""
    torch.manual_seed(args.seed); random.seed(args.seed)
    hide = (lambda X: torch.full_like(X, SEP)) if not history else (lambda X: X)
    model = Transformer(V, V, d_model=64, h=4, d_ff=128, N=2, p_drop=0.1, max_len=128)
    opt, sched = make_optimizer(model, 64, warmup=400)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    nll = nn.CrossEntropyLoss()                   # 비교에는 label smoothing 없는 loss를 쓴다
    Xt, Yt = batch(train_idx[:500])

    @torch.no_grad()
    def predict(src):
        """작은 번호부터 greedy로 6개를 고른다. 이미 고른 번호 이하의 번호는 막는다."""
        model.eval()
        memory, src_mask = model.encode(src)
        y = torch.full((src.size(0), 1), BOS)
        for _ in range(6):
            logits = model.decode(y, memory, src_mask)[:, -1].clone()
            last = y[:, -1:]
            floor = torch.where(last == BOS, torch.full_like(last, SEP), last)
            logits[torch.arange(V)[None] <= floor] = float('-inf')
            y = torch.cat([y, logits.argmax(-1, keepdim=True)], 1)
        return y[:, 1:]

    @torch.no_grad()
    def evaluate(X, Y):
        model.eval()
        l = nll(model(hide(X), Y[:, :-1]).reshape(-1, V), Y[:, 1:].reshape(-1)).item()
        pred = predict(hide(X))
        hits = [len(set(a.tolist()) & set(b.tolist())) for a, b in zip(pred, Y[:, 1:7])]
        return l, sum(hits) / len(hits), pred

    best = (float('inf'), 0, 0)
    print('지난 회차를 읽는 model' if history else '지난 회차를 가린 model')
    for step in range(1, args.steps + 1):
        model.train()
        X, Y = batch(random.sample(train_idx, 64))
        loss = loss_fn(model(hide(X), Y[:, :-1]).reshape(-1, V), Y[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0:
            tl, _, _ = evaluate(Xt, Yt)
            vl, hit, pred = evaluate(Xv, Yv)
            best = min(best, (vl, step, hit))
            if step % 500 == 0:
                print(f'  step {step:5d}  학습 loss {tl:.3f}  검증 loss {vl:.3f}  검증 평균 적중 {hit:.2f}개')
    print(f'  가장 낮은 검증 loss {best[0]:.3f} (step {best[1]}, 그때 평균 적중 {best[2]:.2f}개)')
    return best, pred


print('무작위로 고를 때 기대 적중 0.80개')
best_h, pred = run(history=True)
best_n, _ = run(history=False)
print(f'검증 loss 차이(읽는 model − 가린 model) {best_h[0] - best_n[0]:+.3f}')
print('검증 마지막 회차 예측', [t - 3 for t in pred[-1].tolist()], '실제', [t - 3 for t in Yv[-1, 1:7].tolist()])
