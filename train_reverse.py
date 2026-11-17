"""구현 점검: 숫자 열을 거꾸로 쓰는 과제. 답이 입력에 완전히 들어 있으므로 제대로 구현했다면 거의 다 맞힌다."""
import argparse, random
import torch
import torch.nn as nn
from transformer import Transformer, make_optimizer

PAD, BOS, EOS = 0, 1, 2           # 숫자 0~9는 token 3~12
V = 13
ap = argparse.ArgumentParser(); ap.add_argument('--no-pe', action='store_true'); args = ap.parse_args()
torch.manual_seed(0); random.seed(0)


def sample(n):
    src, tgt = [], []
    for _ in range(n):
        L = random.randint(5, 10)
        s = [random.randint(3, 12) for _ in range(L)]
        src.append(s + [PAD] * (10 - L))
        t = [BOS] + s[::-1] + [EOS]
        tgt.append(t + [PAD] * (12 - len(t)))
    return torch.tensor(src), torch.tensor(tgt)


@torch.no_grad()
def greedy(model, src, max_len=12):
    model.eval()
    memory, src_mask = model.encode(src)
    y = torch.full((src.size(0), 1), BOS)
    for _ in range(max_len - 1):
        logits = model.decode(y, memory, src_mask)[:, -1]
        y = torch.cat([y, logits.argmax(-1, keepdim=True)], dim=1)
    return y


model = Transformer(V, V, d_model=64, h=4, d_ff=128, N=2, p_drop=0.1)
if args.no_pe:                                            # 순서 정보를 지운다(Table 3 (E)와 비교해 볼 실험)
    model.pe.zero_()
opt, sched = make_optimizer(model, 64, warmup=400)
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
print('parameters', sum(p.numel() for p in model.parameters()))

for step in range(1, 3001):
    model.train()
    src, tgt = sample(64)
    logits = model(src, tgt[:, :-1])                       # decoder 입력은 한 칸 민 target
    loss = loss_fn(logits.reshape(-1, V), tgt[:, 1:].reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 500 == 0:
        src, tgt = sample(500)
        pred = greedy(model, src)
        ok = [(p[1:len(t) - 1] == t[1:len(t) - 1]).all().item()
              for p, t in zip(pred, [r[r != PAD] for r in tgt])]
        print(f'step {step:5d}  loss {loss.item():.3f}  lr {sched.get_last_lr()[0]:.2e}  '
              f'정확히 맞힌 문장 {sum(ok) / len(ok):.1%}')

src, _ = sample(1)
print('입력', [t - 3 for t in src[0].tolist() if t != PAD])
out = greedy(model, src)[0].tolist()[1:]
out = out[:out.index(EOS)] if EOS in out else out      # EOS 뒤 token은 버린다
print('출력', [t - 3 for t in out])

# 추가 점검: 새 문장 500개에서 EOS까지 출력이 정답과 길이, 숫자 구성(중복 포함), 순서까지 같은 비율
from collections import Counter
src, tgt = sample(500)
pred = greedy(model, src)
same_len = same_bag = exact = 0
for p, t in zip(pred.tolist(), tgt.tolist()):
    p = p[1:]
    p = p[:p.index(EOS)] if EOS in p else p
    t = [x for x in t[1:] if x not in (PAD, EOS)]
    same_len += len(p) == len(t)
    same_bag += Counter(p) == Counter(t)
    exact += p == t
print(f'길이 일치 {same_len / 5:.1f}%  숫자 구성 일치 {same_bag / 5:.1f}%  완전 일치 {exact / 5:.1f}%')
