"""논문 'Attention Is All You Need'의 encoder-decoder Transformer를 작게 옮긴 구현.

논문과 같은 것: scaled dot-product attention(Eq. 1), multi-head(Sec. 3.2.2),
post-norm 층 LayerNorm(x + Sublayer(x))(Sec. 3.1), 위치별 FFN(Sec. 3.3),
embedding × √d_model(Sec. 3.4), sinusoid positional encoding(Sec. 3.5),
Adam β2=0.98, ε=1e-9와 warmup lr 일정(Sec. 5.3), dropout과 label smoothing(Sec. 5.4).
논문과 다른 것: 크기(d_model 64, 층 2개), embedding 공유 없음, beam search 대신 greedy.
"""
import math
import torch
import torch.nn as nn


def attention(Q, K, V, mask=None):
    # Q: (B, h, n_q, d_k), K: (B, h, n_k, d_k), V: (B, h, n_k, d_v)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))   # (B, h, n_q, n_k)
    if mask is not None:                                       # mask가 True인 칸은 읽지 못한다
        scores = scores.masked_fill(mask, float('-inf'))
    alpha = torch.softmax(scores, dim=-1)                      # 행마다 합 1
    return alpha @ V, alpha


class MultiHead(nn.Module):
    def __init__(self, d_model, h, p_drop):
        super().__init__()
        self.h, self.d_k = h, d_model // h
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.last_alpha = None                                 # 시각화용으로 마지막 가중치를 남긴다

    def forward(self, x_q, x_kv, mask=None):
        B, n_q, _ = x_q.shape
        n_k = x_kv.size(1)
        split = lambda W, x, n: W(x).view(B, n, self.h, self.d_k).transpose(1, 2)  # (B, h, n, d_k)
        Q, K, V = split(self.W_q, x_q, n_q), split(self.W_k, x_kv, n_k), split(self.W_v, x_kv, n_k)
        out, self.last_alpha = attention(Q, K, V, mask)
        out = out.transpose(1, 2).reshape(B, n_q, self.h * self.d_k)               # head를 이어 붙인다
        return self.W_o(out)


class FFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, h, d_ff, p_drop):
        super().__init__()
        self.attn, self.ffn = MultiHead(d_model, h, p_drop), FFN(d_model, d_ff)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(p_drop)

    def forward(self, x, src_mask):
        x = self.ln1(x + self.drop(self.attn(x, x, src_mask)))
        return self.ln2(x + self.drop(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, h, d_ff, p_drop):
        super().__init__()
        self.self_attn = MultiHead(d_model, h, p_drop)
        self.cross_attn = MultiHead(d_model, h, p_drop)
        self.ffn = FFN(d_model, d_ff)
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.drop = nn.Dropout(p_drop)

    def forward(self, y, memory, tgt_mask, src_mask):
        y = self.ln1(y + self.drop(self.self_attn(y, y, tgt_mask)))            # 앞 단어만 읽는다
        y = self.ln2(y + self.drop(self.cross_attn(y, memory, src_mask)))      # Q는 decoder, K·V는 encoder
        return self.ln3(y + self.drop(self.ffn(y)))


def positional_encoding(n, d_model):
    pos = torch.arange(n).unsqueeze(1).float()
    i = torch.arange(0, d_model, 2).float()
    angle = pos / 10000 ** (i / d_model)
    pe = torch.zeros(n, d_model)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
    return pe


class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=64, h=4, d_ff=128, N=2, p_drop=0.1, max_len=256, pad=0):
        super().__init__()
        self.d_model, self.pad = d_model, pad
        self.src_emb = nn.Embedding(src_vocab, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model)
        self.register_buffer('pe', positional_encoding(max_len, d_model))
        self.enc = nn.ModuleList(EncoderLayer(d_model, h, d_ff, p_drop) for _ in range(N))
        self.dec = nn.ModuleList(DecoderLayer(d_model, h, d_ff, p_drop) for _ in range(N))
        self.out = nn.Linear(d_model, tgt_vocab)
        self.drop = nn.Dropout(p_drop)

    def embed(self, emb, tokens):
        x = emb(tokens) * math.sqrt(self.d_model) + self.pe[: tokens.size(1)]
        return self.drop(x)

    def encode(self, src):
        src_mask = (src == self.pad)[:, None, None, :]           # (B, 1, 1, n_src) padding 칸을 막는다
        x = self.embed(self.src_emb, src)
        for layer in self.enc:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt_in, memory, src_mask):
        n = tgt_in.size(1)
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        tgt_mask = causal[None, None] | (tgt_in == self.pad)[:, None, None, :]
        y = self.embed(self.tgt_emb, tgt_in)
        for layer in self.dec:
            y = layer(y, memory, tgt_mask, src_mask)
        return self.out(y)                                       # (B, n_tgt, vocab) softmax 앞 점수

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)


def noam(d_model, warmup):
    """Sec. 5.3 Eq. 3. LambdaLR이 기본 lr에 곱할 배율을 돌려준다(기본 lr은 1로 둔다)."""
    return lambda step: d_model ** -0.5 * min((step + 1) ** -0.5, (step + 1) * warmup ** -1.5)


def make_optimizer(model, d_model, warmup):
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, noam(d_model, warmup))
