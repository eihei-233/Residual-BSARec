"""BSARec (Shin et al., AAAI 2024) for ReChorus, plus history-conditioned mixing."""
import math
import copy
import torch
from torch import nn
from torch.nn import functional as F
from models.BaseModel import SequentialModel


def left_align_recent(items, lengths, width):
    """Convert ReChorus right padding to a fixed window with zeros on the left."""
    offsets = lengths[:, None] + torch.arange(-width, 0, device=items.device)
    return items.gather(1, offsets.clamp_min(0)).masked_fill(offsets < 0, 0)


class ResidualLogit(nn.Linear):
    """A bounded correction in log-odds space. The zero map recovers fixed BSARec."""
    def __init__(self, dim, base_logit, amplitude):
        if not math.isfinite(amplitude) or amplitude < 0:
            raise ValueError('gate_lambda must be finite and nonnegative')
        super().__init__(dim, 1)
        self.register_buffer('anchor', torch.tensor(base_logit))
        self.register_buffer('amplitude', torch.tensor(float(amplitude)))
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return self.anchor + self.amplitude * super().forward(x).tanh()


class Block(nn.Module):
    def __init__(self, d, heads, c, p, alpha):
        super().__init__()
        self.bins = c // 2 + 1
        self.heads = heads
        self.alpha = alpha
        self.sqrt_beta = nn.Parameter(torch.randn(1, 1, d))
        self.qkv = nn.Linear(d, 3*d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
        self.norm_f, self.norm_a, self.norm_out = [nn.LayerNorm(d, eps=1e-12) for _ in range(3)]
        self.drop = nn.Dropout(p)
        self.gate = None

    def frequency(self, x):
        z = torch.fft.rfft(x, dim=1, norm='ortho')
        z[:, self.bins:] = 0
        low = torch.fft.irfft(z, n=x.size(1), dim=1, norm='ortho')
        return low + self.sqrt_beta.square() * (x-low)

    def forward(self, x, bias, valid):
        b, n, d = x.shape
        freq = self.norm_f(x + self.drop(self.frequency(x)))
        q, k, v = self.qkv(x).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind()
        logits = q @ k.transpose(-2,-1) / math.sqrt(q.size(-1)) + bias
        ctx = self.drop(logits.softmax(-1)) @ v
        attn = self.norm_a(x + self.drop(self.proj(ctx.transpose(1,2).reshape(b,n,d))))
        if self.gate is None:
            a = x.new_full((b,1,1), self.alpha)
        elif isinstance(self.gate, nn.Parameter):
            a = self.gate.sigmoid().expand(b,1,1)
        else:
            pooled = (x*valid).sum(1) / valid.sum(1).clamp_min(1)
            a = self.gate(pooled).sigmoid().unsqueeze(1)
        y = a*freq + (1-a)*attn
        return self.norm_out(y + self.drop(self.ff(y))), a.flatten()


class BSARec(SequentialModel):
    reader, runner = 'SeqReader', 'BaseRunner'
    extra_log_args = ['emb_size','num_layers','num_heads','alpha','c','fusion','objective','gate_lambda']

    @staticmethod
    def parse_model_args(parser):
        SequentialModel.parse_model_args(parser)
        for key, val in dict(emb_size=64,num_layers=2,num_heads=4,c=9,alpha=0.3).items():
            parser.add_argument('--'+key, type=type(val), default=val)
        parser.add_argument('--fusion', choices=['fixed','global','adaptive','residual'], default='fixed')
        parser.add_argument('--gate_lambda',type=float,default=0.5)
        parser.add_argument('--objective', choices=['ce','bpr'], default='ce')
        parser.set_defaults(history_max=50,dropout=0.5)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        d, n = args.emb_size, self.history_max
        if min(d,n,args.num_heads,args.num_layers) < 1 or d % args.num_heads or not 1 <= args.c <= n:
            raise ValueError('Check dimensions, heads, depth, history_max and c')
        if not 0 <= args.alpha <= 1 or (args.fusion!='fixed' and args.alpha in (0,1)):
            raise ValueError('Learned gates require 0 < alpha < 1')
        self.objective = args.objective
        self.i_embeddings = nn.Embedding(self.item_num, d, padding_idx=0)
        self.position = nn.Embedding(n,d)
        self.norm = nn.LayerNorm(d, eps=1e-12)
        self.drop = nn.Dropout(self.dropout)
        self.register_buffer('index', torch.arange(n), persistent=False)
        self.register_buffer('causal', torch.ones(n,n,dtype=torch.bool).tril(),persistent=False)
        proto = Block(d,args.num_heads,args.c,self.dropout,args.alpha)
        self.blocks = nn.ModuleList(copy.deepcopy(proto) for _ in range(args.num_layers))
        for m in self.modules():
            if isinstance(m,(nn.Linear,nn.Embedding)):
                nn.init.normal_(m.weight,std=0.02)
                if isinstance(m,nn.Linear):
                    nn.init.zeros_(m.bias)
        # Install gates after initialization so that paired runs start identically.
        for layer in self.blocks:
            if args.fusion != 'fixed':
                bias = math.log(args.alpha/(1-args.alpha))
                if args.fusion == 'residual':
                    layer.gate = ResidualLogit(d, bias, getattr(args,'gate_lambda',0.5))
                elif args.fusion == 'adaptive':
                    layer.gate = nn.Linear(d,1)
                    nn.init.zeros_(layer.gate.weight)
                    nn.init.constant_(layer.gate.bias,bias)
                else:
                    layer.gate = nn.Parameter(torch.tensor(bias))

    def encode(self, ids):
        x = self.drop(self.norm(self.i_embeddings(ids)+self.position(self.index)))
        valid = ids.ne(0)
        allowed = self.causal & valid[:,None,None,:]
        bias = (~allowed).to(x.dtype)*-10000.
        gates = []
        for block in self.blocks:
            x, a = block(x, bias, valid.unsqueeze(-1))
            gates.append(a)
        return x, torch.stack(gates,1)

    def forward(self, feed_dict):
        ids = left_align_recent(feed_dict['history_items'],feed_dict['lengths'],self.history_max)
        hidden, gates = self.encode(ids)
        h, candidates = hidden[:,-1], feed_dict['item_id']
        out = {'gates':gates}
        if feed_dict.get('full_catalog',False) or (self.training and self.objective=='ce'):
            out['logits'] = F.linear(h,self.i_embeddings.weight)
            out['target'] = candidates[:,0]
            out['prediction'] = out['logits'].gather(1,candidates)
        else:
            out['prediction'] = (h[:,None]*self.i_embeddings(candidates)).sum(-1)
        return out

    def loss(self,out_dict):
        if self.objective=='ce':
            return F.cross_entropy(out_dict['logits'],out_dict['target'])
        return super().loss(out_dict)

