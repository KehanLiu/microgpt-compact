"""
Based on the masterpiece/art by Andrej Karpathy: http://karpathy.github.io/2026/02/12/microgpt/
This version explores how compact the code can be while staying readable,
and still covering LLM initialization, training, and inference.
@Kehan Liu
"""

import os, math, random
random.seed(42)  # Let there be order among chaos

# Let there be a Dataset `docs`: list[str] of documents (e.g. a list of names)
if not os.path.exists("input.txt"):
    import urllib.request
    url = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt"
    urllib.request.urlretrieve(url, "input.txt")
docs = [l.strip() for l in open("input.txt") if l.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Let there be a Tokenizer to translate strings to sequences of integers ("tokens") and back
uchars = sorted(set("".join(docs)))
BOS = len(uchars)
vocab_size = BOS + 1
print(f"vocab size: {vocab_size}")

# Let there be Autograd to recursively apply the chain rule through a computation graph
class Value:
    __slots__ = ("data", "grad", "_c", "_g")
    def __init__(self, data, c=(), g=()): self.data, self.grad, self._c, self._g = data, 0, c, g
    def __add__(self, o): o = o if isinstance(o, Value) else Value(o); return Value(self.data + o.data, (self, o), (1, 1))
    def __radd__(self, o): return self + o
    def __mul__(self, o): o = o if isinstance(o, Value) else Value(o); return Value(self.data * o.data, (self, o), (o.data, self.data))
    def __rmul__(self, o): return self * o
    def __pow__(self, o): return Value(self.data**o, (self,), (o * self.data ** (o - 1),))
    def __neg__(self): return self * -1
    def __sub__(self, o): return self + (-o)
    def __truediv__(self, o): return self * (o ** -1)
    def __rtruediv__(self, o): return o * (self ** -1)
    def log(self): return Value(math.log(self.data), (self,), (1 / self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def backward(self):
        topo, seen = [], set()
        def build(v):
            if v not in seen:
                seen.add(v); [build(ch) for ch in v._c]; topo.append(v)
        build(self); self.grad = 1
        for v in reversed(topo):
            for ch, lg in zip(v._c, v._g): ch.grad += lg * v.grad

# Initialize the parameters, to store the knowledge of the model
n_layer, n_embd, block_size, n_head = 1, 16, 16, 4
head_dim = n_embd // n_head
M = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
state_dict = {"wte": M(vocab_size, n_embd), "wpe": M(block_size, n_embd), "lm_head": M(vocab_size, n_embd)}
for i in range(n_layer):
    state_dict[f"layer{i}.attn_wq"] = M(n_embd, n_embd)
    state_dict[f"layer{i}.attn_wk"] = M(n_embd, n_embd)
    state_dict[f"layer{i}.attn_wv"] = M(n_embd, n_embd)
    state_dict[f"layer{i}.attn_wo"] = M(n_embd, n_embd)
    state_dict[f"layer{i}.mlp_fc1"] = M(4 * n_embd, n_embd)
    state_dict[f"layer{i}.mlp_fc2"] = M(n_embd, 4 * n_embd)
params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"num params: {len(params)}")

# Define the model architecture: a function mapping tokens and parameters to logits over what comes next
# Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU
lin = lambda x, w: [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]
soft = lambda logits: (lambda exps, total: [e / total for e in exps])(
    [(v - max(l.data for l in logits)).exp() for v in logits], sum((v - max(l.data for l in logits)).exp() for v in logits)
)
rms = lambda x: (lambda s: [xi * s for xi in x])(((sum(xi * xi for xi in x) / len(x) + 1e-5) ** -0.5))

def gpt(token_id, pos_id, keys, values):
    x = [t + p for t, p in zip(state_dict["wte"][token_id], state_dict["wpe"][pos_id])]
    x = rms(x)
    for li in range(n_layer):
        x_res = x; x = rms(x)
        q, k, v = (lin(x, state_dict[f"layer{li}.attn_w{c}"]) for c in "qkv")
        keys[li].append(k); values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            qh = q[hs:hs+head_dim]
            kh = [ki[hs:hs+head_dim] for ki in keys[li]]
            vh = [vi[hs:hs+head_dim] for vi in values[li]]
            att = soft([sum(qh[j] * kh[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(kh))])
            x_attn.extend([sum(att[t] * vh[t][j] for t in range(len(vh))) for j in range(head_dim)])
        x = [a + b for a, b in zip(lin(x_attn, state_dict[f"layer{li}.attn_wo"]), x_res)]
        x_res = x; x = rms(x)
        x = lin([xi.relu() for xi in lin(x, state_dict[f"layer{li}.mlp_fc1"])], state_dict[f"layer{li}.mlp_fc2"])
        x = [a + b for a, b in zip(x, x_res)]
    return lin(x, state_dict["lm_head"])

# Let there be Adam, the blessed optimizer and its buffers
lr, b1, b2, eps = 0.01, 0.85, 0.99, 1e-8
m, v = [0.0] * len(params), [0.0] * len(params)

# Repeat in sequence
num_steps = 1000
for step in range(num_steps):
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    losses = [(-soft(gpt(tokens[p], p, keys, values))[tokens[p + 1]].log()) for p in range(n)]
    loss = (1 / n) * sum(losses)
    loss.backward()
    for i, p in enumerate(params):
        m[i] = b1 * m[i] + (1 - b1) * p.grad
        v[i] = b2 * v[i] + (1 - b2) * p.grad ** 2
        p.data -= (lr * (1 - step / num_steps)) * (m[i] / (1 - b1 ** (step + 1))) / ((v[i] / (1 - b2 ** (step + 1))) ** 0.5 + eps)
        p.grad = 0
    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}", end="\r")

# Inference: may the model babble back to us
temperature = 0.5
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id, sample = BOS, []
    for pos_id in range(block_size):
        probs = soft([l / temperature for l in gpt(token_id, pos_id, keys, values)])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS: break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
