"""A frozen Qwen that reads a walk instead of a place.

LooseQualia writes ONE spot into ONE slot ("a photograph of <spot>"), so what comes out is a function of the spot
alone and the earlier walk cannot matter. Here the last k spots of a walk are written into k consecutive slots
after block 8:

    Path: <p1> <p2> ... <pk>

    What is the last item on the path? / What is the path about? / What comes next on the path?

Blocks 9 and up can now attend from the last spot back to the earlier ones, so history CAN matter. Whether it
does, and how much, is what pathdep.py measures.

Everything else is LooseQualia's: a concept's state is the residual stream after block 8 at the last token of
"Item: <word>", and a spot is written there as the word mean plus a direction rescaled to the median word length.
"""
import re
import zlib

import numpy as np
import torch

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"   # the checkpoint the motor-circuit / taxonomy repos use
READ = 8                                                  # the block whose output is the landscape
NEUTRALS = (" thing", " something", " stuff")
ITEM = "Item:{w}\n\nWhat is the item above? Answer with one word."
FRAME = "Path:{slots}\n\n{q}"
QUESTIONS = {
    "end": "What is the last item on the path? Answer with one word.",
    "about": "What is the path about? Answer with one word.",
    "next": "What comes next on the path? Answer with one word.",
}
MARK = "SLOTSGOHERE"
PREFIX = "Answer:"


class _Stop(Exception):
    pass


def _hs(out):
    return out[0] if isinstance(out, (tuple, list)) else out


class Lm:
    def __init__(self, model, tok, device):
        self.model, self.tok, self.dev = model.eval(), tok, device
        self.layers = model.model.layers
        self.n = len(self.layers)
        self.read = min(READ, self.n - 2)
        self.dtype = next(model.parameters()).dtype
        self.d = model.config.hidden_size
        # where the last slot is read out after the walk has been written: later blocks only
        self.later = sorted({l for l in (self.n // 2, (3 * self.n) // 4, self.n - 1) if l > self.read})
        self.neutral = next((w for w in NEUTRALS if len(self.enc(w)) == 1), None)
        if self.neutral is None:
            raise SystemExit("STOP: no single-token neutral slot word")
        self.neutral_id = self.enc(self.neutral)[0]
        self._frames = {}

    # ------------------------------------------------------------------ prompts
    def enc(self, text):
        return list(self.tok.encode(text, add_special_tokens=False))

    def chat(self, user):
        if getattr(self.tok, "chat_template", None):
            msgs = [{"role": "user", "content": user}]
            try:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
            except TypeError:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = user + "\n"
        return text + PREFIX

    def _split(self, template, q=None):
        text = self.chat(template.format(slots=MARK, w=MARK, q=QUESTIONS.get(q, "")))
        i = text.index(MARK)
        return self.enc(text[:i]), self.enc(text[i + len(MARK):])

    def frame(self, k, q):
        """(ids, slot positions) for a k-slot path and question q. Slots hold the neutral token until written."""
        key = (k, q)
        if key not in self._frames:
            before, after = self._split(FRAME, q)
            ids = before + [self.neutral_id] * k + after
            self._frames[key] = (ids, list(range(len(before), len(before) + k)))
        return self._frames[key]

    def plain_ids(self, words, q):
        """The same frame with the words themselves as text (the sanity check that the frame works)."""
        before, after = self._split(FRAME, q)
        mid = []
        for w in words:
            mid += self.enc(" " + w.strip())
        return before + mid + after

    def first_token(self, word):
        return self.enc(" " + word.strip())[0]

    # ------------------------------------------------------------------ the landscape
    @torch.no_grad()
    def states(self, words, batch=128):
        """Block-READ state at the last token of "Item: <word>". float32 [n, d]. Stops at block READ."""
        before, _ = self._split(ITEM)
        seqs = [self.enc(" " + w.strip()) for w in words]
        out = np.zeros((len(seqs), self.d), np.float32)
        by_len = {}
        for i, s in enumerate(seqs):
            by_len.setdefault(len(s), []).append(i)
        got = {}

        def grab(m, i, o):
            got["h"] = _hs(o)[:, -1].float().cpu()
            raise _Stop
        hook = self.layers[self.read].register_forward_hook(grab)
        try:
            for rows in by_len.values():
                for s0 in range(0, len(rows), batch):
                    part = rows[s0:s0 + batch]
                    try:
                        self.model.model(input_ids=torch.tensor([before + seqs[i] for i in part], device=self.dev),
                                         use_cache=False)
                    except _Stop:
                        pass
                    out[part] = got["h"].numpy()
        finally:
            hook.remove()
        return out

    # ------------------------------------------------------------------ reading a walk
    @torch.no_grad()
    def run(self, V, q, batch=64):
        """V: raw vectors [n, k, d], written after block READ into the k slots of the path frame.
        Returns {"ans": [n, d] final (normed) hidden state at the answer position,
                 layer l: [n, d] the last slot's state after block l, for l in self.later}. float32 numpy."""
        V = np.asarray(V, np.float32)
        n, k, _ = V.shape
        ids, pos = self.frame(k, q)
        res = {"ans": np.zeros((n, self.d), np.float32)}
        res.update({l: np.zeros((n, self.d), np.float32) for l in self.later})
        cur, got = {}, {}

        def write(m, i, o):
            h = _hs(o).clone()
            h[:, pos] = cur["V"]
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

        def grabber(l):
            def grab(m, i, o):
                got[l] = _hs(o)[:, pos[-1]].float().cpu()
            return grab
        hooks = [self.layers[self.read].register_forward_hook(write)]
        hooks += [self.layers[l].register_forward_hook(grabber(l)) for l in self.later]
        try:
            for s in range(0, n, batch):
                part = V[s:s + batch]
                cur["V"] = torch.as_tensor(part, device=self.dev, dtype=self.dtype)
                x = torch.tensor([ids], device=self.dev).expand(len(part), -1)
                h = self.model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1]
                res["ans"][s:s + len(part)] = h.float().cpu().numpy()
                for l in self.later:
                    res[l][s:s + len(part)] = got[l].numpy()
        finally:
            for h in hooks:
                h.remove()
        return res

    @torch.no_grad()
    def run_plain(self, rows, batch=64):
        """rows: list of token-id lists (any lengths). Final normed hidden state at the last position. [n, d]"""
        out = np.zeros((len(rows), self.d), np.float32)
        by_len = {}
        for i, r in enumerate(rows):
            by_len.setdefault(len(r), []).append(i)
        for _, ix in by_len.items():
            for s in range(0, len(ix), batch):
                part = ix[s:s + batch]
                x = torch.tensor([rows[i] for i in part], device=self.dev)
                out[part] = self.model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1].float().cpu().numpy()
        return out

    # ------------------------------------------------------------------ from a hidden state to an answer
    @torch.no_grad()
    def logprobs(self, H):
        """Final normed hidden states [n, d] -> log-probabilities over the vocabulary (torch, on the device)."""
        H = torch.as_tensor(np.asarray(H, np.float32), device=self.dev, dtype=self.dtype)
        return torch.log_softmax(self.model.lm_head(H).float(), -1)

    def words_of(self, ids):
        return [self.tok.decode([int(i)]).strip() for i in ids]


def load(model_id=MODEL, revision=REVISION, device="auto", dtype="auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype == "auto":     # float32 keeps the batch-to-batch noise far below the effects being measured
        dtype = "float32"
    dt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    kw = {} if revision in (None, "", "none") else {"revision": revision}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt, **kw)
    return Lm(model.to(device), tok, device)


def tiny(vocab=3000, hidden=64, layers=12, seed=0):
    """A random tiny Qwen3 with a word-hash tokenizer: plumbing only, every number it gives is meaningless."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class Tok:
        chat_template = None
        pad_token_id = eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            out = []
            for piece in re.findall(r"\s*\S+|\s+", text):
                if piece.strip():
                    out.append(1 + zlib.crc32(piece.encode()) % (vocab - 1))
                elif piece:
                    out.append(1 + zlib.crc32(piece.encode()) % (vocab - 1))
            return out

        def decode(self, ids, skip_special_tokens=False):
            return "".join(f" t{int(i)}" for i in ids)

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4)
    return Lm(Qwen3ForCausalLM(cfg), Tok(), "cpu")
