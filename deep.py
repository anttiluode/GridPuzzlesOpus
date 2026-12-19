"""Depth 3 and the random-encoder control.

Does a frozen model's geometry rank three-step grid programs well enough to beat brute force, and is that
pretrained knowledge or just the geometry of any big network? Arms on the same puzzles and one budget:

  pixels        hand-made colour/occupancy features (CPU)
  qwen          Qwen3-1.7B, residual stream after block 8 (pretrained)
  qwen_random   the same architecture and block, random weights (the control)
  blind         a fixed order, no encoder
  random        a random order, no encoder
  *_shuffled    each encoder's ranking with the tool names permuted (is it the geometry or the labels?)
  exhaustive    try every program in fixed order with no budget, and time it (the honest cost baseline)

Every task is depth 3 from the solver's side: a three-step program over the visible tools fits the three
example pairs and no shorter one does. Only the judge sees the two held-out test pairs.

  python3.13 deep.py                     # full run on the GPU, results to runs/<time>/
  python3.13 deep.py --tiny --tasks 6    # plumbing only: tiny random model, no download, says nothing about Qwen
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np

from grids import PRIMS, make_task, random_grid, run_program


# ---------------------------------------------------------------- tools bound to visible colours

def bind_colours(train):
    """Enumerate arguments from colours visible in the examples. Never inspect a hidden program."""
    before, after = ({c for pair in train for row in pair[i] for c in row if c} for i in (0, 1))
    steps = {}
    for name, (arity, _) in PRIMS.items():
        if not arity:
            params = [()]
        elif arity == 1:
            params = [(x,) for x in sorted(after if name == 'border' else before)]
        else:
            params = [(x, y) for x in sorted(before) for y in sorted(after if name == 'recolor' else before)
                      if x != y and (name != 'swap' or x < y)]
        for p in params:
            steps[name + (str(p) if p else '')] = (name, p)

    def apply(name, grids):
        out = []
        for g in grids:
            r = run_program([steps[name]], g)
            out.append(r if r and r[0] and len(r) <= 30 and len(r[0]) <= 30 else None)
        return out
    return list(steps), apply


# ---------------------------------------------------------------- exhaustive brute force

def exhaustive(train, names, apply, depth=3):
    """Fixed order, depth by depth. Returns the first fitting chain, how many checks it took, and seconds."""
    tic = time.perf_counter()
    current, target = map(list, zip(*train))
    layer = [((), current)]
    checks = 0
    for d in range(1, depth + 1):
        nxt = []
        for chain, grids in layer:
            for name in names:
                if chain and chain[-1] == name:
                    continue
                out = apply(name, grids)
                checks += 1
                if out == target:
                    return dict(chain=list(chain + (name,)), checks=checks, seconds=time.perf_counter() - tic)
                if d < depth and all(o is not None for o in out) and out != grids:
                    nxt.append((chain + (name,), out))
        layer = nxt
    return dict(chain=[], checks=checks, seconds=time.perf_counter() - tic)


def depth3_tasks(seed, count):
    """Tasks that need three steps from the solver's side. Rejected tasks are counted, not hidden."""
    rng = random.Random(seed)
    tasks, rejected = [], dict(shorter_fits=0, not_expressible=0)
    while len(tasks) < count:
        t = make_task(rng, 3)
        names, apply = bind_colours(t['train'])
        short = exhaustive(t['train'], names, apply, depth=2)
        if short['chain']:
            rejected['shorter_fits'] += 1
            continue
        full = exhaustive(t['train'], names, apply, depth=3)
        if not full['chain']:
            rejected['not_expressible'] += 1
            continue
        t['id'] = str(len(tasks) + 1)
        tasks.append(t)
    return tasks, rejected


# ---------------------------------------------------------------- encoders

def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


class Pixels:
    """CPU features: colour one-hot at a 6x6 grid of relative positions, plus log height and width."""
    name = 'pixels'
    batches = 0

    def encode(self, grids):
        rows = []
        for grid in grids:
            a = np.asarray(grid)
            h, w = a.shape
            y, x = (np.arange(6) + .5) / 6, (np.arange(6) + .5) / 6
            sample = a[np.ix_((y * h).astype(int), (x * w).astype(int))]
            rows.append(np.r_[np.eye(10)[sample].ravel(), 4 * np.log([h, w])])
        return np.asarray(rows, dtype=np.float32)

    def close(self):
        pass


class CharTok:
    """Tiny tokenizer for the plumbing model only."""
    pad_token_id = 0

    def __call__(self, texts, padding=True, return_tensors='pt'):
        import torch
        ids = [[min(ord(c), 255) + 1 for c in t] for t in texts]
        n = max(map(len, ids))
        mask = [[1] * len(r) + [0] * (n - len(r)) for r in ids]
        ids = [r + [0] * (n - len(r)) for r in ids]

        class B(dict):
            __getattr__ = dict.__getitem__

            def to(self, d):
                return B({k: v.to(d) for k, v in self.items()})
        return B(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))


class Residual:
    """Residual stream after a zero-based block, read on the last real token of each grid text."""

    def __init__(self, kind, model, block, seed, device=None):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = kind
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        if kind == 'tiny':
            from transformers import Qwen3Config
            cfg = Qwen3Config(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512)
            torch.manual_seed(seed)
            self.model = AutoModelForCausalLM.from_config(cfg).to(self.device, dtype).eval()
            self.tok = CharTok()
            block = 0
        else:
            self.tok = AutoTokenizer.from_pretrained(model)
            if self.tok.pad_token_id is None:
                self.tok.pad_token = self.tok.eos_token
            if kind == 'qwen':
                self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.device).eval()
            else:  # qwen_random: same config, fresh weights from the library's own initializer
                cfg = AutoConfig.from_pretrained(model)
                torch.manual_seed(seed)
                with torch.device(self.device):
                    self.model = AutoModelForCausalLM.from_config(cfg).to(dtype).eval()
        layers = self.model.config.num_hidden_layers
        if not 0 <= block < layers - 1:
            raise ValueError('Choose a block before the final normalization')
        self.block = block
        self.cache = {}
        self.batches = 0
        gpu = torch.cuda.get_device_name(0) if self.device == 'cuda' else ''
        print(f'{kind}: {model if kind != "tiny" else "tiny random Qwen3"} block {block} on {self.device} {gpu}',
              flush=True)

    def encode(self, grids):
        texts = ['Grid\n' + '\n'.join(' '.join(map(str, r)) for r in g) + '\nEnd' for g in grids]
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            self.cache.update(zip(missing, self._batch(missing)))
        return np.stack([self.cache[t] for t in texts])

    def _batch(self, texts):
        torch = self.torch
        rows = []
        with torch.inference_mode():
            for i in range(0, len(texts), 8):
                self.batches += 1
                batch = self.tok(texts[i:i + 8], padding=True, return_tensors='pt').to(self.device)
                idx = batch['attention_mask'].size(1) - 1 - batch['attention_mask'].flip(1).long().argmax(1)
                out = self.model.model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                       use_cache=False, output_hidden_states=True)
                h = out.hidden_states[self.block + 1]
                rows.append(h[torch.arange(len(idx), device=h.device), idx].float().cpu().numpy())
                del out, h
        return np.concatenate(rows)

    def close(self):
        del self.model
        gc.collect()
        if self.device == 'cuda':
            self.torch.cuda.empty_cache()


# ---------------------------------------------------------------- the atlas (GridPuzzles navigator, unchanged idea)

class Atlas:
    """Estimate each tool's local displacement from its effect on independent probe grids."""

    def __init__(self, encoder, names, apply, seed, count):
        self.encoder = encoder
        rng = random.Random(seed)
        probes = [random_grid(rng, rng.sample(range(1, 10), 3)) for _ in range(count)]
        self.base = encoder.encode(probes)
        self.origin = self.base.mean(0)
        self.keys = self.normalize(self.base - self.origin)
        self.effects, self.valid = {}, {}
        for name in names:
            outputs = apply(name, probes)
            valid = np.array([o is not None for o in outputs])
            self.valid[name] = valid
            delta = np.zeros_like(self.base)
            if valid.any():
                delta[valid] = encoder.encode([o for o in outputs if o is not None]) - self.base[valid]
            self.effects[name] = delta

    @staticmethod
    def normalize(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    def predict(self, current):
        sim = self.normalize(current - self.origin) @ self.keys.T
        weights = np.exp(5 * sim)
        out = {}
        for name, effect in self.effects.items():
            w = weights * self.valid[name]
            w /= np.maximum(w.sum(1, keepdims=True), 1e-8)
            out[name] = unit((w @ effect).ravel())
        return out


# ---------------------------------------------------------------- one search procedure for every arm

def search(train, names, apply, order, budget, k2, beam, seed, atlas=None, mapping=None):
    """Depth 1: try every tool. Depth 2: try the arm's best k2 pairs. Keep `beam` reached states.
    Depth 3: extend the beam in the arm's order until the budget is spent. Every execution is one check.
    order: 'blind' (fixed), 'random', or 'ranked' (needs atlas; mapping permutes names for the shuffled control)."""
    rng = random.Random(seed)
    current, target = map(list, zip(*train))
    checks, tried = 0, []
    enc = atlas.encoder if atlas else None
    if order == 'ranked':
        start, end = np.split(enc.encode(current + target), 2)
        goal = unit((end - start).ravel())
    fixed = list(names)
    if order == 'random':
        rng.shuffle(fixed)

    def rank(states):
        """Candidates (score, chain, grids) extending each state, best first."""
        cands = []
        for chain, grids in states:
            if order == 'ranked':
                pos = enc.encode(grids)
                pred = atlas.predict(pos)
                forward = unit((end - pos).ravel())
            for i, name in enumerate(fixed):
                if chain and chain[-1] == name:
                    continue
                if order == 'ranked':
                    s = float(pred[mapping.get(name, name) if mapping else name] @ forward)
                elif order == 'random':
                    s = rng.random()
                else:
                    s = -i
                cands.append((s, chain + (name,), grids))
        if order == 'blind':
            return cands  # already fixed order, state by state
        return sorted(cands, key=lambda c: -c[0])

    def run(cands, limit):
        nonlocal checks
        reached = []
        for _, chain, grids in cands[:limit]:
            if checks >= budget:
                break
            out = apply(chain[-1], grids)
            checks += 1
            tried.append(list(chain))
            if out == target:
                return chain, reached
            if all(o is not None for o in out) and out != grids:
                reached.append((chain, out))
        return None, reached

    found, level1 = run(rank([((), current)]), len(names))
    if not found and level1:
        found, level2 = run(rank(level1), k2)
        if not found and level2:
            if order == 'ranked':  # keep states whose actual position moved most toward the target
                pos = np.stack([enc.encode(g).ravel() for _, g in level2])
                score = (pos - start.ravel()) @ goal - 0.5 * np.linalg.norm(pos - end.ravel(), axis=1)
                level2 = [level2[i] for i in np.argsort(-score)]
            elif order == 'random':
                rng.shuffle(level2)
            found, _ = run(rank(level2[:beam]), budget)
    return dict(chain=list(found) if found else [], checks=checks, first=tried[:3])


def judge(chain, test, apply):
    if not chain:
        return False
    grids, target = map(list, zip(*test))
    for name in chain:
        grids = apply(name, grids)
        if any(g is None for g in grids):
            return False
    return grids == target


# ---------------------------------------------------------------- the run

def evaluate(args, tasks, encoder_kind):
    """Run every arm that uses this encoder (or none) over all tasks."""
    if encoder_kind == 'none':
        enc = None
    elif encoder_kind == 'pixels':
        enc = Pixels()
    else:
        enc = Residual(encoder_kind, args.model, args.block, args.seed)
    rows = []
    calib = 0.0
    for i, t in enumerate(tasks):
        names, apply = bind_colours(t['train'])
        row = dict(id=t['id'], tools=len(names))
        if enc is None:
            arms = [('blind', 'blind', None, None), ('random', 'random', None, None)]
            atlas = None
        else:
            if hasattr(enc, 'cache'):
                enc.cache.clear()
            tic = time.perf_counter()
            atlas = Atlas(enc, names, apply, args.seed + 100000 + i, args.probes)
            row['calibration_s'] = time.perf_counter() - tic
            calib += row['calibration_s']
            perm = list(names)
            random.Random(args.seed + i).shuffle(perm)
            arms = [(enc.name, 'ranked', atlas, None),
                    (enc.name + '_shuffled', 'ranked', atlas, dict(zip(names, perm)))]
        for label, order, atl, mapping in arms:
            tic = time.perf_counter()
            res = search(t['train'], names, apply, order, args.budget, args.k2, args.beam, args.seed + i, atl, mapping)
            res['seconds'] = time.perf_counter() - tic
            res['right'] = judge(res['chain'], t['test'], apply)
            row[label] = res
        rows.append(row)
        if (i + 1) % 10 == 0 or i + 1 == len(tasks):
            done = {k: sum(r[k]['right'] for r in rows) for k in rows[0] if isinstance(rows[0][k], dict)}
            print(f'  {encoder_kind}: {i + 1}/{len(tasks)}  solved so far {done}', flush=True)
    if enc is not None:
        enc.close()
    return rows, calib


BUDGETS = (40, 60, 100, 150, 200, 300)


def summarize(data):
    tasks = data['tasks']
    arms = {}
    for kind, block in data['encoders'].items():
        for row in block['rows']:
            for k, v in row.items():
                if isinstance(v, dict):
                    arms.setdefault(k, []).append(v)
    ex = [t['exhaustive'] for t in tasks]
    s = {}
    for k, runs in arms.items():
        s[k] = dict(right=sum(r['right'] for r in runs),
                    wrong_fit=sum(bool(r['chain']) and not r['right'] for r in runs),
                    checks=sum(r['checks'] for r in runs), seconds=round(sum(r['seconds'] for r in runs), 2),
                    curve={b: sum(r['right'] and r['checks'] <= b for r in runs) for b in BUDGETS})
    s['exhaustive'] = dict(right=sum(e['right'] for e in ex), wrong_fit=sum(bool(e['chain']) and not e['right'] for e in ex),
                           checks=sum(e['checks'] for e in ex), seconds=round(sum(e['seconds'] for e in ex), 2),
                           median_checks=float(np.median([e['checks'] for e in ex])),
                           curve={b: sum(e['right'] and e['checks'] <= b for e in ex) for b in BUDGETS})
    for kind, block in data['encoders'].items():
        if kind in s:
            s[kind]['calibration_s'] = round(block['calibration_s'], 1)
    # Agreement on the first depth-3 move is not recorded; agreement on which puzzles get solved is.
    solved = {k: {r['id'] for kind, b in data['encoders'].items() for r in b['rows'] if k in r and r[k]['right']}
              for k in arms}
    data['summary'] = s
    data['solved_sets'] = {k: sorted(v, key=int) for k, v in solved.items()}
    return s


def write_report(out, data):
    s = data['summary']
    order = [k for k in ('qwen', 'qwen_random', 'pixels', 'qwen_shuffled', 'qwen_random_shuffled', 'pixels_shuffled',
                         'blind', 'random', 'tiny', 'tiny_shuffled', 'exhaustive') if k in s]
    n = len(data['tasks'])
    st = data['settings']
    L = [f"# Depth 3 and the random-encoder control — run {out.name}", '',
         f"{n} depth-3 tasks (seed {st['seed']}), ~{int(np.mean([t['tools'] for t in data['tasks']]))} tools per task, "
         f"budget {st['budget']} checks (depth 1 all, depth 2 best {st['k2']}, beam {st['beam']}), "
         f"{st['probes']} calibration probes per task, block {0 if st['tiny'] else st['block']}{' (tiny plumbing model: says nothing about Qwen)' if st['tiny'] else ''}.", '',
         f"Task filter: rejected {data['rejected']['shorter_fits']} where a shorter program fits, "
         f"{data['rejected']['not_expressible']} not expressible in the visible tools.", '',
         '## Solved on held-out test pairs, by checks allowed', '',
         '| arm | ' + ' | '.join(str(b) for b in BUDGETS) + ' | fit-but-wrong | encoder calibration s | search s |',
         '|---|' + '---:|' * (len(BUDGETS) + 3)]
    for k in order:
        r = s[k]
        cal = r.get('calibration_s', '')
        L.append(f"| {k} | " + ' | '.join(str(r['curve'][b]) for b in BUDGETS) +
                 f" | {r['wrong_fit']} | {cal} | {r['seconds']} |")
    e = s['exhaustive']
    L += ['', f"Exhaustive brute force (no budget): {e['right']}/{n} right, median {e['median_checks']:.0f} checks "
              f"to the first fitting program, {e['seconds']} s for all tasks on this CPU.", '',
          '## How to read it', '',
          '- **qwen vs qwen_random** is the question: same architecture, block, text, atlas and search. '
          'Only the weights differ. If they tie, the ranking comes from geometry, not pretraining.',
          '- ***_shuffled** keeps each encoder\'s geometry but swaps tool names. It should collapse.',
          '- **exhaustive** is the cost baseline. A ranker is only worth its calibration seconds if checks are '
          'expensive; its number of checks is what a ranker must beat.',
          '- fit-but-wrong: the program fits all three examples and fails the test pairs (underdetermination).', '']
    (out / 'report.md').write_text('\n'.join(L), encoding='utf8')
    # A small HTML page with the curve.
    colours = dict(qwen='#d4553a', qwen_random='#3a7bd4', pixels='#2a9d5c', blind='#888', random='#bbb',
                   qwen_shuffled='#e8a796', qwen_random_shuffled='#9dbbe8', pixels_shuffled='#9ad1b0',
                   exhaustive='#000', tiny='#d4553a', tiny_shuffled='#e8a796')
    W, H, P = 640, 320, 40
    xs = lambda b: P + (W - 2 * P) * BUDGETS.index(b) / (len(BUDGETS) - 1)
    ys = lambda v: H - P - (H - 2 * P) * v / max(n, 1)
    svg = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px">',
           f'<line x1="{P}" y1="{H-P}" x2="{W-P}" y2="{H-P}" stroke="currentColor" opacity=".4"/>',
           f'<line x1="{P}" y1="{P}" x2="{P}" y2="{H-P}" stroke="currentColor" opacity=".4"/>']
    for b in BUDGETS:
        svg.append(f'<text x="{xs(b)}" y="{H-P+16}" font-size="11" text-anchor="middle" fill="currentColor">{b}</text>')
    svg.append(f'<text x="{P-6}" y="{P+4}" font-size="11" text-anchor="end" fill="currentColor">{n}</text>')
    svg.append(f'<text x="{W/2}" y="{H-6}" font-size="11" text-anchor="middle" fill="currentColor">checks allowed</text>')
    for k in order:
        pts = ' '.join(f'{xs(b):.1f},{ys(s[k]["curve"][b]):.1f}' for b in BUDGETS)
        dash = ' stroke-dasharray="4 3"' if 'shuffled' in k or k in ('blind', 'random') else ''
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{colours.get(k, "#666")}" stroke-width="2"{dash}>'
                   f'<title>{k}</title></polyline>')
    svg.append('</svg>')
    legend = ''.join(f'<span style="margin-right:14px"><b style="color:{colours.get(k, "#666")}">━</b> {k}</span>'
                     for k in order)
    table = '\n'.join(L)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Depth 3 control</title><style>body{{font:15px/1.5 system-ui;max-width:760px;margin:24px auto;padding:0 16px;
background:#fbfaf7;color:#222}}@media(prefers-color-scheme:dark){{body{{background:#161616;color:#ddd}}}}
pre{{white-space:pre-wrap;font-size:13px}}</style></head><body>
<h1>Depth 3 and the random-encoder control</h1><p>Puzzles solved (held-out test pairs) by checks allowed.</p>
{''.join(svg)}<p style="font-size:13px">{legend}</p><pre>{table.replace('<', '&lt;')}</pre></body></html>"""
    (out / 'report.html').write_text(html, encoding='utf8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tasks', type=int, default=60)
    ap.add_argument('--seed', type=int, default=909)
    ap.add_argument('--budget', type=int, default=300)
    ap.add_argument('--k2', type=int, default=24, help='depth-2 pairs tried')
    ap.add_argument('--beam', type=int, default=12, help='depth-2 states extended to depth 3')
    ap.add_argument('--probes', type=int, default=24)
    ap.add_argument('--model', default='Qwen/Qwen3-1.7B')
    ap.add_argument('--block', type=int, default=8)
    ap.add_argument('--encoders', default='pixels,qwen,qwen_random')
    ap.add_argument('--tiny', action='store_true', help='plumbing only: a tiny random model, no download')
    args = ap.parse_args()
    kinds = ['none', 'pixels', 'tiny'] if args.tiny else ['none'] + args.encoders.split(',')
    out = Path('runs') / (time.strftime('%Y%m%d-%H%M%S') + ('_tiny' if args.tiny else ''))
    out.mkdir(parents=True, exist_ok=True)
    print('Making depth-3 tasks...', flush=True)
    tasks, rejected = depth3_tasks(args.seed, args.tasks)
    for t in tasks:
        names, apply = bind_colours(t['train'])
        e = exhaustive(t['train'], names, apply, depth=3)
        e['right'] = judge(e['chain'], t['test'], apply)
        t['exhaustive'] = e
        t['tools'] = len(names)
    print(f'{len(tasks)} tasks; rejected {rejected}', flush=True)
    data = dict(settings=vars(args), rejected=rejected,
                tasks=[dict(id=t['id'], family=t['family'], tools=t['tools'], train=t['train'], test=t['test'],
                            exhaustive=t['exhaustive']) for t in tasks], encoders={})
    for kind in kinds:
        print(f'Arms for encoder: {kind}', flush=True)
        rows, calib = evaluate(args, tasks, kind)
        data['encoders'][kind] = dict(rows=rows, calibration_s=calib)
        summarize(data)
        (out / 'results.json').write_text(json.dumps(data), encoding='utf8')  # saved after each encoder
        write_report(out, data)
    print((out / 'report.md').read_text(encoding='utf8'))
    print('Open', out / 'report.html')


if __name__ == '__main__':
    main()
