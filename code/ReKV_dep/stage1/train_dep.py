"""
线A 第 1 阶段：依赖对比 LoRA 微调（LLaVA-OV-7B）。计划见 ~/vlm_agentic_rl/dependence/PLAN_stage1.md。

输入格式与 ReKV 评测一致：init_prompt + 64 帧×196 视觉 token（ReKV 的 _get_video_features：vision_tower → 选层 → 投影 → 2×2 池化，
不插 newline）+「\\nQuestion…Only give the best option.<|im_end|><|im_start|>assistant\\nBest option: (」，目标为下一个字母 token。
视觉部分冻结，只对语言模型加 LoRA（q/k/v/o/gate/up/down，r=16，dropout=0）。

每题条件（64 帧，时间顺序）：
  pos   证据帧 + 同视频非证据帧
  only  只有证据帧（B1 用）
  same  同视频非证据帧（排除证据 ±guard）
  hard  同视频难负例（SigLIP 与证据最相似、证据 ±guard 以外、相似度 ≤ hard_max_sim）前 n_hard 个 + 同视频非证据帧
  for   pos 的布局，非证据位置换成其他训练视频的帧
  null  不给视频（只算分，不传梯度）
s(X) = log p(正确字母 | X)。
  B1:   L = −s(only)
  B2:   L = −s(pos)
  dep:  L = −s(pos) + λ_dep·w·Σ_{same,hard} softplus(m − (s(pos) − s(X⁻))) + λ_harm·softplus(s(null) − s(same) − m_h) + λ_rob·softplus(s(pos) − s(for) − m_r)
        w = 1 当基座不给视频时答错（先验答不出），否则 0。
梯度：先无梯度算出各 s_i 与 ∂L/∂s_i，再逐条件带梯度前向、对 (∂L/∂s_i)·s_i 反向（与直接对 L 求导精确相等，显存只存一张图）。
多卡：每进程独立累积，步进时对 LoRA 梯度手动 all-reduce。
"""
import os
import sys
import json
import math
import time
import random
import zlib
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from decord import VideoReader, cpu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
MODEL_PATH = os.path.join(os.path.dirname(HERE), 'model_zoo/llava-onevision-qwen2-7b-ov-hf')
INIT_PROMPT = '<|im_start|>system \nYou are a helpful assistant.<|im_end|><|im_start|>user '
LETTERS = 'ABCDEFGH'


def seed_of(*p):
    return zlib.crc32('|'.join(map(str, p)).encode()) & 0xffffffff


def mc_prompt(question, choices):
    """与 video_qa/base.py format_mcqa_prompt + llava_onevision_rekv.get_prompt(mc=True) 完全一致。"""
    opts = '\n'.join('(' + LETTERS[i] + ') ' + c for i, c in enumerate(choices))
    fq = f'Question: {question}\nOptions:\n{opts}\nOnly give the best option.'
    return f'\n{fq}<|im_end|><|im_start|>assistant\nBest option: ('


def load_items(anno_path, prior_path):
    anno = json.load(open(anno_path))
    prior = {}
    if prior_path and os.path.exists(prior_path):
        occ = defaultdict(int)
        for l in open(prior_path):
            r = json.loads(l)
            k = (r['video_id'], r['question'])
            occ[k] += 1
            prior[k + (occ[k],)] = r
    items, occ = [], defaultdict(int)
    for v in anno:
        for c in v['conversations']:
            k = (v['video_id'], c['question'])
            occ[k] += 1
            pr = prior.get(k + (occ[k],))
            if not c.get('ev_idx'):
                continue
            items.append({'video_id': v['video_id'], 'path': v['video_path'], 'question': c['question'],
                          'choices': c['choices'], 'correct': LETTERS[c['choices'].index(c['answer'])],
                          'ev': c['ev_idx'], 'hard': c.get('hard_idx', []), 'hard_sim': c.get('hard_sim', []),
                          'prior_wrong': (None if pr is None else float(pr['acc_free']) == 0.0),
                          'sub_category': c.get('sub_category')})
    return items


class Sampler:
    def __init__(self, n_frames=64, guard=2, n_hard=8, hard_max_sim=0.97):
        self.k, self.guard, self.n_hard, self.hard_max_sim = n_frames, guard, n_hard, hard_max_sim

    def build(self, it, n_grid, epoch, conds, other_n_grid=None):
        rng = random.Random(seed_of(it['video_id'], it['question'], epoch))
        ev = [j for j in it['ev'] if j < n_grid]
        if len(ev) > self.k:  # 证据过多时均匀取 k 个
            ev = [ev[int((i + 0.5) * len(ev) / self.k)] for i in range(self.k)]
        evs = set(ev)
        lo, hi = max(0, min(ev) - self.guard), min(n_grid - 1, max(ev) + self.guard)
        non_ev = [j for j in range(n_grid) if j not in evs]
        far = [j for j in range(n_grid) if j < lo or j > hi]
        out = {}
        pos = sorted(ev + rng.sample(non_ev, min(len(non_ev), self.k - len(ev))))
        out['pos'] = [('v', j) for j in pos]
        out['only'] = [('v', j) for j in ev]
        if 'same' in conds:
            out['same'] = [('v', j) for j in sorted(rng.sample(far, min(len(far), self.k)))] if far else None
        if 'hard' in conds:
            # 相似度上限：排除与证据近乎重复的帧（静态画面里它们很可能也含答案，当负例会误导）
            sims = it.get('hard_sim') or [0.0] * len(it['hard'])
            hd = [j for j, sv in zip(it['hard'], sims) if j < n_grid and sv <= self.hard_max_sim][:self.n_hard]
            rest = [j for j in far if j not in set(hd)]
            out['hard'] = ([('v', j) for j in sorted(hd + rng.sample(rest, min(len(rest), self.k - len(hd))))]
                           if (hd and far) else None)
        if 'for' in conds and other_n_grid:
            osel = sorted(rng.sample(range(other_n_grid), min(other_n_grid, self.k)))
            it_o = iter(osel)
            out['for'] = [('v', j) if j in evs else ('o', next(it_o)) for j in pos]
        return out


class Model:
    def __init__(self, lora_r, lora_alpha, device, grad_ckpt=True, lora_init=None):
        from transformers import LlavaOnevisionForConditionalGeneration, LlavaOnevisionProcessor
        from peft import LoraConfig, get_peft_model, PeftModel
        self.device = device
        self.proc = LlavaOnevisionProcessor.from_pretrained(MODEL_PATH)
        self.tok = self.proc.tokenizer
        m = LlavaOnevisionForConditionalGeneration.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16,
                                                                   attn_implementation='sdpa')
        m.requires_grad_(False)
        if lora_init:
            lm = PeftModel.from_pretrained(m.language_model, lora_init, is_trainable=True)
        else:
            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, bias='none',
                             target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
            lm = get_peft_model(m.language_model, cfg)
        m.language_model = lm
        if grad_ckpt:
            lm.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            lm.base_model.model.config.use_cache = False
        self.m = m.to(device)
        self.lm = lm
        self.init_ids = torch.tensor(self.tok(INIT_PROMPT).input_ids, device=device)
        self.letter_ids = [self.tok.encode(L, add_special_tokens=False)[0] for L in LETTERS]
        for L, t in zip(LETTERS, self.letter_ids):
            assert len(self.tok.encode(L, add_special_tokens=False)) == 1, L
        self.embed = self.lm.get_input_embeddings()

    @torch.no_grad()
    def video_feats(self, frames):
        """frames: (T,H,W,3) uint8 → (T*196, D)，与 ReKV _get_video_features 相同。"""
        m = self.m
        pv = self.proc.video_processor(frames, return_tensors='pt').pixel_values_videos.to(self.device, torch.bfloat16)
        b, t, c, h, w = pv.shape
        out = m.vision_tower(pv.view(b * t, c, h, w), output_hidden_states=True)
        sel = out.hidden_states[m.config.vision_feature_layer]
        if m.config.vision_feature_select_strategy == 'default':
            sel = sel[:, 1:]
        f = m.multi_modal_projector(sel)
        f = m.apply_pooling(f)
        return f.reshape(b * t * f.shape[1], -1)

    def score(self, vfeat, prompt, choices, grad):
        """返回各选项字母的 log 概率（tensor，len(choices)）。vfeat=None 表示不给视频。"""
        p_ids = torch.tensor(self.tok(prompt).input_ids, device=self.device)
        parts = [self.embed(self.init_ids)]
        if vfeat is not None:
            parts.append(vfeat.to(parts[0].dtype))
        parts.append(self.embed(p_ids))
        emb = torch.cat(parts, 0).unsqueeze(0)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if not grad:
                emb = emb.detach()
            h = self.lm.base_model.model.model(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -1]
            logits = self.lm.base_model.model.lm_head(h).float()[0]
            lp = F.log_softmax(logits, -1)
            return lp[self.letter_ids[:len(choices)]]


class Frames:
    """按 0.5fps 网格从 1fps/448 缓存取帧（与 ReKV load_video 一致：step = int(round(fps)/0.5)）。"""
    def __init__(self):
        self.cache = {}

    def grid(self, path):
        if path not in self.cache:
            vr = VideoReader(path, ctx=cpu(0), num_threads=2)
            step = int(round(vr.get_avg_fps()) / 0.5)
            self.cache = {path: (vr, list(range(0, len(vr), step)))}
        return self.cache[path]

    def get(self, path, idx):
        vr, g = self.grid(path)
        return torch.from_numpy(vr.get_batch([g[j] for j in idx]).asnumpy())


def assemble(frames_src, it, spec, other_path):
    """spec: [('v', j) | ('o', j)] → (T,H,W,3) uint8。其他视频的帧缩放到本视频尺寸。"""
    vj = [j for s, j in spec if s == 'v']
    oj = [j for s, j in spec if s == 'o']
    V = frames_src.get(it['path'], vj) if vj else None
    O = None
    if oj:
        O = Frames().get(other_path, oj)
        H, W = (V.shape[1], V.shape[2]) if V is not None else (O.shape[1], O.shape[2])
        O = F.interpolate(O.permute(0, 3, 1, 2).float(), size=(H, W), mode='bilinear', align_corners=False)
        O = O.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    out, vi, oi = [], 0, 0
    for s, _ in spec:
        if s == 'v':
            out.append(V[vi]); vi += 1
        else:
            out.append(O[oi]); oi += 1
    return torch.stack(out)


def loss_from_scores(method, s, prior_wrong, a):
    """s: dict cond → 标量 tensor（requires_grad 叶子）。返回 L 与各项。"""
    terms = {}
    if method == 'b1':
        terms['ans'] = -s['only']
    else:
        terms['ans'] = -s['pos']
    if method == 'dep':
        w = 1.0 if prior_wrong else 0.0
        dep = 0.0
        for c in ('same', 'hard'):
            if c in s:
                dep = dep + F.softplus(a.m_dep - (s['pos'] - s[c]))
        terms['dep'] = a.lam_dep * w * dep
        if 'same' in s:
            terms['harm'] = a.lam_harm * F.softplus(s['null'].detach() - s['same'] - a.m_harm)
        if 'for' in s:
            terms['rob'] = a.lam_rob * F.softplus(s['pos'] - s['for'] - a.m_rob)
    return sum(terms.values()), terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['b1', 'b2', 'dep'], required=True)
    ap.add_argument('--train', required=True)
    ap.add_argument('--train_prior', default='')
    ap.add_argument('--val', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--grad_accum', type=int, default=8)
    ap.add_argument('--lora_r', type=int, default=16)
    ap.add_argument('--lora_alpha', type=int, default=32)
    ap.add_argument('--n_frames', type=int, default=64)
    ap.add_argument('--n_hard', type=int, default=8)
    ap.add_argument('--guard', type=int, default=2)
    ap.add_argument('--hard_max_sim', type=float, default=0.97, help='难负例与证据的 SigLIP 相似度上限')
    ap.add_argument('--m_dep', type=float, default=0.5)
    ap.add_argument('--m_harm', type=float, default=0.5)
    ap.add_argument('--m_rob', type=float, default=0.2)
    ap.add_argument('--lam_dep', type=float, default=1.0)
    ap.add_argument('--lam_harm', type=float, default=0.5)
    ap.add_argument('--lam_rob', type=float, default=0.5)
    ap.add_argument('--limit', type=int, default=0, help='只用前 N 题（冒烟）')
    ap.add_argument('--val_limit', type=int, default=0)
    ap.add_argument('--log_every', type=int, default=10)
    a = ap.parse_args()

    ddp = 'RANK' in os.environ
    if ddp:
        dist.init_process_group('nccl')
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    else:
        rank, world = 0, 1
    dev = torch.device('cuda')
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, f'log_rank{rank}.jsonl'), 'a')

    def P(*x):
        if rank == 0:
            print(*x, flush=True)

    items = load_items(a.train, a.train_prior)
    val = load_items(a.val, '')
    if a.limit:
        items = items[:a.limit]
    if a.val_limit:
        val = val[:a.val_limit]
    P(f'[{a.method}] 训练 {len(items)} 题（先验答错 {sum(1 for i in items if i["prior_wrong"])}，未知 {sum(1 for i in items if i["prior_wrong"] is None)}），验证 {len(val)} 题，world={world}')
    conds = {'b1': ['only'], 'b2': ['pos'], 'dep': ['pos', 'same', 'hard', 'for']}[a.method]
    smp = Sampler(a.n_frames, a.guard, a.n_hard, a.hard_max_sim)
    M = Model(a.lora_r, a.lora_alpha, dev)
    params = [p for p in M.lm.parameters() if p.requires_grad]
    P(f'可训练参数 {sum(p.numel() for p in params) / 1e6:.1f}M')
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(items) / (world * a.grad_accum))
    total = steps_per_epoch * a.epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    fr = Frames()
    vids = sorted({i['path'] for i in items})

    def evaluate(tag):
        """验证集：pos（证据+同视频干扰）与 only（只给证据）的 argmax 准确率与 log p。"""
        M.lm.eval()
        mine = val[rank::world]
        acc = defaultdict(list)
        for it in mine:
            _, g = fr.grid(it['path'])
            spec = smp.build(it, len(g), 'val', ['pos'])
            prompt = mc_prompt(it['question'], it['choices'])
            ci = LETTERS.index(it['correct'])
            for c in ('pos', 'only'):
                lp = M.score(M.video_feats(assemble(fr, it, spec[c], None)), prompt, it['choices'], grad=False)
                acc[c].append(float(int(lp.argmax()) == ci)); acc[c + '_lp'].append(float(lp[ci]))
        res = {k: [sum(v), len(v)] for k, v in acc.items()}
        if ddp:
            t = torch.tensor([[res[k][0], res[k][1]] for k in sorted(res)], device=dev, dtype=torch.float64)
            dist.all_reduce(t)
            res = {k: t[i].tolist() for i, k in enumerate(sorted(res))}
        out = {k: v[0] / max(1, v[1]) for k, v in res.items()}
        P(f'[val {tag}] pos 准确率 {100*out["pos"]:.1f} / only {100*out["only"]:.1f}；log p pos {out["pos_lp"]:+.3f} / only {out["only_lp"]:+.3f}（n={int(res["pos"][1])}）')
        if rank == 0:
            log.write(json.dumps({'val': tag, **out}) + '\n'); log.flush()
        M.lm.train()
        return out

    evaluate('init')
    step = 0
    M.lm.train()
    for ep in range(a.epochs):
        order = list(range(len(items)))
        random.Random(seed_of('order', ep)).shuffle(order)
        mine = order[rank::world]
        n_steps_mine = math.ceil(len(mine) / a.grad_accum)
        t0 = time.time()
        for si in range(steps_per_epoch):
            chunk = mine[si * a.grad_accum:(si + 1) * a.grad_accum]
            agg = defaultdict(float)
            for qi in chunk:
                it = items[qi]
                _, g = fr.grid(it['path'])
                other = None
                if 'for' in conds:
                    other = vids[seed_of(it['video_id'], 'other', ep) % len(vids)]
                    if other == it['path']:
                        other = vids[(vids.index(other) + 1) % len(vids)]
                    _, og = Frames().grid(other)
                spec = smp.build(it, len(g), ep, conds, len(og) if other else None)
                prompt = mc_prompt(it['question'], it['choices'])
                ci = LETTERS.index(it['correct'])
                feats = {c: M.video_feats(assemble(fr, it, spec[c], other)) for c in conds if spec.get(c)}
                if a.method == 'dep':
                    with torch.no_grad():
                        sv = {c: M.score(f, prompt, it['choices'], grad=False)[ci] for c, f in feats.items()}
                        sv['null'] = M.score(None, prompt, it['choices'], grad=False)[ci]
                    leaves = {c: v.detach().clone().requires_grad_(True) for c, v in sv.items()}
                    L, terms = loss_from_scores('dep', leaves, it['prior_wrong'], a)
                    L.backward()
                    for c, f in feats.items():
                        gc = leaves[c].grad
                        if gc is None or float(gc) == 0.0:
                            continue
                        s_c = M.score(f, prompt, it['choices'], grad=True)[ci]
                        (float(gc) / a.grad_accum * s_c).backward()
                    for k, v in terms.items():
                        agg[k] += float(v)
                    for c, v in sv.items():
                        agg['s_' + c] += float(v)
                else:
                    c = conds[0]
                    s_c = M.score(feats[c], prompt, it['choices'], grad=True)[ci]
                    (-s_c / a.grad_accum).backward()
                    agg['ans'] += float(-s_c)
                agg['n'] += 1
            # 多卡：对 LoRA 梯度求平均（各进程本步题数可能不同，按全局题数平均）
            n_local = torch.tensor([agg['n']], device=dev, dtype=torch.float32)
            if ddp:
                dist.all_reduce(n_local)
                for p in params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad)
            scale = (a.grad_accum * world) / max(1.0, float(n_local))  # 补偿最后一步题数不足
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(scale / world)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            rec = {'epoch': ep, 'step': step, 'lr': sched.get_last_lr()[0], **{k: v / max(1, agg['n']) for k, v in agg.items() if k != 'n'}}
            log.write(json.dumps(rec) + '\n'); log.flush()
            if step % a.log_every == 0 or si == 0:
                el = time.time() - t0
                P(f'[ep {ep} step {step}/{total}] lr={rec["lr"]:.2e} ' + ' '.join(f'{k}={v:.3f}' for k, v in rec.items() if k not in ('epoch', 'step', 'lr')) +
                  f' | {el / (si + 1):.0f}s/step，本轮剩余约 {(steps_per_epoch - si - 1) * el / (si + 1) / 60:.0f} 分钟')
        if rank == 0:
            M.lm.save_pretrained(os.path.join(a.out, f'lora_ep{ep}'), save_embedding_layers=False)  # 不训练词嵌入，避免多存 1GB+
        evaluate(f'ep{ep}')
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
