"""
[vlm_agentic_rl 线A] 第 0 阶段依赖诊断（只推理，不训练）。模型 LLaVA-OV-7B（ReKV 框架）。

每题每条件记录：正确选项字母的 log 概率（prefill 末位 "(" 之后）、自由解码是否答对（与 ReKV 56.0 同口径）、
4 个字母内 argmax 是否答对、取回块/帧对标注窗口的召回与精确。

模式（--modes 逗号分隔，同一进程依次跑、共用一次模型加载；各写 save_dir/<mode>/）：
  rekv     整段视频编码一次（0.5fps，每块=1帧=196 token），同题多条件只换取回块：
             internal        ReKV 原生 top-k 内部检索（真证据 E）
             uniform_blocks  全编码后均匀选 k 块（检索 vs 均匀选块）
             random_s{s}     同视频随机 k 块（主对照 E'，s=种子）
             oracle_pad_s{s} 同一组随机块里换入标注窗口块，总数仍为 k（oracle，块数对齐）
             oracle_only     只给标注窗口块（块数不对齐，仅作参考）
  uniform  只编码 k 帧、不检索（均匀采样方法本身）：
             uniform         均匀 k 帧（真证据 E）
             random_s{s}     同视频另一组随机 k 帧（E'）
             othervid        其他视频的均匀 k 帧（易负例）
             oracle_window   标注窗口内均匀 k 帧（按原始帧率取，逐题编码）
  novideo  不给视频，只有 init prompt（∅），与视频内容无关

断点续跑：每个 mode 启动时跳过 partial.jsonl 中已完成的视频（按视频原子写入）。
随机性一律用 zlib.crc32 派生种子（不用 Python hash，避免跨进程不一致）。
"""
import os
import json
import math
import zlib
import random
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu
from logzero import logger

from video_qa.base import BaseVQA, MODELS, str2bool


def stable_seed(*parts):
    return zlib.crc32('|'.join(str(p) for p in parts).encode()) & 0xffffffff


def even_pick(seq, k):
    """从有序序列中确定性地均匀挑 k 个（k>=len 时全取）。"""
    seq = list(seq)
    n = len(seq)
    if n <= k:
        return seq
    # 区间中点取样：n>k 时下标严格递增、不越界
    return [seq[int((i + 0.5) * n / k)] for i in range(k)]


class DiagBase(BaseVQA):
    def __init__(self, *args, rand_seeds=(0, 1, 2), video_pool=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.rand_seeds = list(rand_seeds)
        self.video_pool = video_pool or []
        self._letter_ids = {}

    # ---------- 工具 ----------
    def _letter_token_id(self, letter):
        if letter not in self._letter_ids:
            ids = self.qa_processor.tokenizer.encode(letter, add_special_tokens=False)
            assert len(ids) == 1, f'letter {letter!r} not single token: {ids}'
            self._letter_ids[letter] = ids[0]
        return self._letter_ids[letter]

    def _grid_for_windows(self, temporal_windows, n_grid):
        """标注窗口（秒）-> 0.5fps 网格下标（=ReKV 块下标）。网格 j <-> 时间 j/sample_fps 秒。"""
        idxs = set()
        for (s, e) in temporal_windows:
            j0 = int(math.floor(s * self.sample_fps))
            j1 = int(math.ceil(e * self.sample_fps))
            for j in range(j0, j1 + 1):
                if 0 <= j < n_grid:
                    idxs.add(j)
        return sorted(idxs)

    def _rand_idx(self, video_id, seed, n, k):
        if n <= k:
            return list(range(n))
        rng = random.Random(stable_seed(video_id, 'rand', seed))
        return sorted(rng.sample(range(n), k))

    def _pad_oracle(self, oracle_idx, rand_idx, k, video_id, seed):
        """把标注窗口块换进同一组随机块，总数 = min(k, ...)。"""
        oi = even_pick(oracle_idx, k)
        oset = set(oi)
        rest = [x for x in rand_idx if x not in oset]
        need = max(0, min(k, len(rand_idx)) - len(oi))
        rng = random.Random(stable_seed(video_id, 'pad', seed))
        keep = sorted(rng.sample(rest, min(need, len(rest))))
        return sorted(oi + keep)

    @staticmethod
    def _recall_precision(retrieved_idx, oracle_idx):
        if retrieved_idx is None or len(retrieved_idx) == 0 or not oracle_idx:
            return None, None
        r = set(int(x) for x in retrieved_idx)
        o = set(int(x) for x in oracle_idx)
        inter = len(r & o)
        return inter / len(o), inter / len(r)

    def _prep_questions(self, video_sample, n_grid):
        qs = []
        for sample in video_sample['conversations']:
            if 'choices' not in sample:
                continue
            choices = sample['choices']
            answer = sample['answer'] if sample['answer'] is not None else choices[0]
            correct_choice = self.choice_letters[choices.index(answer)]
            tw = sample.get('temporal_windows', []) or []
            fq = self.format_mcqa_prompt(sample['question'], choices)
            oracle_idx = self._grid_for_windows(tw, n_grid) if tw else []
            base = {
                'video_id': video_sample['video_id'],
                'question': sample['question'],
                'choices': choices,
                'answer': answer,
                'correct_choice': correct_choice,
                'temporal_windows': tw,
                'n_grid': n_grid,
                'n_oracle_blocks': len(oracle_idx),
            }
            for key in ('question_type', 'sub_category', 'category', 'qid', 'question_id'):
                if key in sample:
                    base['task' if key == 'question_type' else key] = sample[key]
            qs.append({'base': base, 'choices': choices, 'correct': correct_choice, 'tw': tw,
                       'fq': fq['formatted_question'], 'prompt': fq['prompt'], 'oracle_idx': oracle_idx})
        return qs

    # ---------- 回答：返回字母 log 概率 + 自由解码 ----------
    @torch.inference_mode()
    def _answer(self, formatted_question, prompt, retrieved_indices=None, capture_layer=None):
        m = self.qa_model
        device = m.device
        tok = self.qa_processor.tokenizer
        stop_ids = [tok.eos_token_id]

        q_ids = torch.as_tensor([tok(formatted_question).input_ids], device=device)
        for layer_kv in m.kv_cache:
            layer_kv.set_retrieval()
        if retrieved_indices is not None:
            for layer_kv in m.kv_cache:
                assert layer_kv.block_size == m.n_frame_tokens
                layer_kv.set_retrieved_block_indices(retrieved_indices)
        out = m.language_model(input_ids=q_ids, use_cache=True, past_key_values=m.kv_cache)
        past_kv = out.past_key_values
        captured = None
        if capture_layer == 'all':  # 每层各自取回的块（ReKV 原生检索是逐层独立 top-k）
            captured = [[int(x) for x in lk.retrieved_block_indices[0]] if lk.retrieved_block_indices is not None else []
                        for lk in m.kv_cache]
        elif capture_layer is not None:
            rbi = m.kv_cache[capture_layer].retrieved_block_indices
            if rbi is not None:
                captured = [int(x) for x in rbi[0]]
        for layer_kv in m.kv_cache:
            layer_kv.reset_retrieval()

        p_ids = torch.as_tensor([tok(prompt).input_ids], device=device)
        out = m.language_model(inputs_embeds=m.get_input_embeddings()(p_ids), use_cache=True, past_key_values=past_kv)
        past_kv = out.past_key_values
        first_logits = out.logits[0, -1, :].float()
        logp_all = F.log_softmax(first_logits, dim=-1)

        token = int(torch.argmax(first_logits).item())
        output_ids = [token]
        for _ in range(1, 8):
            if token in stop_ids:
                break
            o = m.language_model(input_ids=torch.as_tensor([[token]], device=device), use_cache=True, past_key_values=past_kv)
            past_kv = o.past_key_values
            token = int(torch.argmax(o.logits[0, -1, :]).item())
            output_ids.append(token)
        free_text = tok.decode(output_ids, skip_special_tokens=True, spaces_between_special_tokens=False,
                               clean_up_tokenization_spaces=True)
        return logp_all, free_text, captured

    def _record(self, q, cond, logp_all, free_text, retrieved_idx, extra=None):
        letters = [self.choice_letters[i] for i in range(len(q['choices']))]
        letter_logp = {L: float(logp_all[self._letter_token_id(L)].item()) for L in letters}
        argmax_L = max(letters, key=lambda L: letter_logp[L])
        pred_free = self.extract_characters_regex(free_text) if free_text.strip() else ''
        rec, prec = self._recall_precision(retrieved_idx, q['oracle_idx'])
        row = dict(q['base'])
        row.update({
            'condition': cond,
            'logp_correct': letter_logp[q['correct']],
            'letter_logp': letter_logp,
            'pred_free': pred_free,
            'acc_free': float(pred_free == q['correct']),
            'pred_argmax': argmax_L,
            'acc_argmax': float(argmax_L == q['correct']),
            'n_retrieved': (len(retrieved_idx) if retrieved_idx is not None else None),
            'recall_vs_oracle': rec,
            'precision_vs_oracle': prec,
        })
        if extra:
            row.update(extra)
        self.record[(self.retrieve_size, self.chunk_size)].append(row)

    def _record_missing(self, q, cond):
        row = dict(q['base'])
        row.update({'condition': cond, 'logp_correct': None, 'oracle_missing': 1})
        self.record[(self.retrieve_size, self.chunk_size)].append(row)

    def _encode(self, frames):
        m = self.qa_model
        m.clear_cache()
        m.encode_init_prompt()
        m.encode_video(frames)

    def _cleanup(self, tag=''):
        """每个视频后释放 KV（含锁页内存缓存）并记录进程内存，防止 a6000 每卡 22.5GB 限额下累积 OOM。"""
        import gc
        self.qa_model.clear_cache()
        gc.collect()
        torch.cuda.empty_cache()
        f = getattr(torch._C, '_host_emptyCache', None)
        if f is not None:
            f()
        try:
            st = {l.split(':')[0]: l.split()[1] for l in open('/proc/self/status') if l.startswith(('VmRSS', 'VmHWM'))}
            logger.info(f'[mem] {tag} RSS={int(st["VmRSS"])/1e6:.1f}GB peak={int(st["VmHWM"])/1e6:.1f}GB')
        except Exception:
            pass

    def _grid_info(self, video_path):
        """与 BaseVQA.load_video 一致的 0.5fps 网格：step=int(round(avg_fps)/sample_fps)。"""
        vr = VideoReader(video_path, ctx=cpu(0))
        fps_r = round(vr.get_avg_fps())
        step = int(fps_r / self.sample_fps)
        grid = list(range(0, len(vr), step))
        return vr, grid


class ReKVDiag(DiagBase):
    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        video = self.load_video(video_sample['video_path'])
        frames = video if isinstance(video, torch.Tensor) else torch.from_numpy(video)
        self._encode(frames)
        del video, frames
        n_blocks = int(self.qa_model.kv_cache[0].num_global_block)
        mid_layer = len(self.qa_model.kv_cache) // 2
        k = min(self.retrieve_size, n_blocks)
        vid = video_sample['video_id']
        uidx = even_pick(range(n_blocks), k)
        rand_sets = {s: self._rand_idx(vid, s, n_blocks, k) for s in self.rand_seeds}

        for q in self._prep_questions(video_sample, n_blocks):
            ex = {'num_global_block': n_blocks}
            lp, ft, cap = self._answer(q['fq'], q['prompt'], None, capture_layer=mid_layer)
            self._record(q, 'internal', lp, ft, cap, ex)
            lp, ft, _ = self._answer(q['fq'], q['prompt'], [uidx])
            self._record(q, 'uniform_blocks', lp, ft, uidx, ex)
            for s, idx in rand_sets.items():
                lp, ft, _ = self._answer(q['fq'], q['prompt'], [idx])
                self._record(q, f'random_s{s}', lp, ft, idx, ex)
                if q['oracle_idx']:
                    pidx = self._pad_oracle(q['oracle_idx'], idx, k, vid, s)
                    lp, ft, _ = self._answer(q['fq'], q['prompt'], [pidx])
                    self._record(q, f'oracle_pad_s{s}', lp, ft, pidx, ex)
                else:
                    self._record_missing(q, f'oracle_pad_s{s}')
            if q['oracle_idx']:
                oi = even_pick(q['oracle_idx'], k)
                lp, ft, _ = self._answer(q['fq'], q['prompt'], [oi])
                self._record(q, 'oracle_only', lp, ft, oi, ex)
            else:
                self._record_missing(q, 'oracle_only')
        self._cleanup(f'rekv {vid} blocks={n_blocks}')


class UniformDiag(DiagBase):
    def _frames_at(self, vr, frame_indices):
        n = len(vr)
        idx = [min(n - 1, max(0, int(i))) for i in frame_indices]
        return torch.from_numpy(vr.get_batch(idx).asnumpy())

    def _other_video(self, video_id):
        pool = [p for p in self.video_pool if p[0] != video_id]
        if not pool:
            return None
        return pool[stable_seed(video_id, 'other') % len(pool)]

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        vid = video_sample['video_id']
        vr, grid = self._grid_info(video_sample['video_path'])
        n_grid = len(grid)
        k = min(self.retrieve_size, n_grid)
        qs = self._prep_questions(video_sample, n_grid)

        sets = {'uniform': even_pick(range(n_grid), k)}
        for s in self.rand_seeds:
            sets[f'random_s{s}'] = self._rand_idx(vid, s, n_grid, k)
        for cond, gidx in sets.items():
            self._encode(self._frames_at(vr, [grid[j] for j in gidx]))
            for q in qs:
                lp, ft, _ = self._answer(q['fq'], q['prompt'], None)
                self._record(q, cond, lp, ft, gidx, {'n_frames_given': len(gidx)})

        other = self._other_video(vid)
        if other is not None:
            ovr, ogrid = self._grid_info(other[1])
            ok = min(k, len(ogrid))
            self._encode(self._frames_at(ovr, [ogrid[j] for j in even_pick(range(len(ogrid)), ok)]))
            for q in qs:
                lp, ft, _ = self._answer(q['fq'], q['prompt'], None)
                self._record(q, 'othervid', lp, ft, None, {'n_frames_given': ok, 'other_video_id': other[0]})
            del ovr

        fps = vr.get_avg_fps()
        for q in qs:
            if not q['tw']:
                self._record_missing(q, 'oracle_window')
                continue
            spans = [(max(0.0, s), max(s, e)) for s, e in q['tw']]
            total = sum(e - s for s, e in spans)
            if total <= 0:
                self._record_missing(q, 'oracle_window')
                continue
            times = []
            for i in range(k):
                t = (i + 0.5) / k * total
                for s, e in spans:
                    if t <= (e - s):
                        times.append(s + t)
                        break
                    t -= (e - s)
            self._encode(self._frames_at(vr, [round(t * fps) for t in times]))
            lp, ft, _ = self._answer(q['fq'], q['prompt'], None)
            self._record(q, 'oracle_window', lp, ft, q['oracle_idx'], {'n_frames_given': len(times)})
        del vr
        self._cleanup(f'uniform {vid} grid={n_grid}')


class ReKVCtrlDiag(DiagBase):
    """11-20 补充对照（QAEgo4D）。整段视频编码一次，分两轮：
    第一轮（只有真实视频块，0..n-1）：
      internal               ReKV 原生检索（逐层各自 top-k），记录每层选择
      internal_shared_mid    把中间层选出的块强制给所有层
      internal_shared_vote   各层投票，票数前 k 的块给所有层
      random_s0..s{N_RAND-1} 同视频随机 k 块（种子 0–2 与 rekv 模式相同，可核对复现）
      oracle_pad_s0..2 / oracle_only  参照
    第二轮（在真实视频后接着编码：WIN+N_DIS 个黑帧，再 N_DIS 帧其他视频）：
      先用 WIN 个黑帧把真实视频冲出滑动窗口，只用其后的黑帧块 → 黑帧块的上下文里没有真实视频；
      其他视频块的上下文里只有黑帧和其他视频本身。
      ev_black_s0..2 / ev_other_s0..2  把 oracle_pad_s{s} 里非证据的块原位换成黑帧块 / 其他视频块（证据块位置不变）
      black_only / other_only          只给 k 个黑帧块 / 其他视频块
    块在缓冲区中的顺序 = RoPE 位置顺序，所以原位替换不改变证据块位置。"""
    N_RAND = 20
    WIN = 80      # ≥ n_local/196 ≈ 76.5 帧，冲出滑动窗口
    N_DIS = 64

    def _other_video(self, video_id):
        pool = [p for p in self.video_pool if p[0] != video_id]
        return pool[stable_seed(video_id, 'other') % len(pool)] if pool else None

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        from collections import Counter
        vid = video_sample['video_id']
        video = self.load_video(video_sample['video_path'])
        frames = video if isinstance(video, torch.Tensor) else torch.from_numpy(video)
        H, W = int(frames.shape[1]), int(frames.shape[2])
        self._encode(frames)
        del video, frames
        n = int(self.qa_model.kv_cache[0].num_global_block)
        mid = len(self.qa_model.kv_cache) // 2
        k = min(self.retrieve_size, n)
        rand_sets = {s: self._rand_idx(vid, s, n, k) for s in range(self.N_RAND)}
        qs = self._prep_questions(video_sample, n)
        pads = {}
        ex = {'num_global_block': n}

        # ---------- 第一轮：真实视频块 ----------
        for qi, q in enumerate(qs):
            lp, ft, cap = self._answer(q['fq'], q['prompt'], None, capture_layer='all')
            self._record(q, 'internal', lp, ft, cap[mid], dict(ex, layer_overlap_mid=float(np.mean(
                [len(set(c) & set(cap[mid])) / max(1, len(cap[mid])) for c in cap]))))
            mid_idx = sorted(cap[mid])
            lp, ft, _ = self._answer(q['fq'], q['prompt'], [mid_idx])
            self._record(q, 'internal_shared_mid', lp, ft, mid_idx, ex)
            cnt = Counter(i for c in cap for i in c)
            vote = sorted(sorted(cnt, key=lambda i: (-cnt[i], i))[:k])
            lp, ft, _ = self._answer(q['fq'], q['prompt'], [vote])
            self._record(q, 'internal_shared_vote', lp, ft, vote, ex)
            for s, idx in rand_sets.items():
                lp, ft, _ = self._answer(q['fq'], q['prompt'], [idx])
                self._record(q, f'random_s{s}', lp, ft, idx, ex)
            if q['oracle_idx']:
                for s in range(3):
                    pidx = self._pad_oracle(q['oracle_idx'], rand_sets[s], k, vid, s)
                    pads[(qi, s)] = pidx
                    lp, ft, _ = self._answer(q['fq'], q['prompt'], [pidx])
                    self._record(q, f'oracle_pad_s{s}', lp, ft, pidx, ex)
                oi = even_pick(q['oracle_idx'], k)
                lp, ft, _ = self._answer(q['fq'], q['prompt'], [oi])
                self._record(q, 'oracle_only', lp, ft, oi, ex)
            else:
                for c in ['oracle_pad_s0', 'oracle_pad_s1', 'oracle_pad_s2', 'oracle_only']:
                    self._record_missing(q, c)

        # ---------- 第二轮：接着编码黑帧与其他视频帧 ----------
        self.qa_model.encode_video(torch.zeros((self.WIN + self.N_DIS, H, W, 3), dtype=torch.uint8))
        n_b = int(self.qa_model.kv_cache[0].num_global_block)
        black_idx = list(range(n + self.WIN, n_b))
        other = self._other_video(vid)
        ovr, ogrid = self._grid_info(other[1])
        osel = even_pick(range(len(ogrid)), self.N_DIS)
        self.qa_model.encode_video(torch.from_numpy(ovr.get_batch([ogrid[j] for j in osel]).asnumpy()))
        del ovr
        n_o = int(self.qa_model.kv_cache[0].num_global_block)
        other_idx = list(range(n_b, n_o))
        ex2 = dict(ex, n_black=len(black_idx), n_other=len(other_idx), other_video_id=other[0])

        for qi, q in enumerate(qs):
            if q['oracle_idx']:
                oset = set(q['oracle_idx'])
                for s in range(3):
                    pidx = pads[(qi, s)]
                    for name, pool in (('ev_black', black_idx), ('ev_other', other_idx)):
                        it = iter(pool)
                        lay = [i if i in oset else next(it) for i in pidx]
                        lp, ft, _ = self._answer(q['fq'], q['prompt'], [lay])
                        self._record(q, f'{name}_s{s}', lp, ft, lay, ex2)
            else:
                for s in range(3):
                    self._record_missing(q, f'ev_black_s{s}')
                    self._record_missing(q, f'ev_other_s{s}')
            for name, pool in (('black_only', black_idx), ('other_only', other_idx)):
                lay = pool[:k]
                lp, ft, _ = self._answer(q['fq'], q['prompt'], [lay])
                self._record(q, name, lp, ft, lay, ex2)
        self._cleanup(f'rekv_ctrl {vid} n={n} black={len(black_idx)} other={len(other_idx)}')


class FrameCtrlDiag(UniformDiag):
    """第 1 阶段闸门 P1.0：帧级版本的「证据混在干扰里」对照（每个条件单独重新编码 64 帧，不经 ReKV 检索拼接）。
      fpad_s0..2    证据帧（0.5fps 网格上落在线索区间的帧）换入同视频随机 64 帧，按时间排序
      fev_only      只给证据帧
      fev_black_s0  同 fpad_s0 的布局，非证据位置换成黑帧
      fev_other_s0  同 fpad_s0 的布局，非证据位置换成另一个视频的帧（按顺序）
    均匀 64 帧、不给视频沿用 uniform / novideo 模式的结果。"""

    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        vid = video_sample['video_id']
        vr, grid = self._grid_info(video_sample['video_path'])
        n_grid = len(grid)
        k = min(self.retrieve_size, n_grid)
        qs = self._prep_questions(video_sample, n_grid)
        other = self._other_video(vid)
        ovr, ogrid = self._grid_info(other[1]) if other else (None, None)
        osel = even_pick(range(len(ogrid)), k) if other else []
        black = None

        for q in qs:
            if not q['oracle_idx']:
                for c in ['fpad_s0', 'fpad_s1', 'fpad_s2', 'fev_only', 'fev_black_s0', 'fev_other_s0']:
                    self._record_missing(q, c)
                continue
            oset = set(q['oracle_idx'])
            for s in self.rand_seeds:
                pidx = self._pad_oracle(q['oracle_idx'], self._rand_idx(vid, s, n_grid, k), k, vid, s)
                fr = self._frames_at(vr, [grid[j] for j in pidx])
                self._encode(fr)
                lp, ft, _ = self._answer(q['fq'], q['prompt'], None)
                self._record(q, f'fpad_s{s}', lp, ft, pidx, {'n_frames_given': len(pidx)})
                if s == self.rand_seeds[0]:
                    ev_pos = [i for i, j in enumerate(pidx) if j in oset]
                    if black is None:
                        black = torch.zeros_like(fr[:1])
                    fb = fr.clone()
                    for i in range(len(pidx)):
                        if i not in ev_pos:
                            fb[i] = black[0]
                    self._encode(fb)
                    lp, ft, _ = self._answer(q['fq'], q['prompt'], None)
                    self._record(q, 'fev_black_s0', lp, ft, pidx, {'n_frames_given': len(pidx)})
                    if other:
                        of = self._frames_at(ovr, [ogrid[j] for j in osel])
                        # 其他视频帧缩放到本视频分辨率，再放进非证据位置
                        of = torch.nn.functional.interpolate(of.permute(0, 3, 1, 2).float(), size=fr.shape[1:3],
                                                             mode='bilinear', align_corners=False).round().clamp(0, 255).to(fr.dtype).permute(0, 2, 3, 1)
                        fo = fr.clone()
                        it = iter(range(len(of)))
                        for i in range(len(pidx)):
                            if i not in ev_pos:
                                fo[i] = of[next(it)]
                        self._encode(fo)
                        lp, ft, _ = self._answer(q['fq'], q['prompt'], None)
                        self._record(q, 'fev_other_s0', lp, ft, pidx,
                                     {'n_frames_given': len(pidx), 'other_video_id': other[0]})
            oi = even_pick(q['oracle_idx'], k)
            self._encode(self._frames_at(vr, [grid[j] for j in oi]))
            lp, ft, _ = self._answer(q['fq'], q['prompt'], None)
            self._record(q, 'fev_only', lp, ft, oi, {'n_frames_given': len(oi)})
        del vr, ovr
        self._cleanup(f'frame_ctrl {vid} grid={n_grid}')


class NoVideoDiag(DiagBase):
    @torch.inference_mode()
    def analyze_a_video(self, video_sample):
        m = self.qa_model
        tok = self.qa_processor.tokenizer
        for q in self._prep_questions(video_sample, 0):
            m.clear_cache()
            m.encode_init_prompt()
            p_ids = torch.as_tensor([tok(q['prompt']).input_ids], device=m.device)
            out = m.language_model(inputs_embeds=m.get_input_embeddings()(p_ids), use_cache=True, past_key_values=m.kv_cache)
            logits = out.logits[0, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            ft = tok.decode([int(torch.argmax(logits).item())])
            self._record(q, 'novideo', lp, ft, None)


def done_video_ids(path):
    ids = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    ids.add(json.loads(line)['video_id'])
                except Exception:
                    pass
    return ids


def main():
    from transformers import logging as hf_logging
    hf_logging.set_verbosity_error()
    p = argparse.ArgumentParser()
    p.add_argument("--sample_fps", type=float, default=0.5)
    p.add_argument("--num_chunks", type=int, default=1)
    p.add_argument("--chunk_idx", type=int, default=0)
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--anno_path", type=str, required=True)
    p.add_argument("--model", type=str, default="llava_ov_7b")
    p.add_argument("--n_local", type=int, default=15000)
    p.add_argument("--retrieve_size", type=int, default=64)
    p.add_argument("--retrieve_chunk_size", type=int, default=1)
    p.add_argument("--modes", type=str, default="rekv,uniform,novideo")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 个视频（0=全部）")
    p.add_argument("--rand_seeds", type=str, default="0,1,2")
    p.add_argument("--debug", type=str2bool, nargs='?', const=True, default=False)
    args = p.parse_args()
    if not args.debug:
        import logging, logzero
        logzero.loglevel(logging.INFO)

    random.seed(2024)
    mp = MODELS[args.model]['model_path']
    logger.info(f"Loading model: {mp}")
    model, processor = MODELS[args.model]['load_func'](
        model_path=mp, n_local=args.n_local, topk=args.retrieve_size, chunk_size=args.retrieve_chunk_size)

    anno_full = json.load(open(args.anno_path))
    if args.limit > 0:
        anno_full = anno_full[:args.limit]
    video_pool = [(v['video_id'], v['video_path']) for v in anno_full]
    seeds = tuple(int(x) for x in args.rand_seeds.split(',') if x != '')
    classes = {'rekv': ReKVDiag, 'uniform': UniformDiag, 'novideo': NoVideoDiag, 'rekv_ctrl': ReKVCtrlDiag, 'frame_ctrl': FrameCtrlDiag}

    for mode in [m for m in args.modes.split(',') if m]:
        save_dir = os.path.join(args.save_dir, mode)
        os.makedirs(save_dir, exist_ok=True)
        an = classes[mode](anno=anno_full, sample_fps=args.sample_fps, qa_model=model, qa_processor=processor,
                           retrieve_size=args.retrieve_size, chunk_size=args.retrieve_chunk_size,
                           num_chunks=args.num_chunks, chunk_idx=args.chunk_idx, save_dir=save_dir,
                           rand_seeds=seeds, video_pool=video_pool)
        done = done_video_ids(f'{save_dir}/{args.num_chunks}_{args.chunk_idx}.partial.jsonl')
        an.anno = [v for v in an.anno if v['video_id'] not in done]
        logger.info(f"[{mode}] chunk {args.chunk_idx}/{args.num_chunks}: {len(an.anno)} videos to run, {len(done)} done")
        if an.anno:
            an.analyze(debug=args.debug)
        model.clear_cache()


if __name__ == "__main__":
    main()
