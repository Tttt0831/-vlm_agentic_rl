"""
线A 第 0 阶段 · LongVT（RL 回看）依赖诊断，QAEgo4D-MC test。只推理。

用 vLLM 离线接口自己跑「思考 → crop_video → 作答」的循环，格式照搬官方（lmms-eval async_openai + LongVT MCP）：
  - 无 system prompt；user = 全局帧（逐帧 PNG image_url）+「题目\\n选项 + TOOL_PROMPT」+「\\nVideo 0 has video path: …」
  - 模型一轮输出拆成两条 assistant 消息（文字 / tool_calls），tool 消息为 image_url 列表（出错时为报错文字）
  - 工具 schema 从官方 MCP 服务端导出（crop_video_tool.json）；回看直接调用官方 mcp_server.crop_video
  - 官方 chat template tool_call_qwen2_5_vl.jinja；贪心解码 + 模型默认 repetition_penalty
差别：全局视图用稀疏 nframes=64（论文 sparse 设置；QAEgo4D 用 768 帧时全局已覆盖每一秒，回看拿不到新画面）。

每题：
  1. 自由运行（最多 3 轮工具调用），记录窗口、是否答对。
  2. 基线：调用工具前就强制作答（pre_tool）、不给视频（novideo）。
  3. 若第一次 crop_video 成功（窗口 W，长度 L）：保留到这次调用为止的输出不变，只换工具返回：
       real（W 本身）/ empty（调用了但不返回画面）/ rand_s0..2（同视频同长度随机窗口）/
       oracle_len（以标注窗口为中心、长度 L）/ oracle_tight（标注窗口 ±1 秒）
     每个条件：在 <answer> 处取 A–D 的 log 概率（强制作答）+ 贪心续写到 </answer>（自然作答）。
输出：<save_dir>/<tag>/<chunk>.jsonl，每题一行；按 qid 断点续跑。

[11-26 tmap 版] --time_map index / hybrid：LongVT 训练/官方评测为 1fps（第 i 帧≈第 i 秒），模型用帧序号表示时间；
稀疏 64 帧时它会把帧序号当秒数（RL 首跑 75% 窗口在 64 秒内结束，换算后与标注重叠 15%→54%）。
此选项把模型请求的 (s, e) 当作全局视图帧序号，换算为真实秒数 t = i × 时长/(n_global−1) 后再截取；
hybrid：结束 ≤ n_global−1 时当帧序号换算，否则当秒数原样使用（RL 首跑：结束≤63 的请求当帧序号与标注重叠 44%、
同长度随机 32%；结束>63 的两种理解都不优于随机，按秒数保留其窗口长度）。模型看到的对话不变。记录中 start/end 为模型原始参数，start_real/end_real 为实际截取窗口。
"""
import os
import io
import re
import sys
import json
import math
import time
import zlib
import base64
import random
import argparse
import importlib.util

LV = '/projects/haiqian001/vlm_agentic_rl/code/LongVT'
HERE = os.path.dirname(os.path.abspath(__file__))
ANNO = '/projects/haiqian001/vlm_agentic_rl/code/ReKV/data/qaego4d/test_mc.json'
VID_ROOT = '/projects/haiqian001/vlm_agentic_rl/code/ReKV'
TOOL_PROMPT = ("Think first, call **crop_video** if needed, then answer. Format strictly as:  <think>...</think>  "
               "<tool_call>...</tool_call> (if tools needed)  <answer>...</answer>.")
LETTERS = 'ABCDEFGH'


def stable_seed(*p):
    return zlib.crc32('|'.join(map(str, p)).encode()) & 0xffffffff


def load_mcp_server():
    sp = importlib.util.spec_from_file_location('longvt_mcp_server', f'{LV}/examples/video_tools/mcp_server.py')
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def pil_to_url(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def global_frames(path, nframes):
    import torch
    from qwen_vl_utils import fetch_video
    from torchvision.transforms.functional import to_pil_image
    v = fetch_video({'type': 'video', 'video': f'file://{path}', 'nframes': nframes,
                     'min_pixels': 28 * 28, 'max_pixels': 50176})
    return [to_pil_image(f) for f in v.to(torch.uint8)]


def video_duration(path):
    import decord
    vr = decord.VideoReader(path, num_threads=1)
    return len(vr) / vr.get_avg_fps()


def crop(mcp, path, s, e):
    """官方 crop_video；返回 tool 消息 content（image_url 列表或报错文字）与帧数。"""
    try:
        res = mcp.crop_video(video_path=path, start_time=float(s), end_time=float(e))
        content = [{'type': 'image_url', 'image_url': {'url': f'data:{c.mimeType};base64,{c.data}'}} for c in res]
        return content, len(content), None
    except Exception as ex:  # 与官方一致：把错误文字回传给模型
        msg = f'Error executing tool crop_video: {ex}'
        return [{'type': 'text', 'text': msg}], 0, str(ex)


TOOL_RE = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.S)
ANS_RE = re.compile(r'<answer>(.*?)(?:</answer>|$)', re.S)


def parse_turn(text):
    """把一轮输出拆成（工具调用之前的文字, 调用参数 or None）。与 hermes 解析一致：<tool_call> 之前为 content。"""
    m = TOOL_RE.search(text)
    if not m:
        return text, None
    content = text[:m.start()]
    try:
        j = json.loads(m.group(1))
        args = j.get('arguments', j)
        if isinstance(args, str):
            args = json.loads(args)
        return content, {'name': j.get('name', 'crop_video'), 'arguments': args}
    except Exception:
        return content, {'name': 'crop_video', 'arguments': None, 'raw': m.group(1)}


def extract_letter(text, choices):
    m = ANS_RE.findall(text or '')
    if not m:
        return None
    a = m[-1].strip()
    mm = re.match(r'^\(?([A-H])\b', a)
    if mm and LETTERS.index(mm.group(1)) < len(choices):
        return mm.group(1)
    norm = lambda s: re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()
    hit = [LETTERS[i] for i, c in enumerate(choices) if norm(c) and norm(c) == norm(a)]
    return hit[0] if len(hit) == 1 else None


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    uni = max(a[1], b[1]) - min(a[0], b[0])
    return inter / uni if uni > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--save_dir', default='/projects/haiqian001/vlm_agentic_rl/dependence/results/longvt_qaego4d')
    ap.add_argument('--nframes', type=int, default=64)
    ap.add_argument('--num_chunks', type=int, default=1)
    ap.add_argument('--chunk_idx', type=int, default=0)
    ap.add_argument('--limit_videos', type=int, default=0)
    ap.add_argument('--batch_q', type=int, default=16, help='每批处理的题数')
    ap.add_argument('--max_turn_tokens', type=int, default=4096)
    ap.add_argument('--max_cont_tokens', type=int, default=2048)
    ap.add_argument('--max_tool_calls', type=int, default=3)
    ap.add_argument('--time_map', choices=['none', 'index', 'hybrid'], default='none')
    a = ap.parse_args()

    out_dir = os.path.join(a.save_dir, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{a.num_chunks}_{a.chunk_idx}.jsonl')
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            try:
                done.add(json.loads(l)['qid'])
            except Exception:
                pass

    anno = json.load(open(ANNO))
    if a.limit_videos:
        anno = anno[:a.limit_videos]
    qs = []
    for v in anno:
        for qi, c in enumerate(v['conversations']):
            qs.append({'qid': f"{v['video_id']}#{qi}", 'video_id': v['video_id'],
                       'path': os.path.join(VID_ROOT, v['video_path']), 'question': c['question'],
                       'choices': c['choices'], 'answer': c['answer'],
                       'correct': LETTERS[c['choices'].index(c['answer'])],
                       'windows': c.get('temporal_windows', [])})
    per = math.ceil(len(qs) / a.num_chunks)
    qs = qs[a.chunk_idx * per:(a.chunk_idx + 1) * per]
    qs = [q for q in qs if q['qid'] not in done]
    print(f'[{a.tag}] chunk {a.chunk_idx}/{a.num_chunks}: {len(qs)} 题待跑，{len(done)} 题已完成', flush=True)
    if not qs:
        return

    from vllm import LLM, SamplingParams
    mcp = load_mcp_server()
    tools = json.load(open(os.path.join(HERE, 'crop_video_tool.json')))
    tmpl = open(f'{LV}/examples/eval/tool_call_qwen2_5_vl.jinja').read()
    llm = LLM(model=a.ckpt, trust_remote_code=True, max_model_len=40960, gpu_memory_utilization=0.9,
              limit_mm_per_prompt={'image': a.nframes + 128 * a.max_tool_calls + 8}, mm_processor_cache_gb=0,
              mm_processor_kwargs={'min_pixels': 28 * 28, 'max_pixels': 50176},  # 帧已缩到 ≤224²，此项只限制启动时的显存估算
              seed=0)
    tok = llm.get_tokenizer()
    base_sp = llm.get_default_sampling_params()  # 模型 generation_config（repetition_penalty=1.05 等）

    rep = getattr(base_sp, 'repetition_penalty', 1.0) or 1.0
    print(f'[{a.tag}] 模型默认采样参数: {base_sp}; 使用 repetition_penalty={rep}, temperature=0', flush=True)

    def sp(**kw):
        return SamplingParams(temperature=0.0, repetition_penalty=rep, seed=0, **kw)

    # 字母 token：Qwen2 分词会把 '>' 和字母合并（'<answer>B' → '<','answer','>B'），
    # 所以在 '<answer' 处截断，比较 '>A'…'>D' 这四个单 token 的概率（与模型自然生成时的切分一致）。
    PREFIX = '<answer'
    pre_ids = tok.encode(PREFIX, add_special_tokens=False)
    letter_ids = {}
    for L in LETTERS[:4]:
        ids = tok.encode(PREFIX + '>' + L, add_special_tokens=False)
        assert ids[:len(pre_ids)] == pre_ids and len(ids) == len(pre_ids) + 1, (L, ids, tok.convert_ids_to_tokens(ids))
        letter_ids[L] = ids[-1]
    print(f'[{a.tag}] 字母 token: {{{", ".join(f"{L}:{tok.convert_ids_to_tokens([t])[0]}" for L, t in letter_ids.items())}}}', flush=True)

    def chat(convs, params, **kw):
        return llm.chat(convs, params, chat_template=tmpl, tools=tools, use_tqdm=False, **kw)

    def score(convs):
        """在 <answer> 处取各字母 log 概率。"""
        outs = chat([c + [{'role': 'assistant', 'content': PREFIX}] for c in convs],
                    sp(max_tokens=1, logprobs=20), add_generation_prompt=False, continue_final_message=True)
        res = []
        for o in outs:
            lp = o.outputs[0].logprobs[0]
            floor = min(x.logprob for x in lp.values()) - 1.0
            res.append({L: (lp[t].logprob if t in lp else floor) for L, t in letter_ids.items()})
        return res

    def cont(convs):
        outs = chat(convs, sp(max_tokens=a.max_cont_tokens, stop=['</answer>', '</tool_call>'],
                              include_stop_str_in_output=True))
        return [o.outputs[0].text for o in outs]

    fout = open(out_path, 'a')
    for b0 in range(0, len(qs), a.batch_q):
        t0 = time.time()
        B = qs[b0:b0 + a.batch_q]
        frame_cache = {}  # 同一视频的几道题只解码一次全局帧
        for q in B:
            if q['path'] not in frame_cache:
                frame_cache[q['path']] = (video_duration(q['path']),
                                          [pil_to_url(im) for im in global_frames(q['path'], a.nframes)])
            q['dur'], urls = frame_cache[q['path']]
            text = q['question'].strip() + '\n' + '\n'.join(f'{LETTERS[i]}. {c}' for i, c in enumerate(q['choices']))
            q['user'] = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': u}} for u in urls] +
                          [{'type': 'text', 'text': text.strip() + ' ' + TOOL_PROMPT},
                           {'type': 'text', 'text': f"\nVideo 0 has video path: {q['path']}"}]}]
            q['n_global'] = len(urls)
            ws = [w for w in q['windows'] if w[1] > w[0]]
            q['gt'] = (min(w[0] for w in ws), max(w[1] for w in ws)) if ws else None

        # ---- 1. 自由运行 ----
        for q in B:
            q['conv'] = list(q['user'])
            q['calls'] = []
            q['final'] = None
        active = list(B)
        for turn in range(a.max_tool_calls + 1):
            if not active:
                break
            outs = chat([q['conv'] for q in active], sp(max_tokens=a.max_turn_tokens, stop=['</tool_call>', '</answer>'],
                                                         include_stop_str_in_output=True))
            nxt = []
            for q, o in zip(active, outs):
                text = o.outputs[0].text
                content, call = parse_turn(text)
                if call is None or turn == a.max_tool_calls:
                    q['final'] = text
                    q['truncated'] = o.outputs[0].finish_reason == 'length'
                    continue
                args = call.get('arguments') or {}
                s, e = args.get('start_time'), args.get('end_time')
                rs = re_ = None
                if s is not None and e is not None:
                    try:
                        rs, re_ = float(s), float(e)
                        as_index = a.time_map == 'index' or (a.time_map == 'hybrid' and re_ <= q['n_global'] - 1)
                        if as_index:  # 帧序号 → 真实秒数
                            k = q['dur'] / max(1, q['n_global'] - 1)
                            rs, re_ = rs * k, min(re_ * k, q['dur'] - 0.05)
                    except Exception:
                        rs = re_ = None
                tc, nimg, err = crop(mcp, q['path'], rs, re_) if (rs is not None and re_ is not None) else \
                    ([{'type': 'text', 'text': 'Error executing tool crop_video: missing start_time/end_time'}], 0, 'missing args')
                rec = {'turn': turn, 'start': s, 'end': e, 'start_real': rs, 'end_real': re_,
                       'unit': ('index' if (rs is not None and a.time_map != 'none' and as_index) else 'seconds'),
                       'n_frames': nimg, 'error': err, 'content_before': content}
                if not q['calls']:  # 第一次调用：保存回放用的前缀
                    q['prefix'] = q['conv'] + [{'role': 'assistant', 'content': content},
                                               {'role': 'assistant', 'tool_calls': [{'id': 'call_0', 'type': 'function',
                                                'function': {'name': 'crop_video', 'arguments': json.dumps(args)}}]}]
                    q['real_tool'] = tc
                q['calls'].append(rec)
                q['conv'] = q['conv'] + [{'role': 'assistant', 'content': content},
                                         {'role': 'assistant', 'tool_calls': [{'id': f'call_{turn}', 'type': 'function',
                                          'function': {'name': 'crop_video', 'arguments': json.dumps(args)}}]},
                                         {'role': 'tool', 'tool_call_id': f'call_{turn}', 'name': 'crop_video', 'content': tc}]
                nxt.append(q)
            active = nxt

        # ---- 2. 基线 ----
        base_pre = score([q['user'] for q in B])
        nov = [[{'role': 'user', 'content': [c for c in q['user'][0]['content'] if c['type'] == 'text']}] for q in B]
        base_nov = score(nov)

        # ---- 3. 替换工具返回 ----
        jobs = []  # (q, cond, window, tool_content)
        for q in B:
            c0 = q['calls'][0] if q['calls'] else None
            if not c0 or c0['error'] or c0['n_frames'] == 0:
                continue
            s, e = float(c0['start_real']), float(c0['end_real'])
            L = e - s
            dur = q['dur'] - 0.05
            jobs.append((q, 'real', (s, e), q['real_tool']))
            jobs.append((q, 'empty', None, []))
            for k in range(3):
                rng = random.Random(stable_seed(q['qid'], 'rand', k))
                rs = rng.uniform(0, max(0.0, dur - L))
                w = (rs, min(dur, rs + L))
                jobs.append((q, f'rand_s{k}', w, None))
            if q['gt']:
                c = (q['gt'][0] + q['gt'][1]) / 2
                ls = min(max(0.0, c - L / 2), max(0.0, dur - L))
                jobs.append((q, 'oracle_len', (ls, min(dur, ls + L)), None))
                ts, te = max(0.0, q['gt'][0] - 1), min(dur, q['gt'][1] + 1)
                if te - ts < 2:
                    te = min(dur, ts + 2)
                jobs.append((q, 'oracle_tight', (ts, te), None))
        convs, meta = [], []
        for q, cond, w, tc in jobs:
            nimg = None
            if tc is None:
                tc, nimg, err = crop(mcp, q['path'], w[0], w[1])
                if err:
                    continue
            convs.append(q['prefix'] + [{'role': 'tool', 'tool_call_id': 'call_0', 'name': 'crop_video', 'content': tc}])
            meta.append((q, cond, w, nimg if nimg is not None else sum(1 for c in tc if c['type'] == 'image_url')))
        scores = score(convs) if convs else []
        conts = cont(convs) if convs else []

        res = {q['qid']: {} for q in B}
        for (q, cond, w, nimg), lp, ct in zip(meta, scores, conts):
            res[q['qid']][cond] = {'window': w, 'n_frames': nimg, 'letter_logp': lp, 'logp_correct': lp[q['correct']],
                                   'cont': ct[-400:], 'pred': extract_letter(ct, q['choices']),
                                   'acc': float(extract_letter(ct, q['choices']) == q['correct']),
                                   'wants_more_tool': '</tool_call>' in ct}
        for q, bp, bn in zip(B, base_pre, base_nov):
            pred = extract_letter(q['final'], q['choices'])
            c0 = q['calls'][0] if q['calls'] else None
            row = {'qid': q['qid'], 'video_id': q['video_id'], 'question': q['question'], 'choices': q['choices'],
                   'correct': q['correct'], 'gt_window': q['gt'], 'dur': q['dur'], 'n_global': q['n_global'],
                   'calls': [{k: v for k, v in c.items() if k != 'content_before'} for c in q['calls']],
                   'first_call_text': (c0['content_before'][-600:] if c0 else None),
                   'final_text': (q['final'] or '')[-600:], 'truncated': q.get('truncated'),
                   'pred_free': pred, 'acc_free': float(pred == q['correct']),
                   'iou_first': (iou((float(c0['start_real']), float(c0['end_real'])), q['gt'])
                                 if c0 and q['gt'] and not c0['error'] else None),
                   'pre_tool': {'letter_logp': bp, 'logp_correct': bp[q['correct']]},
                   'novideo': {'letter_logp': bn, 'logp_correct': bn[q['correct']]},
                   'conds': res[q['qid']]}
            fout.write(json.dumps(row, ensure_ascii=False) + '\n')
        fout.flush()
        print(f'[{a.tag}] batch {b0 // a.batch_q}: {len(B)} 题, {len(convs)} 个替换条件, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
