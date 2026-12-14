"""
M0：为 QAEgo4D 与 CG-Bench LR（benchmark v1.1）算 SigLIP-so400m 特征（cc_train 环境；读帧用 qwen_gate.read_grid，PyAV）。
- 帧：0.5fps 网格（QAEgo4D 读预抽网格视频 cache/qaego4d_grid448 第 j 帧；CG 读 1fps/448 缓存 step=int(round(fps)/0.5)），
  与 qwen/qwen_gate.py 的 read_grid 完全一致 → 第 j 行特征 = 网格第 j 帧。
- 文字：每道题两种文本——仅问题（q），问题+选项（qo）；SigLIP 要求 padding='max_length'（64），超长截断。
输出：<out>/<dataset>/frames/<video_id>.npy（fp16，L2 归一化，[n_grid, 1152]）；<out>/<dataset>/text.jsonl（每题 video_id/question/occ + 两个向量）。
"""
import os, sys, json, glob, argparse
from collections import defaultdict
import numpy as np
import torch
from transformers import SiglipModel
sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence/qwen')

SIGLIP = glob.glob('/projects/_hdd/haiqian001/hf_cache/hub/models--google--siglip-so400m-patch14-384/snapshots/*')[0]
GRID = '/projects/haiqian001/vlm_agentic_rl/cache/qaego4d_grid448'
REKV = '/projects/haiqian001/vlm_agentic_rl/code/ReKV'
LETTERS = 'ABCDEFGH'


def grid_frames(dataset, v):
    import qwen_gate as G  # 需要 av；文字部分不用，故延迟导入
    vpath = v['video_path'] if os.path.isabs(v['video_path']) else os.path.join(REKV, v['video_path'])
    return G.read_grid('qaego4d' if dataset == 'qaego4d' else 'cg', v['video_id'], vpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['qaego4d', 'cgbench_lr', 'cg_train', 'cg_val'])
    ap.add_argument('--anno', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--limit_videos', type=int, default=0, help='只处理前 n 个视频（测试用）')
    ap.add_argument('--part', default='all', choices=['all', 'text', 'images'],
                    help='text 需要 sentencepiece（rekv/longvt 环境，可在 CPU 跑）；images 只用图像处理器（cc_train，GPU）')
    a = ap.parse_args()
    od = f'{a.out}/{a.dataset}'
    os.makedirs(f'{od}/frames', exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    dt = torch.float16 if dev == 'cuda' else torch.float32
    model = SiglipModel.from_pretrained(SIGLIP, torch_dtype=dt).to(dev).eval()
    anno = json.load(open(a.anno))
    if a.limit_videos:
        anno = anno[:a.limit_videos]
    if a.part in ('all', 'text'):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(SIGLIP)
        do_text(a, od, anno, tok, model, dev)
    if a.part in ('all', 'images'):
        from transformers import AutoImageProcessor
        do_images(a, od, anno, AutoImageProcessor.from_pretrained(SIGLIP), model, dev, dt)


def do_text(a, od, anno, tok, model, dev):

    # 文字特征
    rows = []
    for v in anno:
        occ = defaultdict(int)
        for c in v['conversations']:
            occ[c['question']] += 1
            opts = ' '.join(f'({LETTERS[i]}) {x}' for i, x in enumerate(c['choices']))
            rows.append({'video_id': v['video_id'], 'question': c['question'], 'occ': occ[c['question']],
                         'q': c['question'], 'qo': f"{c['question']} {opts}",
                         'opts': [f"{c['question']} {x}" for x in c['choices']]})
    with torch.inference_mode():
        for key in ('q', 'qo'):
            for b in range(0, len(rows), 128):
                tx = tok([r[key] for r in rows[b:b + 128]], padding='max_length', max_length=64, truncation=True, return_tensors='pt')
                f = model.get_text_features(input_ids=tx['input_ids'].to(dev))
                f = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()
                for r, x in zip(rows[b:b + 128], f):
                    r['t_' + key] = [round(float(y), 5) for y in x]
        # 每个选项单独与问题拼接（M1 查询变体：逐选项匹配取最大）
        flat = [(i, s) for i, r in enumerate(rows) for s in r['opts']]
        for b in range(0, len(flat), 128):
            tx = tok([s for _, s in flat[b:b + 128]], padding='max_length', max_length=64, truncation=True, return_tensors='pt')
            f = torch.nn.functional.normalize(model.get_text_features(input_ids=tx['input_ids'].to(dev)).float(), dim=-1).cpu().numpy()
            for (i, _), x in zip(flat[b:b + 128], f):
                rows[i].setdefault('t_opts', []).append([round(float(y), 5) for y in x])
    with open(f'{od}/text.jsonl', 'w') as fo:
        for r in rows:
            fo.write(json.dumps({k: r[k] for k in ('video_id', 'question', 'occ', 't_q', 't_qo', 't_opts')}, ensure_ascii=False) + '\n')
    print(f'{a.dataset}: 文字特征 {len(rows)} 题', flush=True)


def do_images(a, od, anno, proc, model, dev, dt):
    for vi, v in enumerate(anno):
        fp = f"{od}/frames/{v['video_id']}.npy"
        if os.path.exists(fp):
            continue
        grid = grid_frames(a.dataset, v)
        feats = []
        with torch.inference_mode():
            for b in range(0, len(grid), a.batch):
                x = proc(images=grid[b:b + a.batch], return_tensors='pt')['pixel_values'].to(dev, dt)
                f = model.get_image_features(pixel_values=x)
                feats.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        np.save(fp, np.concatenate(feats).astype(np.float16))
        n_grid = len(grid)
        del grid
        if vi % 20 == 0:
            print(f'{a.dataset}: {vi + 1}/{len(anno)} 视频，n_grid={n_grid}', flush=True)
    print(f'{a.dataset}: done', flush=True)


if __name__ == '__main__':
    main()
