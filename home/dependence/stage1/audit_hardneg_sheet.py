import json, random, collections, os, textwrap
from decord import VideoReader, cpu
from PIL import Image, ImageDraw, ImageFont
OUT = '/projects/haiqian001/vlm_agentic_rl/dependence/audit_hardneg_1201'
d = json.load(open('/projects/haiqian001/vlm_agentic_rl/dependence/data/stage1_train_mc_hard.json'))
items = []
for v in d:
    for c in v['conversations']:
        hd = [(j, s) for j, s in zip(c.get('hard_idx', []), c.get('hard_sim', [])) if s <= 0.97][:8]
        if c.get('ev_idx') and hd:
            items.append((v, c, hd))
by = collections.defaultdict(list)
for x in items: by[x[1]['sub_category']].append(x)
rng = random.Random(0)
cats = sorted(by, key=lambda k: -len(by[k]))
pick = []
while len(pick) < 24:
    for k in cats:
        if len(pick) < 24 and by[k]:
            pick.append(by[k].pop(rng.randrange(len(by[k]))))
font = ImageFont.load_default()
W, H = 300, 169
meta = []
for qi, (v, c, hd) in enumerate(pick):
    vr = VideoReader(v['video_path'], ctx=cpu(0), num_threads=2)
    step = int(round(vr.get_avg_fps()) / 0.5); n_grid = len(range(0, len(vr), step))
    ev = [j for j in c['ev_idx'] if j < n_grid]
    evs = [ev[int((i + .5) * len(ev) / min(4, len(ev)))] for i in range(min(4, len(ev)))]
    hds = [(j, s) for j, s in hd if j < n_grid]
    frames = vr.get_batch([j * step for j in evs] + [j * step for j, _ in hds]).asnumpy()
    cols = 4; rows = 1 + (len(hds) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * W, 90 + rows * (H + 16)), 'white')
    dr = ImageDraw.Draw(sheet)
    txt = f"Q{qi} [{c['sub_category']}] {c['question']}\nchoices: {c['choices']}  ANSWER: {c['answer']}\nev windows(s): {[[round(a),round(b)] for a,b in c['temporal_windows']]}  ev grid n={len(ev)}"
    dr.multiline_text((4, 2), '\n'.join(textwrap.fill(t, 190) for t in txt.split('\n')), fill='black', font=font)
    for i, f in enumerate(frames):
        r, col = (0, i) if i < len(evs) else (1 + (i - len(evs)) // cols, (i - len(evs)) % cols)
        x, y = col * W, 90 + r * (H + 16)
        sheet.paste(Image.fromarray(f).resize((W, H)), (x, y + 14))
        if i < len(evs):
            lab = f'EVIDENCE t={evs[i]*2}s'; colr = 'green'
        else:
            j, s = hds[i - len(evs)]; dist = min(abs(j - e) for e in ev) * 2
            lab = f'HARD{i-len(evs)} t={j*2}s sim={s:.3f} d={dist}s'; colr = 'red'
        dr.text((x + 2, y), lab, fill=colr, font=font)
    sheet.save(f'{OUT}/q{qi:02d}.jpg', quality=85)
    meta.append({'q': qi, 'video_id': v['video_id'], 'sub': c['sub_category'], 'question': c['question'], 'answer': c['answer'], 'ev': ev, 'hard': hds})
    print(qi, c['sub_category'], '|', c['question'][:90], '| ans:', c['answer'], flush=True)
json.dump(meta, open(f'{OUT}/meta.json', 'w'), ensure_ascii=False, indent=1)
