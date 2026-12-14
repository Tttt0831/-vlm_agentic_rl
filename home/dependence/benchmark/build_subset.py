"""生成依赖/记忆研究用的精简 benchmark（v1，2026-12-01 user 定）。只看标注，不看模型结果；生成后清单固定不改。
测试：QAEgo4D 位置/物体动作/颜色/是否（主）+ 计数（附加项，v1.1 加回）；CG-Bench Life Record Entity/Event/Text Perception。
训练/验证：CG-Bench 另外 6 个领域，同样三类感知。
每题带 short=单一证据窗口且总长 ≤30s（可选的附加规则，是否启用另定）。
键 = (video_id, question, 同视频同问题的出现序号)，与 analyze.keyed 一致。
输出：benchmark/subset_v1.json（键清单 + 元数据），以及可直接喂给诊断/训练脚本的子集标注（/projects/.../dependence/data/*_v1.json）。"""
import json, sys, collections, os, re
sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence'); import analyze as A
DATA = '/projects/haiqian001/vlm_agentic_rl/dependence/data'
SRC = {'qaego4d': '/projects/haiqian001/vlm_agentic_rl/code/ReKV/data/qaego4d/test_mc.json',
       'cgbench_lr': f'{DATA}/cgbench_liferecord_mc.json',
       'cg_train': f'{DATA}/stage1_train_mc_hard.json', 'cg_val': f'{DATA}/stage1_val_mc_hard.json'}
KEEP_Q = {'位置', '物体/动作', '颜色', '是否', '计数'}
AUX = {'计数'}  # 附加项：单独报、不进主分数；升级条件见 README
KEEP_CG = {'Entity Perception', 'Event Perception', 'Text Perception'}
out, summ = {}, {}
for name, path in SRC.items():
    anno = json.load(open(path)); keys = []; sub = []; occ = collections.defaultdict(int)
    for v in anno:
        conv = []
        for c in v['conversations']:
            occ[(v['video_id'], c['question'])] += 1
            t = A.qtype_qaego4d(c['question']) if name == 'qaego4d' else c['sub_category']
            if t not in (KEEP_Q if name == 'qaego4d' else KEEP_CG):
                continue
            w = c.get('temporal_windows', [])
            short = len(w) == 1 and (w[0][1] - w[0][0]) <= 30
            keys.append({'video_id': v['video_id'], 'question': c['question'], 'occ': occ[(v['video_id'], c['question'])], 'type': t, 'short': short, 'counting': bool(re.search(r'\bhow many\b', c['question'], re.I)), 'track': 'aux' if (name == 'qaego4d' and t in AUX) else 'main'})
            conv.append(c)
        if conv:
            sub.append({**v, 'conversations': conv})
    out[name] = keys
    dst = f"{DATA}/{os.path.basename(path).replace('.json', '')}_v1.json".replace('/test_mc_v1', '/qaego4d_test_mc_v1')
    json.dump(sub, open(dst, 'w'), ensure_ascii=False)
    cnt = collections.Counter(k['type'] for k in keys); cs = collections.Counter(k['type'] for k in keys if k['short'])
    summ[name] = {'n': len(keys), 'n_short': sum(cs.values()), 'videos': len(sub), 'by_type': {t: [cnt[t], cs[t]] for t in cnt}, 'anno_file': dst}
    print(f"{name:11s} 题 {len(keys):5d}（short {sum(cs.values())}）视频 {len(sub):4d}  " + '；'.join(f'{t} {cnt[t]}/{cs[t]}' for t in sorted(cnt, key=lambda x: -cnt[x])) + f'  → {dst}')
json.dump({'version': 'v1.1', 'date': '2026-12-01', 'summary': summ, 'keys': out}, open('/home/haiqian001/vlm_agentic_rl/dependence/benchmark/subset_v1.json', 'w'), ensure_ascii=False, indent=0)
