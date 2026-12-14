"""第 1 阶段训练标注：CG-Bench 6 个领域 → ReKV 格式（video_path 指向 1fps/448 缓存），按视频 9:1 划分训练/验证。"""
import json, ast, os, random, collections
D = '/projects/haiqian001/vlm_agentic_rl'
DOMAINS = ["Instruction & Knowledge", "Embodied Expert", "Sports & Exercise", "Driving", "Humor/funny", "Security & Health"]
a = json.load(open(f'{D}/data/cgbench/cgbench.json'))
vids = collections.OrderedDict(); bad = 0
for r in a:
    if r['domain'] not in DOMAINS:
        continue
    ch = ast.literal_eval(r['choices']) if isinstance(r['choices'], str) else r['choices']
    ci = ast.literal_eval(r['clue_intervals']) if isinstance(r['clue_intervals'], str) else r['clue_intervals']
    L = 'ABCDEFGH'
    if L.index(r['right_answer']) >= len(ch) or ch[L.index(r['right_answer'])] != r['answer']:
        bad += 1; continue
    v = vids.setdefault(r['video_uid'], {'video_id': r['video_uid'], 'video_path': f"{D}/cache/cgbench_1fps_448/{r['video_uid']}.mp4",
                                         'duration': int(r['duration']), 'domain': r['domain'], 'conversations': []})
    v['conversations'].append({'question': r['question'], 'choices': ch, 'answer': r['answer'],
                               'temporal_windows': [[float(s), float(e)] for s, e in ci],
                               'sub_category': r['sub_category'], 'qid': str(r['qid'])})
allv = list(vids.values())
miss = [v['video_id'] for v in allv if not os.path.exists(v['video_path'])]
test_lr = {v['video_id'] for v in json.load(open(f'{D}/dependence/data/cgbench_liferecord_mc.json'))}
overlap = test_lr & set(vids)
rng = random.Random(2026); ids = sorted(vids); rng.shuffle(ids)
nval = max(1, round(0.1 * len(ids))); val = set(ids[:nval])
tr = [v for v in allv if v['video_id'] not in val]; va = [v for v in allv if v['video_id'] in val]
json.dump(tr, open(f'{D}/dependence/data/stage1_train_mc.json', 'w'), ensure_ascii=False)
json.dump(va, open(f'{D}/dependence/data/stage1_val_mc.json', 'w'), ensure_ascii=False)
nq = lambda vs: sum(len(v['conversations']) for v in vs)
print(f"视频 {len(allv)}（缺文件 {len(miss)}）、题 {nq(allv)}（答案字母不符 {bad}）；与 Life Record 测试集重叠视频 {len(overlap)}")
print(f"训练 {len(tr)} 视频 / {nq(tr)} 题；验证 {len(va)} 视频 / {nq(va)} 题")
print("训练各领域题数:", dict(collections.Counter(v['domain'] for v in tr for _ in v['conversations'])))
print("无线索区间的题:", sum(1 for v in allv for c in v['conversations'] if not c['temporal_windows']))
