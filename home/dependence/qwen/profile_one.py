import sys, time, torch, numpy as np
sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence/qwen')
T0 = time.time()
def P(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)
import qwen_gate as G
from PIL import Image
P('import done; torch threads', torch.get_num_threads())
S = G.Scorer(); P('model loaded')
grid = G.read_grid('qaego4d', '046bb09e-0bf5-40f0-af56-d6ef11eafcc0', None); P('read_grid', len(grid))
idx = list(range(0, 128, 2)); q = 'Where did I put the cup?'; ch = ['a', 'b', 'c', 'd']
m = S.model
for it in range(3):
    t = time.time()
    h, w = grid[0].shape[:2]; H, W = G.target_hw(h, w)
    fr = np.stack([np.asarray(Image.fromarray(grid[j]).resize((W, H), Image.BICUBIC)) for j in idx for _ in range(2)])
    t1 = time.time()
    text = S.proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': S.question_text(q, ch)}]}], tokenize=False, add_generation_prompt=True) + 'Best option: ('
    inp = S.proc(text=[text], return_tensors='pt', videos=[fr], video_metadata=[{'fps': 0.5, 'frames_indices': [j for j in idx for _ in range(2)], 'total_num_frames': len(grid)}], do_sample_frames=False, do_resize=False).to('cuda')
    torch.cuda.synchronize(); t2 = time.time()
    with torch.inference_mode():
        ve = m.model.get_video_features(inp['pixel_values_videos'].to(torch.bfloat16), inp['video_grid_thw'])
        torch.cuda.synchronize(); t3 = time.time()
        out = m(**inp, logits_to_keep=1)
        torch.cuda.synchronize(); t4 = time.time()
    P(f'iter {it}: resize {t1-t:.2f}  processor {t2-t1:.2f}  vision-only {t3-t2:.2f}  full forward {t4-t3:.2f}  tokens {inp["input_ids"].shape[1]}')
