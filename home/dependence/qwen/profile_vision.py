import sys, time, torch, numpy as np
sys.path.insert(0, '/home/haiqian001/vlm_agentic_rl/dependence/qwen')
T0 = time.time()
def P(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)
import qwen_gate as G
from PIL import Image
S = G.Scorer(); P('model loaded'); m = S.model; V = m.model.visual
grid = G.read_grid('qaego4d', '046bb09e-0bf5-40f0-af56-d6ef11eafcc0', None)
idx = list(range(0, 128, 2)); h, w = grid[0].shape[:2]; H, W = G.target_hw(h, w)
fr = np.stack([np.asarray(Image.fromarray(grid[j]).resize((W, H), Image.BICUBIC)) for j in idx for _ in range(2)])
inp = S.proc(text=['<|vision_start|><|video_pad|><|vision_end|>'], return_tensors='pt', videos=[fr], video_metadata=[{'fps': 0.5, 'frames_indices': [j for j in idx for _ in range(2)], 'total_num_frames': len(grid)}], do_sample_frames=False, do_resize=False).to('cuda')
pv, thw = inp['pixel_values_videos'].to(torch.bfloat16), inp['video_grid_thw']
def t(f, name):
    torch.cuda.synchronize(); s = time.time(); r = f(); torch.cuda.synchronize(); P(f'{name}: {time.time()-s:.2f}s'); return r
with torch.inference_mode():
    x0 = t(lambda: V.patch_embed(pv), 'patch_embed (Conv3d)')
    t(lambda: V.patch_embed(pv[:768*2]), 'patch_embed 2 组')
    t(lambda: V.fast_pos_embed_interpolate(thw), 'pos_embed_interpolate')
    t(lambda: V.rot_pos_emb(thw), 'rot_pos_emb')
    print('cudnn', torch.backends.cudnn.version(), 'torch', torch.__version__, flush=True)
    # 替换：Conv3d(stride=kernel) == Linear
    conv = V.patch_embed.proj
    lin = torch.nn.Linear(conv.weight[0].numel(), conv.out_channels, bias=conv.bias is not None, device='cuda', dtype=conv.weight.dtype)
    lin.weight.copy_(conv.weight.reshape(conv.out_channels, -1)); 
    if conv.bias is not None: lin.bias.copy_(conv.bias)
    x1 = t(lambda: lin(pv.view(-1, lin.in_features)), 'patch_embed (Linear)')
    print('最大差', (x0.float() - x1.float()).abs().max().item(), '均值', x0.float().abs().mean().item(), flush=True)
    t(lambda: V(pv, grid_thw=thw), 'visual 全部（Conv3d）')
    class PE(torch.nn.Module):
        def __init__(s, lin, embed_dim): super().__init__(); s.lin, s.embed_dim = lin, embed_dim
        def forward(s, x): return s.lin(x.view(-1, s.lin.in_features).to(s.lin.weight.dtype)).view(-1, s.embed_dim)
    V.patch_embed = PE(lin, conv.out_channels)
    t(lambda: V(pv, grid_thw=thw), 'visual 全部（Linear）')
