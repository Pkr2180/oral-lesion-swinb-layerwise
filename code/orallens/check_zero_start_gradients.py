import sys, torch
sys.path.insert(0, sys.argv[1])
import orallens as O
torch.manual_seed(0)
tid = 'swin_base_patch4_window12_384.ms_in22k_ft_in1k'
def steps(model, n):
    head = model.head_params(); hid = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in hid]
    opt = torch.optim.AdamW([{'params': body, 'lr': 1e-6}, {'params': head, 'lr': 1e-3}], weight_decay=0.05)
    for s in range(n):
        src = torch.rand(2, 3, 672, 672); boxes = O.boxes_full(2, 'cpu'); y = torch.tensor([1., 0.])
        out = model(src, boxes)
        logged = {k: v.float() for k, v in out[1].items() if k in ('global', 'zoom')}
        loss = O.wbce((out[0].float(), logged), y, torch.ones(2))
        opt.zero_grad(); loss.backward(); opt.step()
        yield s
m = O.SwinResidualMIL(tid, 384, pretrained=False)
for s in steps(m, 3):
    print('v5 step', s+1, 'scale', float(m.scale), 'mil.cls |w|', float(m.mil.cls.weight.abs().sum()), 'bias', float(m.mil.cls.bias))
t = O.TriLens(tid, 384, pretrained=False, zoom_frac=0.4)
for s in steps(t, 3):
    print('tri step', s+1, 'scale', float(t.scale), 'anchor |w|', float(t.anchor.cls.weight.abs().sum()), 'zoom |w|', float(t.zoom_head.cls.weight.abs().sum()), 'mix', t.mix.detach().tolist())
