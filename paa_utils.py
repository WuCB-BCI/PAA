"""修复：两个训练入口共用的设备、数据划分和源域映射逻辑。"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy.optimize import linear_sum_assignment
from DataProcess import get_dataset_cross_session1, get_dataset_cross_allsession


def prepare(p):
    device = torch.device(p.get('device') or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if p['src_set'] == p['tar_set']:
        raise ValueError('Cross-corpus evaluation needs different domains')
    load = {'session1': get_dataset_cross_session1, 'allsession': get_dataset_cross_allsession}
    target, source = load[p['data_set']](p['datapath'], p['src_set'], p['tar_set'])
    return batches(p, device, source, target)


def batches(p, device, source, target):

    sx, sy = (torch.from_numpy(source[k]) for k in ('feature', 'label'))
    tx, ty = (torch.from_numpy(target[k]) for k in ('feature', 'label'))
    test_x, test_y = tx, ty
    held = p.get('held_out')
    if held is not None:
        mask = torch.from_numpy(target['subject'] == str(held))
        if not mask.any() or mask.all():
            raise ValueError(f'Invalid held_out subject {held}')
        test_x, test_y, tx = tx[mask], ty[mask], tx[~mask]

    if not torch.all(sy.sum(1) == 1) or not torch.all(ty.sum(1) == 1):
        raise ValueError('Invalid label encoding. Check III/IV/V preprocessing.')
    bs = min(p['batchsize'], len(sx), len(tx))
    if bs < 2 or p['max_iter'] < 1:
        raise ValueError('Need at least two samples per batch and one epoch')
    kwargs = dict(batch_size=bs, shuffle=True, drop_last=True)
    train = DataLoader(TensorDataset(sx, sy), **kwargs)
    adapt = DataLoader(TensorDataset(tx), **kwargs)
    Path(p.get('savepath', '.')).mkdir(parents=True, exist_ok=True)
    return device, train, adapt, min(len(train), len(adapt)), sx, sy, test_x, test_y


@torch.no_grad()
def refresh_source(model, x, y, heads=()):
    z = model.fea_extrator_f(x)
    model.P = (y.T @ z) / (y.sum(0)[:, None] + 1)
    truth = y.argmax(1).cpu().numpy()
    for head in (*heads, model):
        head.stored_mat = head.V @ model.P.T
        pred = ((z @ head.U.T) @ head.stored_mat).argmax(1).cpu().numpy()
        n = model.num_of_class
        votes = np.bincount(pred*n + truth, minlength=n*n).reshape(n,n)
        _, head.cluster_label = linear_sum_assignment(-votes - np.eye(n)/(n+1))
    return pred, truth


def align_probs(probs, mapping):

    return probs.index_select(1, torch.as_tensor(np.argsort(mapping), device=probs.device))

def load_state(path, device):
    import inspect
    kw = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location=device, **kw)
