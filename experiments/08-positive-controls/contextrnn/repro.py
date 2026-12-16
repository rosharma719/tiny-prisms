"""ContextRNN few-shot compositional generalization, at matched trial budgets.

Reproduces Sec. 4.4 / Fig. 6 of Shan, Minni & Duncker (NeurIPS 2025),
"Separating the what and how of compositional computation ...", using the
authors' released code (github.com/dunckerlab/contextrnn @ 4f8abe75), imported
unmodified. The authors did not release configs or trained models, so the
hyperparameters below are reconstructed from the paper's appendix (Table C.1,
Sec. C.2, Appendix E) and the code's defaults; see README.md for which values
are read from the paper and which are guesses.

Protocol (paper): pretrain sequentially on M'Pro (PRO_S), M'Anti (ANTI_S),
MemoryPro (PRO_M); then learn MemoryAnti (ANTI_M) one trial at a time.
  contextrnn   : executor RNN frozen, only the task model ("what" system) learns
  owp          : leaky RNN pretrained with orthogonal weight projection, full fine-tune with projection
  hyper        : hypernetwork RNN pretrained sequentially, full fine-tune (new task embedding)
  adam_scratch : leaky RNN from random init, plain Adam (this is the paper's "Adam" curve)
  adam_ft      : leaky RNN pretrained with plain Adam, full fine-tune with plain Adam (added)
All methods see the same number of MemoryAnti trials (batch size 1) and are
scored on the same 200 fresh MemoryAnti test trials at each budget.

Usage:
  python repro.py pretrain <method> <seed> --upstream DIR --out DIR
  python repro.py fewshot  <method> <seed> --upstream DIR --out DIR
"""
import argparse
import json
import os
import pickle
import sys
import time
from copy import deepcopy

import numpy as np
import torch

BUDGETS = [0, 4, 8, 16, 20, 32, 40, 64, 128, 256, 512]
PRETRAIN_TASKS = ['PRO_S', 'ANTI_S', 'PRO_M']
NEW_TASK = 'ANTI_M'

# Shared task/data settings. Paper values: nx=8 and theta in {0, pi/4, ...} (App. A),
# sig_s=0.05 (App. A.2), min_Te=5 and p_stay=0.9 (Table C.1), dim_s=5, dim_y=3 (Sec. 3.2),
# response weight 1 vs 0.2 elsewhere (Sec. C.3), batch 256 and 1000 batches per task (Sec. C.2),
# strict performance criterion (Sec. C.3). epoch_type=1 (fixation and delay share one
# context 'F/D'): the released task model assumes distinct epochs look different and fails
# with epoch_type=2, where F and D are identical observations.
# fixation_type, n_skip, reg_act: code defaults (not stated in the paper).
DATA = dict(dim_s=5, dim_y=3, sig_s=0.05, p_stay=0.9, min_Te=5, nx=8, d_stim=np.pi / 4,
            epoch_type=1, fixation_type=1, min_Te_R=None, p_stay_R=None)
LOSS = dict(w_fix=0.2, n_skip=0, reg_act=0)
TRAIN = dict(batch_size=256, num_iter=1000, n_trials_ts=200, strict=True, ckpt_step=50,
             verbose=True, retrain=True)

CONFIGS = {
    # Table C.1: alpha 0.1, sigma_r 0.05, ReLU, 256 units, rank 3 per context.
    # Sec. C.2: eta_z=0.001, x0.5 after each task for contexts with p(z|c)>0.001; L2 1e-5 for those.
    # 'gating3_ioZ' in the authors' run names -> gating_type=3, per-context input/output layers.
    'contextrnn': dict(train_fn='train_cxtrnn_sequential', dim_hid=256, alpha=0.1, sig_r=0.05,
                       nonlin='relu', gating_type=3, share_io=False, optim='AdamGated', lr=0.001,
                       weight_decay=1e-5, wd_z_eps=0.001, lr_z_eps=0.001, gamma=0.5,
                       info_type='z', use_task_model=True, task_model_ntrials=512,
                       task_list=PRETRAIN_TASKS),
    # Sec. C.2: vanilla baselines lr 0.01, L2 1e-5. alpha_cov (OWP lambda) not stated: code default.
    'owp': dict(train_fn='train_leakyrnn_sequential', dim_hid=256, alpha=0.1, sig_r=0.05,
                nonlin='relu', optim='AdamWithProj', lr=0.01, weight_decay=1e-5, use_proj=True,
                alpha_cov=0.001, info_type='c', task_list=PRETRAIN_TASKS + [NEW_TASK],
                save_after_itask=2),
    'adam_ft': dict(train_fn='train_leakyrnn_sequential', dim_hid=256, alpha=0.1, sig_r=0.05,
                    nonlin='relu', optim='AdamWithProj', lr=0.01, weight_decay=1e-5, use_proj=False,
                    info_type='c', task_list=PRETRAIN_TASKS + [NEW_TASK], save_after_itask=2),
    # App. E: output dim 2000 (34 chunks), embeddings 32, two 32-d hidden layers, CL reg 1,
    # orthogonal reg 0.001, grad clip 1, Adam lr 0.001, L2 1e-5. alpha/sig_r as the RNNs.
    'hyper': dict(train_fn='train_hyperrnn_sequential', dim_hid=256, alpha=0.1, sig_r=0.05,
                  nonlin='relu', dim_embed=32, dim_chunk=32, dim_hnet=32, dim_o=2000, beta=1.0,
                  lambda_ortho=0.001, max_norm=1.0, optim='Adam', lr=0.001, weight_decay=1e-5,
                  info_type='c', task_list=PRETRAIN_TASKS + [NEW_TASK], save_after_itask=2),
}
CONFIGS['adam_scratch'] = dict(CONFIGS['adam_ft'])  # same net and optimizer, no pretraining


class StopAfterPretraining(Exception):
    pass


def import_upstream(upstream):
    sys.path.insert(0, upstream)
    import train as T  # noqa: E402  (authors' module, unmodified)
    return T


def full_config(method, seed, out):
    cfg = dict(DATA, **LOSS, **TRAIN, **CONFIGS[method])
    cfg['seed'] = seed
    cfg['save_dir'] = os.path.join(out, f'{method}_sd{seed}')
    return cfg


def pretrain(T, method, seed, out):
    if method == 'adam_scratch':
        return
    cfg = full_config(method, seed, out)
    os.makedirs(cfg['save_dir'], exist_ok=True)
    with open(cfg['save_dir'] + '/config.json', 'w') as f:
        json.dump({k: (v if not isinstance(v, float) or np.isfinite(v) else str(v)) for k, v in cfg.items()}, f, indent=1)
    t0 = time.time()
    fn = getattr(T, cfg['train_fn'])
    if method == 'contextrnn':
        _, _, ts_loss, ts_perf = fn(**cfg)
    else:
        # The baselines' task_list includes MemoryAnti (its one-hot input / task embedding
        # must exist), but pretraining stops after task index 2, as in the authors'
        # few-shot script which loads model_after_itask2. Stop the run as soon as the
        # training loop asks for the first MemoryAnti batch.
        Orig = T.TaskDataset

        class Guard(Orig):
            def __init__(self, n_trials=64, task='PRO_D', **kw):
                if task == NEW_TASK and n_trials == cfg['batch_size']:
                    raise StopAfterPretraining
                super().__init__(n_trials=n_trials, task=task, **kw)

        T.TaskDataset = Guard
        try:
            fn(**cfg)
        except StopAfterPretraining:
            pass
        finally:
            T.TaskDataset = Orig
    json.dump({'seconds': time.time() - t0}, open(cfg['save_dir'] + '/pretrain_time.json', 'w'))


def make_test_loaders(T, task_list, z_list, n=200):
    loaders = []
    for task in task_list:
        ds = T.TaskDataset(n_trials=n, task=task, task_list=task_list, z_list=z_list,
                           info_type=('z' if z_list is not None else 'c'), **DATA)
        loaders.append(torch.utils.data.DataLoader(ds, batch_size=n, collate_fn=T.collate_fn))
    return loaders


def fewshot(T, method, seed, out):
    cfg = full_config(method, seed, out)
    rng_seed = 1000 + seed  # same test and training trials for every method of a seed
    T.set_deterministic(rng_seed)
    task_list = PRETRAIN_TASKS + [NEW_TASK]
    device = torch.device('cpu')
    loss_kwargs = dict(LOSS)
    if method == 'contextrnn':
        z_list = T.get_z_list(task_list, DATA['epoch_type'])
    else:
        z_list = None
    # Fixed held-out trials (same across methods for a given seed).
    test_loaders = make_test_loaders(T, task_list, z_list if method == 'contextrnn' else None)
    np.random.seed(rng_seed + 1)
    tr = T.TaskDataset(n_trials=max(BUDGETS), task=NEW_TASK, task_list=task_list, z_list=z_list,
                       info_type=('z' if method == 'contextrnn' else 'c'), **DATA)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if method == 'contextrnn':
        pre = dict(cfg)
        pre['retrain'] = False
        model, _, _, _ = T.train_cxtrnn_sequential(**pre)
        with open(cfg['save_dir'] + '/task_model.pkl', 'rb') as f:
            task_model = pickle.load(f)
        # --- verbatim logic of train_few_shot.train_cxtrnn_sequential_few_shot ---
        itask_new = len(PRETRAIN_TASKS)
        task_model.nc += 1
        nz = task_model.nz
        Lambda_pad = np.ones((1, nz, nz)); Lambda_pad /= Lambda_pad.sum(axis=-1, keepdims=True)
        task_model.Lambda = np.concatenate((task_model.Lambda, Lambda_pad), axis=0)
        task_model.transition_counts = np.concatenate((task_model.transition_counts, np.zeros((1, nz, nz))), axis=0)
        task_model.familiar_cx = np.concatenate((task_model.familiar_cx, np.zeros((1, task_model.nx))), axis=0)
        task_model.n_epochs_each_task += [len(set(T.task_epoch(NEW_TASK, epoch_type=DATA['epoch_type']).split('->')))]
        for p in model.parameters():
            p.requires_grad_(False)  # executor frozen

        def step(i):
            trial = tr.trials[i]
            s_ = deepcopy(trial[:, :DATA['dim_s']].numpy())
            y_ = deepcopy(trial[:, DATA['dim_s']:DATA['dim_s'] + DATA['dim_y']].numpy())
            if DATA['fixation_type'] == 2:
                s_[:, -1] = 1 - s_[:, -1]; y_[:, -1] = 1 - y_[:, -1]
            trial_ = (itask_new, None, {'s': s_, 'y': y_})
            task_model.incremental_initialize_Q(trial_)
            task_model.learn_single_trial(trial_)

        def ev():
            return T.evaluate(model, test_loaders, loss_kwargs, task_model=task_model, strict=True)
    else:
        if method == 'hyper':
            model = T.HyperRNN(dim_s=DATA['dim_s'], dim_y=DATA['dim_y'], dim_hid=cfg['dim_hid'],
                               alpha=cfg['alpha'], nonlin=cfg['nonlin'], sig_r=cfg['sig_r'],
                               n_task=len(task_list), dim_embed=cfg['dim_embed'],
                               dim_chunk=cfg['dim_chunk'], dim_hnet=cfg['dim_hnet'], dim_o=cfg['dim_o'])
        else:
            model = T.LeakyRNN(dim_i=DATA['dim_s'] + len(task_list), dim_y=DATA['dim_y'],
                               dim_hid=cfg['dim_hid'], alpha=cfg['alpha'], nonlin=cfg['nonlin'],
                               sig_r=cfg['sig_r'])
        proj = None
        hnet_out = []
        if method != 'adam_scratch':
            model.load_state_dict(torch.load(cfg['save_dir'] + '/model_after_itask2.pth', map_location=device))
            if method == 'owp':
                proj = torch.load(cfg['save_dir'] + '/proj_mtrx_dict_after_itask2.pt', map_location=device,
                                  weights_only=False)
            if method == 'hyper':
                hnet_out = torch.load(cfg['save_dir'] + '/hnet_output_list_after_itask2.pt', map_location=device)
        # --- logic of train_few_shot.train_{leakyrnn,hyperrnn}_sequential_few_shot ---
        if method == 'hyper':
            opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        else:
            opt = T.AdamWithProj(model.named_parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        itask_new = len(PRETRAIN_TASKS)
        loader = torch.utils.data.DataLoader(tr, batch_size=1, collate_fn=T.collate_fn)
        batches = list(loader)
        ds, dy = DATA['dim_s'], DATA['dim_y']

        def step(i):
            model.train()
            syz, lengths = batches[i]
            s, y, z = syz[..., :ds], syz[..., ds:ds + dy], syz[..., ds + dy:]
            if method == 'hyper':
                o, states, W_hh = model(s, itask_new)
                loss = T.masked_mse_loss(o, model.nonlin(states), y, lengths, **loss_kwargs)
                loss = loss + cfg['lambda_ortho'] * torch.square(W_hh.T @ W_hh - torch.eye(model.dim_hid)).sum()
                reg = 0
                for k in range(itask_new):
                    reg = reg + torch.square(model.hnet_forward(k) - hnet_out[k]).sum()
                loss = loss + cfg['beta'] * reg / itask_new
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg['max_norm'])
                opt.step()
            else:
                o, states = model(s, z)
                loss = T.masked_mse_loss(o, model.nonlin(states), y, lengths, **loss_kwargs)
                opt.zero_grad(); loss.backward()
                opt.step(use_proj=(method == 'owp'), proj_mtrx_dict=proj)

        def ev():
            return T.evaluate(model, test_loaders, loss_kwargs, strict=True)

    rows = []
    done = 0
    t0 = time.time()
    for b in BUDGETS:
        while done < b:
            step(done); done += 1
        loss, perf, _ = ev()
        rows.append(dict(trials=b, loss=loss, perf=perf))
        print(method, seed, b, 'MemoryAnti perf %.3f' % perf[-1], 'old', np.round(perf[:-1], 2), flush=True)
    res = dict(method=method, seed=seed, tasks=task_list, budgets=BUDGETS, rows=rows,
               seconds=time.time() - t0)
    if method == 'contextrnn':
        # Ceiling of the frozen executor: feed the true epoch labels instead of inferred ones.
        loss, perf, _ = T.evaluate(model, test_loaders, loss_kwargs, task_model=None, strict=True)
        res['oracle_context'] = dict(loss=loss, perf=perf)
        print('oracle contexts', np.round(perf, 3), flush=True)
    os.makedirs(os.path.join(out, 'fewshot'), exist_ok=True)
    json.dump(res, open(os.path.join(out, 'fewshot', f'{method}_sd{seed}.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['pretrain', 'fewshot'])
    ap.add_argument('method', choices=list(CONFIGS))
    ap.add_argument('seed', type=int)
    ap.add_argument('--upstream', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--num_iter', type=int, default=None, help='override (smoke tests only)')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('CTX_THREADS', '1')))
    if a.num_iter:
        TRAIN['num_iter'] = a.num_iter
        TRAIN['ckpt_step'] = min(TRAIN['ckpt_step'], a.num_iter)
    T = import_upstream(a.upstream)
    (pretrain if a.stage == 'pretrain' else fewshot)(T, a.method, a.seed, a.out)
