import numpy as np
import torch

import torch.nn as nn


from torch.nn import init

import random
from torch.optim import RMSprop
from typing import Optional
from torch.optim.optimizer import Optimizer
from Adversarial import DomainAdversarialLoss
from PAA_Basic_Architecture import Domain_adversarial_model, discriminator

from paa_utils import prepare, align_probs, load_state
from pathlib import Path
from PAA_C import PAA_C
from PAA_L import PAA_L


def setup_seed(seed):  ## setup the random seed
    random.seed(seed)
    # os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)  # Numpy module.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class StepwiseLR_GRL:
    """
    A lr_scheduler that update learning rate using the following schedule:

    .. math::
        \text{lr} = \text{init_lr} \times \text{lr_mult} \times (1+\gamma i)^{-p},

    where `i` is the iteration steps.

    Parameters:
        - **optimizer**: Optimizer
        - **init_lr** (float, optional): initial learning rate. Default: 0.01
        - **gamma** (float, optional): :math:`\gamma`. Default: 0.001
        - **decay_rate** (float, optional): :math:`p` . Default: 0.75
    """

    def __init__(self, optimizer: Optimizer, init_lr: Optional[float] = 0.01,
                 gamma: Optional[float] = 0.001, decay_rate: Optional[float] = 0.75, max_iter: Optional[float] = 1000):
        self.init_lr = init_lr
        self.gamma = gamma
        self.decay_rate = decay_rate
        self.optimizer = optimizer
        self.iter_num = 0
        self.max_iter = max_iter

    def get_lr(self) -> float:
        lr = self.init_lr / (1.0 + self.gamma * (self.iter_num / self.max_iter)) ** (self.decay_rate)
        return lr

    def step(self):

        """Increase iteration number `i` by 1 and update learning rate in `optimizer`"""
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            if 'lr_mult' not in param_group:
                param_group['lr_mult'] = 1.
            param_group['lr'] = lr * param_group['lr_mult']

        self.iter_num += 1


def weigth_init(m):  ## model parameter intialization
    if isinstance(m, nn.Conv2d):
        init.xavier_uniform_(m.weight.data)
        init.constant_(m.bias.data, 0.3)
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1)
        m.bias.data.zero_()
    elif isinstance(m, nn.BatchNorm1d):
        m.weight.data.fill_(1)
        m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0, 0.03)
        #        torch.nn.init.kaiming_normal_(m.weight.data,a=0,mode='fan_in',nonlinearity='relu')
        m.bias.data.zero_()


def get_generated_targets(model, sim_mat_t, labels_s):  ## Get generated labels by threshold
    with torch.no_grad():
        sim_matrix = model.get_cos_similarity_distance(labels_s)
        sim_matrix_target = model.get_cos_similarity_by_threshold(sim_mat_t)
        return sim_matrix, sim_matrix_target


def checkpoint(model, checkpoint_PATH, flag, epoch, pred_target):  ## saving or loading the checkpoint model
    if flag == 'load':
        model_CKPT = load_state(checkpoint_PATH, model.U.device)
        model.load_state_dict(model_CKPT['state_dict'])
        model.P = model_CKPT['P']
        model.stored_mat = model_CKPT['stored_mat']
        model.cluster_label = np.asarray(model_CKPT['cluster_label'])
        model.upper_threshold = model_CKPT['upper_threshold']
        model.lower_threshold = model_CKPT['lower_threshold']
        model.threshold = model_CKPT['threshold']
        model.eval()
    elif flag == 'save':
        torch.save({'P': model.P, 'stored_mat': model.stored_mat, 'cluster_label': model.cluster_label.tolist(),
                    'threshold': model.threshold,
                    'upper_threshold': model.upper_threshold, 'lower_threshold': model.lower_threshold,
                    'state_dict': model.state_dict(),
                    'target_pred': pred_target.tolist(), 'epoch': epoch}, Path(checkpoint_PATH) / f'{epoch}.pth.tar')


def train_model(loader_train, loader_test, model, dann_loss, optimizer,paaC, paaL,
                epoch, batch_num, writer, record_dir, parameter):
    cls_loss_sum = 0
    transfer_loss_sum = 0
    cluster_loss_sum = 0
    paaC_loss_sum = 0
    paaL_loss_sum = 0
    total_loss_sum = 0
    P_loss_sum = 0
    eta = 1e-5
    device = model.U.device
    paaC.update_cluster_label(model.cluster_label)

    if parameter['boost_type'] == 'linear':
        boost_factor = parameter['cluster_weight'] * (epoch / model.max_iter)
    elif parameter['boost_type'] == 'exp':
        boost_factor = parameter['cluster_weight'] * (2.0 / (1.0 + np.exp(-1 * epoch / model.max_iter)) - 1)
    elif parameter['boost_type'] == 'constant':
        boost_factor = parameter['cluster_weight']

    train_source_iter, train_target_iter = enumerate(loader_train), enumerate(loader_test)
    for i in range(batch_num):

        model.train()
        dann_loss.train()
        _, (x_s, labels_s) = next(train_source_iter)
        x_s, labels_s = x_s.to(device), labels_s.to(device)
        _, (x_t,) = next(train_target_iter)  # 修复：训练不接收目标真值
        x_t = x_t.to(device)

        _, feat_s, feat_t, sim_mat_s, sim_mat_t, pred_tar = model(x_s, x_t, labels_s)
        sim_truth_s, sim_truth_t = get_generated_targets(model, sim_mat_t, labels_s)

        feat_src_plot = feat_s.cpu().detach()
        feat_tar_plot = feat_t.cpu().detach()

        bce_loss_s = -(torch.log(sim_mat_s + eta) * sim_truth_s) - (1 - sim_truth_s) * torch.log(1 - sim_mat_s + eta)
        cls_loss_s = torch.mean(bce_loss_s)
        bce_loss_t = -(torch.log(sim_mat_t + eta) * sim_truth_t) - (1 - sim_truth_t) * torch.log(1 - sim_mat_t + eta)
        indicator, nb_selected = model.compute_indicator(sim_mat_t)
        cluster_loss_t = torch.sum(indicator * bce_loss_t) / nb_selected.clamp_min(1)  # 修复：空掩码
        P_loss = torch.norm(torch.matmul(model.P.T, model.P) - torch.eye(parameter['hidden_2']).to(device), 'fro')

        transfer_loss = dann_loss(feat_s + 0.005 * torch.randn_like(feat_s),
                                  feat_t + 0.005 * torch.randn_like(feat_t))

        paaL_loss = torch.tensor(0.).to(device)
        paaC_loss, selected_paaC, proto_dist = torch.tensor(0.).to(device), 0, torch.tensor(0.).to(device)

        if parameter['paaC_or_paaL'] == 'paaC':
            if epoch < parameter['lda_add_epoch']:

                loss = cls_loss_s + transfer_loss + 0.01 * P_loss + boost_factor * cluster_loss_t
            else:

                paaC_loss, selected_paaC, proto_dist = paaC.get_loss(feat_s, feat_t, labels_s, pred_tar, model.P.detach())
                loss = cls_loss_s + transfer_loss + 0.01 * P_loss + boost_factor * cluster_loss_t + \
                       parameter['lda_weight'] * paaC_loss
                if parameter.get('c_include_align', True):
                    paaL_loss = paaL.get_loss(feat_s, feat_t, labels_s, align_probs(pred_tar, model.cluster_label))
                    loss = loss + parameter.get('align_weight', parameter['lda_weight']) * paaL_loss

        elif parameter['paaC_or_paaL'] == 'paaL':
            if epoch < parameter['lda_add_epoch']:
                loss = cls_loss_s + transfer_loss + 0.01 * P_loss + boost_factor * cluster_loss_t
            else:

                paaL_loss = paaL.get_loss(feat_s, feat_t, labels_s, align_probs(pred_tar, model.cluster_label))
                loss = cls_loss_s + transfer_loss + 0.01 * P_loss + boost_factor * cluster_loss_t + \
                       parameter['lda_weight'] * paaL_loss

        else:
            loss = cls_loss_s + transfer_loss + 0.01 * P_loss + boost_factor * cluster_loss_t

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        cls_loss_sum += cls_loss_s.detach()
        transfer_loss_sum += transfer_loss.detach()
        cluster_loss_sum += cluster_loss_t.detach()

        paaC_loss_sum += paaC_loss.detach()
        paaL_loss_sum += paaL_loss.detach()

        P_loss_sum += P_loss.detach()
        total_loss_sum += loss.detach()


    if writer is not None:
        writer.add_scalar('transfer_loss', transfer_loss_sum / batch_num, global_step=epoch)
        writer.add_scalar('selected_for_paaC', selected_paaC, global_step=epoch)
        writer.add_scalar('paaC_loss_sum', paaC_loss_sum / batch_num, global_step=epoch)
        writer.add_scalar('paaL_loss_sum', paaL_loss_sum / batch_num, global_step=epoch)
        writer.add_scalar('source_loss', cls_loss_sum / batch_num, global_step=epoch)
        writer.add_scalar('target_loss', cluster_loss_sum / batch_num, global_step=epoch)
        writer.add_scalar('total_loss', total_loss_sum / batch_num, global_step=epoch)

    record_dir.update({
        'feat_s': feat_src_plot, 'label_s': labels_s.cpu().detach().numpy(),
        'feat_t': feat_tar_plot,
        'cls_loss_sum': cls_loss_sum.cpu().detach().numpy(),
        'transfer_loss_sum': transfer_loss_sum.cpu().detach().numpy(),
        'cluster_loss_sum': cluster_loss_sum.cpu().detach().numpy(),
    })
    record_dir.update({'plotted': False})

    if parameter.get('update_threshold', True):
        threshold = model.update_threshold(epoch)
        if parameter.get('update_paaC', True):
            paaC.update_PAAC_threshold(threshold)
    return record_dir


def train_and_test_GAN(parameter):  # pipeline

    setup_seed(parameter['seed'])
    device, loader_train, loader_test, batch_num, source_features, source_labels, test_features, test_labels = prepare(parameter)

    #model
    model = Domain_adversarial_model(parameter['hidden_1'], parameter['hidden_2'],
                                  parameter['hidden_1'], parameter['hidden_2'],
                                  parameter['num_of_class'], parameter['low_rank'], parameter['max_iter'],
                                  parameter['upper_threshold'], parameter['lower_threshold']).to(device)

    model.apply(weigth_init)
    paaL = PAA_L(parameter['num_of_class'])
    paaC = PAA_C(num_layers=1, kernel_num=(5, 5), kernel_mul=(2, 2), num_classes=parameter['num_of_class'],
              threshold=0.95, low_rank=parameter['low_rank'], hidden_2=parameter['hidden_2'], intra_only=False)

    domain_discriminator = discriminator(parameter['hidden_2']).to(device)
    domain_discriminator.apply(weigth_init)
    dann_loss = DomainAdversarialLoss(domain_discriminator).to(device)

    optimizer = RMSprop(model.get_parameters() + domain_discriminator.get_parameters(), lr=parameter['lr'], weight_decay=1e-5)

    #lr_scheduler = StepwiseLR_GRL(optimizer, init_lr=0.001, gamma=10, decay_rate=0.75, max_iter=parameter['max_iter'])
    record_dir = {}

    source_acc_list = np.zeros(parameter['max_iter'])
    source_nmi_list = np.zeros(parameter['max_iter'])
    cls_loss_list = np.zeros(parameter['max_iter'])
    cluster_loss_list = np.zeros(parameter['max_iter'])
    transfer_loss_list = np.zeros(parameter['max_iter'])

    # model training
    for epoch in range(parameter['max_iter']):
        model.train()

        record_dir = train_model(loader_train, loader_test, model, dann_loss, optimizer,
                               paaC, paaL, epoch, batch_num, parameter.get('writer'), record_dir, parameter)
        model.eval()
        with torch.no_grad():
            source_acc_list[epoch], source_nmi_list[epoch] = model.cluster_label_update(
                source_features.to(device), source_labels.to(device))

        cls_loss_list[epoch] = record_dir['cls_loss_sum']
        cluster_loss_list[epoch] = record_dir['cluster_loss_sum']
        transfer_loss_list[epoch] = record_dir['transfer_loss_sum']

    return (cls_loss_list, transfer_loss_list, cluster_loss_list,
            source_acc_list, source_nmi_list)


def main(parameter):
    setup_seed(parameter['seed'])
    return train_and_test_GAN(parameter)
