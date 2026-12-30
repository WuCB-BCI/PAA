

import numpy as np
import torch
import torch.nn as nn


from torch.nn import init
import random
import matplotlib.pyplot as plt
from torch.optim import Adam, RMSprop
from typing import Optional
from torch.optim.optimizer import Optimizer
from Adversarial import DomainAdversarialLoss
from PAA_C import PAA_C
from PAA_L import PAA_L
from PAA_M import Domain_adversarial_model, discriminator, Pairwise_Learning
from DataProcess import get_dataset_cross_session1, get_dataset_cross_allsession, \
    get_true_label_session1, get_true_label_allsession
from paa_utils import prepare, refresh_source, align_probs, load_state
from pathlib import Path
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import normalize

print(torch.__version__)
print(torch.version.cuda)
print(torch.backends.cudnn.version())
print("use or no：", torch.cuda.is_available())  #
print("number of GPU：", torch.cuda.device_count())  #
print("Version of CUDA：", torch.version.cuda)  #
print("index of GPU：", torch.cuda.current_device())  #
print("Name of GPU：", torch.cuda.get_device_name(0))  #


def setup_seed(seed):  ## setup the random seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def discrepancy(out1, out2, threshold=0, if_fea=False):
    if if_fea:
        # out1 = nn.functional.softmax(out1, dim=1)
        # out2 = nn.functional.softmax(out2, dim=1)
        return torch.mean(torch.abs(out1 - out2))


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


def checkpoint(model, ada_classifity, rms_classifity, checkpoint_PATH, flag, epoch=0,
               pred_target=None, index=0, held_out=None):
    path = Path(checkpoint_PATH)
    if path.is_dir():
        path = path / 'paaM.pth'
    heads = (ada_classifity, rms_classifity)
    if flag == 'load':
        state = load_state(path, model.U.device)
        model.load_state_dict(state['state_dict'])
        model.P = state['P']
        model.stored_mat = model.V.detach() @ model.P.T
        model.cluster_label = np.asarray(state['cluster_label'])
        model.eval()
        for head, saved in zip(heads, state['heads']):
            head.load_state_dict(saved['state_dict'])
            head.cluster_label = np.asarray(saved['mapping'])
            head.upper_threshold, head.lower_threshold, head.threshold = saved['thresholds']
            head.stored_mat = head.V.detach() @ model.P.T
            head.eval()
        return state
    if flag != 'save':
        raise ValueError(flag)
    torch.save(dict(epoch=epoch, P=model.P.detach(), state_dict=model.state_dict(),
                    cluster_label=model.cluster_label.tolist(), held_out=held_out,
                    target_pred=pred_target,
                    heads=[dict(state_dict=h.state_dict(), mapping=h.cluster_label.tolist(),
                                thresholds=[h.upper_threshold,h.lower_threshold,h.threshold])
                           for h in heads]), path)


def plot_heatmap(data_set, best_file, savepath, datapath, tar_set, index):

    label_true = get_true_label_session1(datapath, tar_set) if data_set == 'session1' else get_true_label_allsession(
        datapath, tar_set)

    model_CKPT = load_state(best_file, 'cpu')
    pred = model_CKPT['target_pred'][index]
    if model_CKPT.get('held_out') is not None:
        load = get_dataset_cross_session1 if data_set == 'session1' else get_dataset_cross_allsession
        target = load(datapath, tar_set, tar_set)[0]
        label_true = label_true[target['subject'] == str(model_CKPT['held_out'])]

    sns.set()
    f, ax = plt.subplots()

    C2 = confusion_matrix(label_true, pred, labels=[0, 1, 2])
    C2 = normalize(C2, axis=1, norm='l1')
    sns.heatmap(C2, annot=True, ax=ax, square=True, cmap='YlGnBu')

    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predict')
    ax.set_ylabel('True Label')
    plt.savefig(Path(savepath) / ('ada.png' if index == 0 else 'rms.png'))
    plt.close()


def get_generated_targets(model, ada_classifity, rms_classifity, x_s, x_t, labels_s):
    with torch.no_grad():
        _, _, z, _ = model(x_s, x_t, labels_s)
        a, _ = ada_classifity(z, model.P)
        b, _ = rms_classifity(z, model.P)
        return (model.get_cos_similarity_distance(labels_s),
                ada_classifity.get_cos_similarity_by_threshold(a),
                rms_classifity.get_cos_similarity_by_threshold(b))


def relation_bce(sim, truth):
    eta = 1e-5
    return -(truth * torch.log(sim + eta) + (1-truth) * torch.log(1-sim + eta))


def target_loss(head, sim):
    with torch.no_grad():
        truth = head.get_cos_similarity_by_threshold(sim)
        mask, count = head.compute_indicator(sim)
    return (mask * relation_bce(sim, truth)).sum() / count.clamp_min(1)


def train_model(loader_train, loader_test,model, ada_classifity,rms_classifity, paaL, paaC,
                optimizer, optimizer_ada_class, optimizer_rms_class,
                hidden_4, epoch, parameter, batch_num, dann_loss):  ## model training
    cls_loss_sum = 0.0
    transfer_loss_sum = 0.0

    if parameter['boost_type'] == 'linear':
        boost_factor = parameter['cluster_weight'] * (epoch / model.max_iter)
    elif parameter['boost_type'] == 'exp':
        boost_factor = parameter['cluster_weight'] * (2.0 / (1.0 + np.exp(-1 * epoch / model.max_iter)) - 1)
    elif parameter['boost_type'] == 'constant':
        boost_factor = parameter['cluster_weight']
    #Load Data
    device = model.U.device
    heads = (ada_classifity, rms_classifity)
    optimizers = (optimizer, optimizer_ada_class, optimizer_rms_class)
    paaC.update_cluster_label(ada_classifity.cluster_label)
    model.train()
    for head in heads:
        head.train()

    for stage in (1, 2, 3):
        model.requires_grad_(stage == 1)
        model.fea_extrator_f.requires_grad_(stage != 2)
        dann_loss.requires_grad_(stage == 1)
        dann_loss.train(stage == 1)
        for head in heads:
            head.requires_grad_(stage != 3)

        for i, ((x_s, labels_s), (x_t,)) in enumerate(zip(loader_train, loader_test)):
            if i >= batch_num:
                break
            x_s, labels_s, x_t = x_s.to(device), labels_s.to(device), x_t.to(device)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            _, zs, zt, sim_matrix = model(x_s, x_t, labels_s)
            truth = model.get_cos_similarity_distance(labels_s)

            src_rel = [relation_bce(h(zs, model.P)[0], truth).mean() for h in heads]
            cls_loss = sum(src_rel) / 2
            if stage != 2:
                cls_loss = (cls_loss + relation_bce(sim_matrix, truth).mean()) / 2
            a, pred_tar = ada_classifity(zt, model.P)
            b, _ = rms_classifity(zt, model.P)
            cluster = target_loss(ada_classifity, a) + target_loss(rms_classifity, b)
            transfer_loss = dann_loss(zs + 0.005 * torch.randn_like(zs),
                                      zt + 0.005 * torch.randn_like(zt))
            if stage == 1:
                P_loss = torch.norm(model.P.T @ model.P - torch.eye(hidden_4, device=device), 'fro')
                paaL_loss = paaL.get_loss(zs, zt, labels_s, align_probs(pred_tar, ada_classifity.cluster_label))
                paaC_loss, _, _ = paaC.get_loss(zs, zt, labels_s, pred_tar, model.P.detach())
                loss = (cls_loss + transfer_loss + 0.5*paaL_loss + 0.5*paaC_loss
                        + 0.01*P_loss + boost_factor*0.1*cluster)
                cls_loss_sum += cls_loss.detach()
                transfer_loss_sum += transfer_loss.detach()
            elif stage == 2:
                loss = cls_loss + boost_factor*0.1*cluster + transfer_loss - discrepancy(a, b, if_fea=True)
            else:
                loss = transfer_loss + cls_loss + cluster
            loss.backward()
            if stage != 2:
                optimizer.step()
            if stage != 3:
                optimizer_ada_class.step()
                optimizer_rms_class.step()

    model.requires_grad_(True)
    dann_loss.requires_grad_(True)
    for head in heads:
        head.requires_grad_(True)

    ada_classifity.update_threshold(epoch)
    rms_classifity.update_threshold(epoch)

    return cls_loss_sum.cpu().detach().numpy(), transfer_loss_sum.cpu().detach().numpy()


def train_and_test_GAN(parameter):  # PAA-M
    setup_seed(parameter['seed'])

    hidden_1, hidden_2, hidden_4 = parameter['hidden_1'], parameter['hidden_2'], parameter['hidden_4']
    num_of_class, low_rank, upper_threshold, lower_threshold = parameter['num_of_class'], parameter['low_rank'],\
                                                               parameter['upper_threshold'], parameter['lower_threshold']

    device, loader_train, loader_test, batch_num, source_features, source_labels, test_features, test_labels = prepare(parameter)
    if hidden_4 != hidden_2:
        raise ValueError('Prototype dimension hidden_4 must match hidden_2')

    max_iter = parameter['max_iter']
    setup_seed(parameter['seed'])
    # model initialization
    model = Domain_adversarial_model(hidden_1, hidden_2, hidden_4, num_of_class,low_rank, max_iter).to(device)
    domain_discriminator = discriminator(hidden_2).to(device)

    ada_classifity = Pairwise_Learning(hidden_2, hidden_4, num_of_class,
                                       low_rank, max_iter, upper_threshold, lower_threshold, model.P).to(device)

    rms_classifity = Pairwise_Learning(hidden_2, hidden_4, num_of_class,
                                       low_rank, max_iter, upper_threshold, lower_threshold, model.P).to(device)

    model.apply(weigth_init)
    ada_classifity.apply(weigth_init)
    rms_classifity.apply(weigth_init)
    domain_discriminator.apply(weigth_init)
    dann_loss = DomainAdversarialLoss(domain_discriminator).to(device)
    paaL = PAA_L(parameter['num_of_class'])
    paaC = PAA_C(num_layers=1, kernel_num=(5, 5), kernel_mul=(2, 2), num_classes=parameter['num_of_class'],
                 threshold=0.95, low_rank=parameter['low_rank'], hidden_2=parameter['hidden_2'], intra_only=False)

    lr = parameter.get('lr', 1e-3)
    head_lr = parameter.get('head_lr', lr)
    optimizer = RMSprop(model.get_parameters() + domain_discriminator.get_parameters(), lr=lr, weight_decay=1e-5)
    optimizer_ada_classifity = Adam(ada_classifity.get_parameters(), lr=head_lr, weight_decay=1e-5)
    optimizer_rms_classifity = RMSprop(rms_classifity.get_parameters(), lr=head_lr, weight_decay=1e-5)

    source_acc_list = np.zeros(max_iter)
    source_nmi_list = np.zeros(max_iter)
    cls_loss_list = np.zeros(max_iter)
    transfer_loss_list = np.zeros(max_iter)

    ## model training and evaluation
    for epoch in range(max_iter):
        # train for one epoch
        model.train()
        dann_loss.train()
        ada_classifity.train()
        rms_classifity.train()
        cls_loss_sum, transfer_loss_sum = train_model(loader_train, loader_test,
                                                      model, ada_classifity,rms_classifity, paaL, paaC,
                                                      optimizer, optimizer_ada_classifity, optimizer_rms_classifity,
                                                      hidden_4, epoch, parameter, batch_num, dann_loss
                                                      )

        model.eval()
        with torch.no_grad():
            pred, truth = refresh_source(model, source_features.to(device), source_labels.to(device),
                                         (ada_classifity, rms_classifity))
            from sklearn.metrics import normalized_mutual_info_score
            labels = model.cluster_label[pred]
            source_acc = np.mean(labels == truth)
            source_nmi = normalized_mutual_info_score(labels, truth)

        source_acc_list[epoch] = source_acc
        source_nmi_list[epoch] = source_nmi
        cls_loss_list[epoch] = cls_loss_sum
        transfer_loss_list[epoch] = transfer_loss_sum

        print(parameter['src_set'], ' to ', parameter['tar_set'], epoch)
        print('s_acc=', source_acc, 's_nmi=', source_nmi)

        return cls_loss_list, source_acc_list, source_nmi_list, transfer_loss_list


@torch.no_grad()
def main(source_data,target_data,source_labels,test_labels):
    fea_extrator_trained = torch.load('model.pth')
    ada_Classifity_trained = torch.load('ada_Classifity.pth')
    rms_Classifity_trained = torch.load('rms_Classifity.pth')
    # Target feature extrator
    _, _, feature_target_f, _ = fea_extrator_trained(source_data,target_data,source_labels)
    # Evaluation
    target_acc_ada, target_nmi_ada = ada_Classifity_trained.target_domain_evaluation(feature_target_f,test_labels)
    target_acc_rms, target_nmi_rms = rms_Classifity_trained.target_domain_evaluation(feature_target_f, test_labels)
    return target_acc_ada, target_nmi_ada, target_acc_rms, target_nmi_rms
