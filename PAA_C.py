import torch

import numpy as np
# import lmmd


class PAA_C(object):
    def __init__(self, num_layers, kernel_num, kernel_mul, num_classes, threshold, low_rank, hidden_2, intra_only=False):
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.num_classes = num_classes
        self.intra_only = intra_only or (self.num_classes==1)
        self.num_layers = num_layers
        self.filtered_classes = []
        self.threshold = threshold
        self.class_num_min = 2
        # 修复：初始类别一一对应，后续只用源域生成映射。
        self.cluster_label = np.arange(num_classes)
        self.P_tar = torch.zeros(num_classes, hidden_2)

        # self.U = nn.Parameter(torch.randn(low_rank, hidden_2), requires_grad=True)
        # self.V = nn.Parameter(torch.randn(low_rank, hidden_2), requires_grad=True)
        # self.stored_mat = torch.matmul(self.V, self.P_tar.T)
        # self.lmmd = lmmd.LMMD_loss(num_classes)
        self.proto_dist = torch.tensor(0.)
    
    def split_classwise(self, dist, nums):
        num_classes = len(nums)
        start = end = 0
        dist_list = []
        for c in range(num_classes):
            start = end
            end = start + nums[c]
            dist_c = dist[start:end, start:end]
            dist_list += [dist_c]
        return dist_list

    def gamma_estimation(self, dist):
        dist_sum = torch.sum(dist['ss']) + torch.sum(dist['tt']) + 2 * torch.sum(dist['st'])

        bs_S = dist['ss'].size(0)
        bs_T = dist['tt'].size(0)
        N = bs_S * bs_S + bs_T * bs_T + 2 * bs_S * bs_T - bs_S - bs_T
        gamma = dist_sum.item() / N 
        return gamma

    def patch_gamma_estimation(self, nums_S, nums_T, dist):
        assert(len(nums_S) == len(nums_T))
        num_classes = len(nums_S)

        patch = {}
        gammas = {}
        gammas['st'] = torch.zeros_like(dist['st'])  # 修复：新张量跟随输入设备
        gammas['ss'] = [] 
        gammas['tt'] = [] 
        for c in range(num_classes):
            gammas['ss'] += [dist['st'].new_zeros(num_classes)]
            gammas['tt'] += [dist['st'].new_zeros(num_classes)]

        source_start = source_end = 0
        for ns in range(num_classes):
            source_start = source_end
            source_end = source_start + nums_S[ns]
            patch['ss'] = dist['ss'][ns]

            target_start = target_end = 0
            for nt in range(num_classes):
                target_start = target_end 
                target_end = target_start + nums_T[nt] 
                patch['tt'] = dist['tt'][nt]

                patch['st'] = dist['st'].narrow(0, source_start, nums_S[ns]).narrow(1, target_start, nums_T[nt])

                # y估计
                gamma = self.gamma_estimation(patch)

                gammas['ss'][ns][nt] = gamma
                gammas['tt'][nt][ns] = gamma
                gammas['st'][source_start:source_end, target_start:target_end] = gamma

        return gammas

    def compute_kernel_dist(self, dist, gamma, kernel_num, kernel_mul):

        base_gamma = gamma / (kernel_mul ** (kernel_num // 2))
        gamma_list = [base_gamma * (kernel_mul**i) for i in range(kernel_num)]
        gamma_tensor = torch.stack(gamma_list, dim=0)

        eps = 1e-5
        gamma_mask = (gamma_tensor < eps).float()
        gamma_tensor = (1.0 - gamma_mask) * gamma_tensor + gamma_mask * eps 
        gamma_tensor = gamma_tensor.detach()

        for i in range(len(gamma_tensor.size()) - len(dist.size())):
            dist = dist.unsqueeze(0)

        dist = dist / gamma_tensor
        upper_mask = (dist > 1e5).float().detach()
        lower_mask = (dist < 1e-5).float().detach()
        normal_mask = 1.0 - upper_mask - lower_mask
        dist = normal_mask * dist + upper_mask * 1e5 + lower_mask * 1e-5
        kernel_val = torch.sum(torch.exp(-1.0 * dist), dim=0)
        return kernel_val

    def kernel_layer_aggregation(self, dist_layers, gamma_layers, key, category=None):
        num_layers = self.num_layers 
        kernel_dist = None
        for i in range(num_layers):

            dist = dist_layers[i][key] if category is None else \
                      dist_layers[i][key][category]

            gamma = gamma_layers[i][key] if category is None else \
                      gamma_layers[i][key][category]

            cur_kernel_num = self.kernel_num[i]
            cur_kernel_mul = self.kernel_mul[i]

            if kernel_dist is None:
                kernel_dist = self.compute_kernel_dist(dist, gamma, cur_kernel_num, cur_kernel_mul)
                continue

            kernel_dist += self.compute_kernel_dist(dist, gamma, cur_kernel_num, cur_kernel_mul)

        return kernel_dist

    def patch_mean(self, nums_row, nums_col, dist):
        assert(len(nums_row) == len(nums_col))
        num_classes = len(nums_row)

        mean_tensor = dist.new_zeros((num_classes, num_classes))
        row_start = row_end = 0
        for row in range(num_classes):
            row_start = row_end
            row_end = row_start + nums_row[row]

            col_start = col_end = 0
            for col in range(num_classes):
                col_start = col_end
                col_end = col_start + nums_col[col]
                val = torch.mean(dist.narrow(0, row_start, 
                           nums_row[row]).narrow(1, col_start, nums_col[col]))
                mean_tensor[row, col] = val
        return mean_tensor

    def compute_paired_dist(self, A, B):
        bs_A = A.size(0)
        bs_T = B.size(0)
        feat_len = A.size(1)

        A_expand = A.unsqueeze(1).expand(bs_A, bs_T, feat_len)
        B_expand = B.unsqueeze(0).expand(bs_A, bs_T, feat_len)
        dist = (((A_expand - B_expand))**2).sum(2)
        return dist

    def cal_PAAC_loss(self, source, target, nums_S, nums_T):
        """
        Args:
            nums_S, nums_T: 每一个类别所包含的样本数 example:[300, 300, 300]
        """
        assert(len(nums_S) == len(nums_T)), \
             "The number of classes for source (%d) and target (%d) should be the same." \
             % (len(nums_S), len(nums_T))

        num_classes = len(nums_S)

        # compute the dist 
        dist_layers = []
        gamma_layers = []

        for i in range(self.num_layers):

            cur_source = source
            cur_target = target

            dist = {}
            dist['ss'] = self.compute_paired_dist(cur_source, cur_source)
            dist['tt'] = self.compute_paired_dist(cur_target, cur_target)
            dist['st'] = self.compute_paired_dist(cur_source, cur_target)

            dist['ss'] = self.split_classwise(dist['ss'], nums_S)
            dist['tt'] = self.split_classwise(dist['tt'], nums_T)

            dist_layers += [dist]

            gamma_layers += [self.patch_gamma_estimation(nums_S, nums_T, dist)]

        # compute the kernel dist
        for i in range(self.num_layers):
            for c in range(num_classes):
                gamma_layers[i]['ss'][c] = gamma_layers[i]['ss'][c].view(num_classes, 1, 1)
                gamma_layers[i]['tt'][c] = gamma_layers[i]['tt'][c].view(num_classes, 1, 1)

        kernel_dist_st = self.kernel_layer_aggregation(dist_layers, gamma_layers, 'st')
        kernel_dist_st = self.patch_mean(nums_S, nums_T, kernel_dist_st)

        kernel_dist_ss = []
        kernel_dist_tt = []
        for c in range(num_classes):

            kernel_dist_ss += [torch.mean(self.kernel_layer_aggregation(dist_layers, gamma_layers, 'ss', c).view(num_classes, -1), dim=1)]
            kernel_dist_tt += [torch.mean(self.kernel_layer_aggregation(dist_layers, gamma_layers, 'tt', c).view(num_classes, -1), dim=1)]

        kernel_dist_ss = torch.stack(kernel_dist_ss, dim=0)
        kernel_dist_tt = torch.stack(kernel_dist_tt, dim=0).transpose(1, 0)

        mmds = kernel_dist_ss + kernel_dist_tt - 2 * kernel_dist_st
        intra_mmds = torch.diag(mmds, 0)
        intra = torch.sum(intra_mmds) / self.num_classes

        inter = None
        if not self.intra_only:
            inter_mask = ~torch.eye(num_classes, dtype=torch.bool, device=mmds.device)

            inter_mmds = torch.masked_select(mmds, inter_mask.bool())
            inter = torch.sum(inter_mmds) / (self.num_classes * (self.num_classes - 1))
        #print(inter)
        #print("")
        paaC = intra if inter is None else intra - inter
        return paaC

    def update_cluster_label(self, cluster_label):
        self.cluster_label = cluster_label

    def update_PAAC_threshold(self, threshold):
        self.threshold = threshold

    def fea_label_sort(self, source, target, s_label, t_label):
        """
        Args:
            source,target: Features after sample filtering and classes filtering
            s_label,t_label: Single-label
        """
        sorted_src_fea = []
        sorted_src_labels_num = []
        sorted_tar_fea = []
        sorted_tar_labels_num = []
        if len(self.filtered_classes) == 0:
            pass
        else:
            for cls in self.filtered_classes:
                cls_index = torch.where(s_label == cls)[0]
                sorted_src_fea.append(source[cls_index])
                sorted_src_labels_num.append(cls_index.size(0))

                cls_index_tar = torch.where(t_label == cls)[0]
                sorted_tar_fea.append(target[cls_index_tar])
                sorted_tar_labels_num.append(cls_index_tar.size(0))

            sorted_src_fea = torch.cat(sorted_src_fea)
            sorted_tar_fea = torch.cat(sorted_tar_fea)

        return sorted_src_fea, sorted_tar_fea, sorted_src_labels_num, sorted_tar_labels_num

    def filter_classes(self, t_label):
        """
        Args:
            source,target: Features after sample filtering
            s_label,t_label: Single label
        """
        # if t_label.size()[0] == 0:
        # else:
        self.filtered_classes = []
        for c in range(self.num_classes):
            mask = (t_label == c)
            count = torch.sum(mask).item()
            if count >= self.class_num_min:
                self.filtered_classes.append(c)
            # for i in self.filtered_classes:
            #     filtered_label_index = torch.where(t_label == i)[0]
            #     filtered_label_tar = t_label[filtered_label_index]
            #     filtered_fea_tar = target[filtered_label_index]
            # if filtered_label_tar.size()[0] == 0:
            # else:
            #     self.get_loss(source, filtered_fea_tar, s_label, filtered_label_tar)

    def filter_samples(self, target, t_label):
        """
        Args:
            target:
            t_label: one-hot labels with shape (batch_size * num of classes).
        """
        # 修复：先查表再筛选，避免原地重写类别和逐样本 CPU 同步。
        confidence, indices = t_label.detach().max(dim=1)
        mask = confidence >= self.threshold
        mapping = torch.as_tensor(self.cluster_label, device=target.device, dtype=torch.long)
        labels = mapping[indices[mask]]
        return target[mask], labels, labels.numel(), t_label[mask]

    #获得loss
    def get_loss(self, source, target, s_label, t_label, source_proto):#原型特征
        """
        Args:
            source,target:
            s_label,t_label: one-hot labels with shape (batch_size * num of classes).
        """
        # prepare feature and label
        s_label_single = torch.argmax(s_label, dim=1)
        target, t_label_single, selected_num, t_label = self.filter_samples(target, t_label)
        self.filter_classes(t_label_single)
        # 修复：只对两域都有样本的类别计算核，避免空块产生 NaN。
        self.filtered_classes = [c for c in self.filtered_classes if (s_label_single == c).any()]
        self.proto_dist = source.new_zeros(())
        if not self.filtered_classes:
            return source.sum() * 0, selected_num, self.proto_dist.cpu()
        self.compute_target_proto(target.detach(), t_label_single, source_proto)
        source, target, nums_S, nums_T = self.fea_label_sort(source, target, s_label_single, t_label_single)

        paaC = self.cal_PAAC_loss(source, target, nums_S, nums_T)
        return paaC, selected_num, self.proto_dist.cpu()

    def compute_target_proto(self, target, t_label_single, source_proto):
        """
        Args:
            target: (batch_size * hidden_4)
            t_label_single: filtered target label (batch_size)
            source_proto: Domain_adaption_model.P (num of classes, hidden_4)
        """
        if len(self.filtered_classes) == self.num_classes:
            t_label = torch.eye(self.num_classes, device=target.device)[t_label_single] # to one-hot label
            self.P_tar = torch.matmul(
                torch.inverse(torch.diag(t_label.sum(axis=0)) + torch.eye(self.num_classes, device=target.device)),
                torch.matmul(t_label.T, target))

            self.proto_dist = self.compute_paired_dist(self.P_tar, source_proto).diag()

            # self.stored_mat = torch.matmul(self.V, self.P_tar.T)
            # target_logit
            # target_predict = torch.matmul(torch.matmul(self.U, target.T).T, self.stored_mat)
