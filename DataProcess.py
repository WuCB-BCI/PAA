'''
Data_process

'''

import numpy as np
import os
import scipy.io as scio
from sklearn import preprocessing
import re
from pathlib import Path


def _files(folder):
    files = sorted(Path(folder).glob('*.mat'))
    if not files:
        raise FileNotFoundError(f'No MAT files in {folder}')
    return files


def _subject(path):
    match = re.match(r'(?:sub(?:ject)?[_-]?)?(\d+)(?:[_-]|$)', path.stem, re.I)
    return str(int(match.group(1))) if match else path.stem


def _prepare(datapath, src_set, tar_set):
    if {src_set, tar_set} - {'III','IV','V'}:
        raise ValueError('Expected III, IV or V')
    return os.path.join(os.fspath(datapath), ''), {'III':[], 'IV':[], 'V':[]}


def get_dataset_cross_session1(datapath, src_set, tar_set):  # data loading function for cross dataset
    datapath, subjects = _prepare(datapath, src_set, tar_set)
    path_iii = datapath + 'feature_for_net_session' + str(1) + '_LDS_de'
    path_iv = datapath + 'feature_for_net_session' + str(1) + '_LDS_de_IV'
    path_v = datapath + 'feature_for_net_session' + str(1) + '_LDS_de_V'
    feature_list_iii = []
    feature_list_iv = []
    feature_list_v = []
    label_list_iii = []
    label_list_iv = []
    label_list_v = []
    min_max_scaler = preprocessing.MinMaxScaler(feature_range=(-1, 1))

    for info_ in (_files(path_iii) if 'III' in (src_set, tar_set) else []):
        mat = scio.loadmat(info_)
        feature = mat['dataset_session1']['feature'][0, 0]
        label = mat['dataset_session1']['label'][0, 0].reshape(-1)
        if len(label) != len(feature):
            raise ValueError(f'Invalid feature/label lengths in {info_}')
        feature_list_iii.append(min_max_scaler.fit_transform(feature).astype('float32'))
        #  one-hot label
        one_hot_label_mat = np.zeros((len(label), 3))
        for i in range(len(label)):
            if label[i] == 0:
                one_hot_label = [1, 0, 0]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
            elif label[i] == 1:
                one_hot_label = [0, 1, 0]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
            elif label[i] == 2:
                one_hot_label = [0, 0, 1]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
        label_list_iii.append(one_hot_label_mat.astype('float32'))
        subjects['III'].extend([_subject(info_)] * len(one_hot_label_mat))

    for info_ in (_files(path_iv) if 'IV' in (src_set, tar_set) else []):
        mat = scio.loadmat(info_)
        feature = mat['dataset']['feature'][0, 0]
        label = mat['dataset']['label'][0, 0].reshape(-1)
        if len(label) != len(feature):
            raise ValueError(f'Invalid feature/label lengths in {info_}')
        label_ex_fear_index = np.where(label != 2)[0]  # 669 [851(all) - 182(fear)]
        label_ex_fear = label[label_ex_fear_index]
        feature_ex_fear = feature[label_ex_fear_index]

        feature_list_iv.append(min_max_scaler.fit_transform(feature_ex_fear).astype('float32'))
        one_hot_label_mat = np.zeros((len(label_ex_fear), 3))  # IV：exclude fear->2
        for i in range(len(label_ex_fear)):
            if label_ex_fear[i] == 1:  # sad
                one_hot_label = [1, 0, 0]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
            elif label_ex_fear[i] == 0:  # neutral
                one_hot_label = [0, 1, 0]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
            elif label_ex_fear[i] == 3:  # happy
                one_hot_label = [0, 0, 1]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
        label_list_iv.append(one_hot_label_mat.astype('float32'))
        subjects['IV'].extend([_subject(info_)] * len(one_hot_label_mat))  #

    for info_ in (_files(path_v) if 'V' in (src_set, tar_set) else []):
        mat = scio.loadmat(info_)
        feature = mat['dataset']['feature'][0, 0]
        label = mat['dataset']['label'][0, 0].reshape(-1)
        if len(label) != len(feature):
            raise ValueError(f'Invalid feature/label lengths in {info_}')
        # fear
        label_ex_fear_index = np.where(label != 1)[0]
        label_ex_fear = label[label_ex_fear_index]
        feature_ex_fear = feature[label_ex_fear_index]
        # disgust
        label_ex_disgust_index = np.where(label_ex_fear != 0)[0]
        label_ex_fear_disgust = label_ex_fear[label_ex_disgust_index]
        feature_ex_fear_disgust = feature_ex_fear[label_ex_disgust_index]

        feature_list_v.append(min_max_scaler.fit_transform(feature_ex_fear_disgust).astype('float32'))
        # one-hot label
        one_hot_label_mat = np.zeros((len(label_ex_fear_disgust), 3))  # IV：exclude fear->2
        for i in range(len(label_ex_fear_disgust)):
            if label_ex_fear_disgust[i] == 2:  # sad
                one_hot_label = [1, 0, 0]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
            elif label_ex_fear_disgust[i] == 3:  # neutral
                one_hot_label = [0, 1, 0]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
            elif label_ex_fear_disgust[i] == 4:  # happy
                one_hot_label = [0, 0, 1]
                one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                one_hot_label_mat[i, :] = one_hot_label
        label_list_v.append(one_hot_label_mat.astype('float32'))
        subjects['V'].extend([_subject(info_)] * len(one_hot_label_mat))

    if src_set == 'III':
        source_feature, source_label = np.vstack(feature_list_iii), np.vstack(label_list_iii)
    elif src_set == 'IV':
        source_feature, source_label = np.vstack(feature_list_iv), np.vstack(label_list_iv)
    else:
        source_feature, source_label = np.vstack(feature_list_v), np.vstack(label_list_v)

    if tar_set == 'III':
        target_feature, target_label = np.vstack(feature_list_iii), np.vstack(label_list_iii)
    elif tar_set == 'IV':
        target_feature, target_label = np.vstack(feature_list_iv), np.vstack(label_list_iv)
    else:
        target_feature, target_label = np.vstack(feature_list_v), np.vstack(label_list_v)

    target_set = {'feature': target_feature, 'label': target_label, 'subject': np.asarray(subjects[tar_set])}
    source_set = {'feature': source_feature, 'label': source_label}
    return target_set, source_set


def get_dataset_cross_allsession(datapath, src_set, tar_set):  # data loading function for cross dataset
    datapath, subjects = _prepare(datapath, src_set, tar_set)
    path_s1_iii = datapath + 'feature_for_net_session' + str(1) + '_LDS_de'
    path_s2_iii = datapath + 'feature_for_net_session' + str(2) + '_LDS_de'
    path_s3_iii = datapath + 'feature_for_net_session' + str(3) + '_LDS_de'
    path_s1_iv = datapath + 'feature_for_net_session' + str(1) + '_LDS_de_IV'
    path_s2_iv = datapath + 'feature_for_net_session' + str(2) + '_LDS_de_IV'
    path_s3_iv = datapath + 'feature_for_net_session' + str(3) + '_LDS_de_IV'
    path_s1_v = datapath + 'feature_for_net_session' + str(1) + '_LDS_de_V'
    path_s2_v = datapath + 'feature_for_net_session' + str(2) + '_LDS_de_V'
    path_s3_v = datapath + 'feature_for_net_session' + str(3) + '_LDS_de_V'

    feature_list_iii = []
    feature_list_iv = []
    feature_list_v = []
    label_list_iii = []
    label_list_iv = []
    label_list_v = []
    min_max_scaler = preprocessing.MinMaxScaler(feature_range=(-1, 1))

    paths = [path_s1_iii, path_s2_iii, path_s3_iii]
    sessions = [1, 2, 3]

    for path_iii, session in zip(paths, sessions):

        for info_ in (_files(path_iii) if 'III' in (src_set, tar_set) else []):
            mat = scio.loadmat(info_)
            feature = mat['dataset_session' + str(session)]['feature'][0, 0]
            label = mat['dataset_session' + str(session)]['label'][0, 0].reshape(-1)
            if len(label) != len(feature):
                raise ValueError(f'Invalid feature/label lengths in {info_}')
            feature_list_iii.append(min_max_scaler.fit_transform(feature).astype('float32'))
            # one-hot label
            one_hot_label_mat = np.zeros((len(label), 3))
            for i in range(len(label)):
                if label[i] == 0:
                    one_hot_label = [1, 0, 0]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
                elif label[i] == 1:
                    one_hot_label = [0, 1, 0]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
                elif label[i] == 2:
                    one_hot_label = [0, 0, 1]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
            label_list_iii.append(one_hot_label_mat.astype('float32'))
            subjects['III'].extend([_subject(info_)] * len(one_hot_label_mat))  # 修复：跨会话按被试分组

    for path_iv in [path_s1_iv, path_s2_iv, path_s3_iv]:

        for info_ in (_files(path_iv) if 'IV' in (src_set, tar_set) else []):
            mat = scio.loadmat(info_)
            feature = mat['dataset']['feature'][0, 0]
            label = mat['dataset']['label'][0, 0].reshape(-1)
            if len(label) != len(feature):
                raise ValueError(f'Invalid feature/label lengths in {info_}')
            #  fear
            label_ex_fear_index = np.where(label != 2)[0]  # 669 [851(all) - 182(fear)]
            label_ex_fear = label[label_ex_fear_index]
            feature_ex_fear = feature[label_ex_fear_index]

            feature_list_iv.append(min_max_scaler.fit_transform(feature_ex_fear).astype('float32'))
            #  one-hot label
            one_hot_label_mat = np.zeros((len(label_ex_fear), 3))  # IV：exclude fear->2
            for i in range(len(label_ex_fear)):
                if label_ex_fear[i] == 0:  # neutral
                    one_hot_label = [0, 1, 0]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
                elif label_ex_fear[i] == 1:  # sad
                    one_hot_label = [1, 0, 0]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
                elif label_ex_fear[i] == 3:  # happy
                    one_hot_label = [0, 0, 1]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
            label_list_iv.append(one_hot_label_mat.astype('float32'))
            subjects['IV'].extend([_subject(info_)] * len(one_hot_label_mat))  # 修复：跨会话按被试分组

    for path_v in [path_s1_v, path_s2_v, path_s3_v]:

        for info_ in (_files(path_v) if 'V' in (src_set, tar_set) else []):
            mat = scio.loadmat(info_)
            feature = mat['dataset']['feature'][0, 0]
            label = mat['dataset']['label'][0, 0].reshape(-1)
            if len(label) != len(feature):
                raise ValueError(f'Invalid feature/label lengths in {info_}')
            # fear
            label_ex_fear_index = np.where(label != 1)[0]
            label_ex_fear = label[label_ex_fear_index]
            feature_ex_fear = feature[label_ex_fear_index]
            #
            label_ex_disgust_index = np.where(label_ex_fear != 0)[0]
            label_ex_fear_disgust = label_ex_fear[label_ex_disgust_index]
            feature_ex_fear_disgust = feature_ex_fear[label_ex_disgust_index]

            feature_list_v.append(min_max_scaler.fit_transform(feature_ex_fear_disgust).astype('float32'))
            #  one-hot label
            one_hot_label_mat = np.zeros((len(label_ex_fear_disgust), 3))  # IV：exclude fear->2
            for i in range(len(label_ex_fear_disgust)):
                if label_ex_fear_disgust[i] == 2:  # sad
                    one_hot_label = [1, 0, 0]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
                elif label_ex_fear_disgust[i] == 3:  # neutral
                    one_hot_label = [0, 1, 0]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
                elif label_ex_fear_disgust[i] == 4:  # happy
                    one_hot_label = [0, 0, 1]
                    one_hot_label = np.hstack(one_hot_label).reshape(1, 3)
                    one_hot_label_mat[i, :] = one_hot_label
            label_list_v.append(one_hot_label_mat.astype('float32'))
            subjects['V'].extend([_subject(info_)] * len(one_hot_label_mat))  # 修复：跨会话按被试分组
    #
    if src_set == 'III':
        source_feature, source_label = np.vstack(feature_list_iii), np.vstack(label_list_iii)
    elif src_set == 'IV':
        source_feature, source_label = np.vstack(feature_list_iv), np.vstack(label_list_iv)
    else:
        source_feature, source_label = np.vstack(feature_list_v), np.vstack(label_list_v)

    if tar_set == 'III':
        target_feature, target_label = np.vstack(feature_list_iii), np.vstack(label_list_iii)
    elif tar_set == 'IV':
        target_feature, target_label = np.vstack(feature_list_iv), np.vstack(label_list_iv)
    else:
        target_feature, target_label = np.vstack(feature_list_v), np.vstack(label_list_v)

    target_set = {'feature': target_feature, 'label': target_label, 'subject': np.asarray(subjects[tar_set])}
    source_set = {'feature': source_feature, 'label': source_label}
    return target_set, source_set



def get_true_label_session1(datapath, tar_set):
    return get_dataset_cross_session1(datapath, tar_set, tar_set)[0]['label'].argmax(1)[:, None]


def get_true_label_allsession(datapath, tar_set):
    return get_dataset_cross_allsession(datapath, tar_set, tar_set)[0]['label'].argmax(1)[:, None]
