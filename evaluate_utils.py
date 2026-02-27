# -*- coding:utf-8 -*- 


from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
import numpy as np
from collections import defaultdict
import traceback
import torch
FIV_tp = 184.47
FIV_fp = 0
IC = 12.19

# FIV_tp = 2612.76
# FIV_fp = 0
# IC = 131.2544

def mean_std(metric_list):
    results = defaultdict(list)
    for metric in metric_list:
        for k,v in metric.items():
            results[k].append(v)
    for k,v in results.items():
        print(k, np.mean(v), np.std(v))

def calculate_fin_metrics(metric):
    ic = 10.241865
    fiv_tp = 248.441359
    oc = 198.810727
    c_m = metric['c_m']
    tn, fp, fn, tp = c_m[0],c_m[1],c_m[2],c_m[3]
    roi = (tp * fiv_tp - (tp + fp) * ic - fn * oc) / ((tp + fp) * ic) * 100
    moic = ((tp * fiv_tp) - fn * oc) / ((tp + fp) * ic)
    metric["roi"] = roi
    metric["moic"] = moic
    return metric

def evaluate_softmax_output(labels, outputs):
    pred = outputs.argmax(-1)
    tn, fp, fn, tp = confusion_matrix(labels, pred).ravel()
    roi = ((tp * FIV_tp) + (fp * FIV_fp) - (tp + fp) * IC) / ((tp + fp) * IC) * 100
    metirc = {
        "acc":accuracy_score(labels, pred),
        "pre":precision_score(labels, pred),
        "rec":recall_score(labels, pred),
        "f1":f1_score(labels, pred),
        "f1_w":f1_score(labels,pred, average="weighted"),
        "f1_m":f1_score(labels,pred, average="macro"),
        "roi": roi,
        "auc":roc_auc_score(labels, pred),
        "c_m":confusion_matrix(labels,pred).ravel()
    }
    return calculate_fin_metrics(metirc)



def evaluate(lables, probs):

    # TODO: 在方法中转化标签
    if len(probs.shape) == 2:
        l = np.argmax(lables,axis=-1)
        p = np.argmax(probs,axis=-1)
    else:

        p = probs
        l = lables

    # if len(lables.shape) == 2:
    #     l = np.argmax(lables,axis=-1)
    # else:
    #     l = lables

    acc = accuracy_score(l, p)

    pre = precision_score(l, p)
    rec = recall_score(l, p)
    f1 = f1_score(l, p)

    pre_ma = precision_score(l, p, average='macro')
    rec_ma = recall_score(l, p, average='macro')
    f1_ma = f1_score(l, p, average='macro')
    f1_w =f1_score(l, p, average='weighted')

    pre_mi = precision_score(l, p, average='micro')
    rec_mi = recall_score(l, p, average='micro')
    f1_mi = f1_score(l, p, average='micro')

    tn, fp, fn, tp = confusion_matrix(l, p).ravel()
    roi = ((tp * FIV_tp) + (fp * FIV_fp) - (tp+fp) * IC) / ((tp+fp) * IC) * 100

    try:
        # if len(probs.shape) == 2:
        #     indexs = probs.argmax(axis=-1).unsqueeze(-1)
        #     probs_ = torch.gather(probs,dim=1, index=indexs)
        #     auc = roc_auc_score(lables, probs_)
        # else:
        auc = roc_auc_score(lables, probs)
    except:
        auc = 0
        traceback.print_exc()


    return {
        "acc": acc,
        "pre": pre,
        "rec": rec,
        "f1": f1,
        "auc": auc,
        "roi": roi,
        "pre_ma": pre_ma,
        "rec_ma": rec_ma,
        "f1_ma": f1_ma,
        "pre_mi": pre_mi,
        "rec_mi": rec_mi,
        "f1_mi": f1_mi,
        "f1_w": f1_w,
        "c_m": (tn, fp, fn, tp)

    }
