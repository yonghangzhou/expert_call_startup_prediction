# -*- coding:utf-8 -*- 

import time

from torch.optim import Adam
from torch.utils.data import DataLoader
from utils import EarlyStopper,plot_metrics, set_seed, merge_metrics,save_history
from evaluate_utils import evaluate_softmax_output as evaluate
import os
import torch
import torch.nn as nn
import pandas as pd
import call_data_ml
from sklearn.model_selection import train_test_split
from vc_models_generative import HAN_B1
from vc_datasets import VCDataset_B1
from dl_train_utils import HAN_batch1_train_one_epoch_generative, HAN_batch1_test_one_epoch_generative
from ray import tune, train
from ray.tune.schedulers import ASHAScheduler
import tempfile
import ray
from ray.tune import Checkpoint, CheckpointConfig
import traceback
from ray_utils import start_tune




def read_and_process_data2(data_path, seed=42):
    data = pd.read_pickle(data_path)
    train_data = data.query("train == 1")
    test_data = data.query("train == 0")
    return train_data, test_data


def train_model(params):
    # print(params)
    feature = params["feature"]
    if feature == "mpnet":
        f_name = "mpnet_features_gptsummary"
        in_feature = 768

    else:
        f_name = "qwen3_features"
        in_feature = 4096

    lr = params["lr"]
    batch_size = params["batch_size"]
    dropout = params["dropout"]
    hidden_size = params["hidden_size"]
    l1 = params["l1"]
    l2 = params["l2"]
    l3 = params["l3"]

    data_path = "expert_call_prediction/calldata/call_crunch_merge_exactmatch_with_{}_feature_gpt.pickle".format(feature)

    train_data, test_data = read_and_process_data2(data_path)

    train_dataset = VCDataset_B1(train_data, feature=f_name,has_topic=False)
    test_dataset = VCDataset_B1(test_data, feature=f_name, has_topic=False)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HAN_B1(device, params, in_feature=in_feature,hidden_size=hidden_size,e_feature=69,dropout=dropout).to(device)

    checkpoint = train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_dict = torch.load(os.path.join(checkpoint_dir, "checkpoint"))
            model.load_state_dict(checkpoint_dict)

    loss_fn = nn.CrossEntropyLoss()
    optim = Adam(model.parameters(), lr = lr, weight_decay = 0.01)
    stoper = EarlyStopper(model, patience=30, min_delta=0.0001, model_path="xxx.pth")

    # metrics_list_train = []
    # metrics_list_test = []

    for i in range(500):
        train_loss, train_outputs, train_labels = HAN_batch1_train_one_epoch_generative(model,train_loader,optim,loss_fn,device,n_batch=batch_size,l1=l1,l2=l2,l3=l3)
        test_loss, test_outputs, test_labels, company_ids = HAN_batch1_test_one_epoch_generative(model, test_loader, loss_fn, device)
        train_metrics = evaluate(train_labels,train_outputs)
        test_metrics= evaluate(test_labels,test_outputs)
        train_metrics["loss"] = train_loss
        test_metrics["loss"] = test_loss

        metrics_merge = merge_metrics(train_metrics, test_metrics)
        # print("epoch {}: \t, train_loss: {:.4f}\t test_loss: {:.4f}\t train_f1: {:.4f}\t test_f1:{:.4f}\t".format(
        #     i, train_metrics["loss"], test_metrics["loss"], train_metrics["f1"], test_metrics["f1"]))
        # if i % 10 == 0:
        #     plot_metrics(metrics_list_train, metrics_list_test, keys=["loss", "acc", "pre", "rec", "f1", "f1_w", "f1_m", "roi", "auc"])
        early_stop = stoper.early_stop(test_metrics)

        if early_stop:
            print("early stop!!!")
            break


        with tempfile.TemporaryDirectory() as tmpdir:
            save_history((train_metrics, test_metrics), os.path.join(tmpdir, "history.pickle"))
            if stoper.should_save:
                print("test_metrics:", test_metrics)
                torch.save(
                    # {"model_state": stoper.best_param,
                    {"model_state": model.state_dict(),
                     "test_outputs":(test_outputs, test_labels, company_ids)},
                    os.path.join(tmpdir, "checkpoint1.pt"),
                )
                print("saved checkpoint！")
                tune.report(metrics=metrics_merge, checkpoint=Checkpoint.from_directory(tmpdir))
            else:
                tune.report(metrics=metrics_merge)


def get_config():
    trial_times = 1
    test_name = "HAN_generative"
    # test_name = "HAN_test"
    search_space = {
        "dropout": tune.grid_search([0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]),
        "batch_size": tune.grid_search([8,16,32,64,128]),
        "lr": tune.grid_search([1e-2,1e-3,1e-4,1e-5,1e-6]),
        "feature": tune.grid_search(["mpnet"]),

        "with_env": tune.grid_search([True]),
        "act":tune.grid_search(["tanh"]),
        "env_hidden_size": tune.grid_search([128,256,512,768]),
        "hidden_size": tune.grid_search([128,256,512,768]),
        "with_position_encoding": tune.grid_search([False,True]),
        "l1": tune.grid_search([1e-2,1e-2,1e-3,1e-4,1e-5]),
        "l2": tune.grid_search([1e-2,1e-2,1e-3,1e-4,1e-5]),
        "l3": tune.grid_search([1e-2,1e-2,1e-3,1e-4,1e-5]),
    }

    storage_path = "expert_call_prediction/ray_results/dl/tune_HAN_B1_generative"
    trainable_with_gpu = tune.with_resources(train_model, {"cpu": 8, "gpu": 1})
    return storage_path, search_space, trainable_with_gpu, test_name, trial_times



if __name__ == "__main__":
    print("tune position encoding")
    time.sleep(3)
    start_tune(get_config, "/expert_call_prediction/code")
#









