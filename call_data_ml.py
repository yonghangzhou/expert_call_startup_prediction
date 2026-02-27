
import pandas as pd
import numpy as np
import scipy

import importlib

import evaluate_utils
importlib.reload(evaluate_utils)


from sklearn.model_selection import train_test_split

def topic_toarray(x):
    num_topic = 100
    result = np.zeros([num_topic])
    for i in x["topic_100"]:
        result[i[0]] = i[1]
    return result

def topic_(x):
    return np.concatenate([x["topic"],x["call_record"]])

def tfidf_(x):
    return np.concatenate([x["tfidf_sp"].toarray().flatten(), x["call_record"]])


def topic_crunch(x, keys=["topic","call_record","crunch_feature_2"]):
    return np.concatenate([x[k] for k in keys])

def tfidf_crunch(x, keys=["tfidf_sp","call_record","crunch_feature_2"]):
    x_list = []
    for k in keys:
        if "sp" in k:
            x_list.append(x[k].toarray().flatten())
        else:
            x_list.append(x[k])
    return np.concatenate(x_list)





def get_data_ml_with_call_record(path,balanced=False):
    global data
    if data is None:
        print("load data for disk")
        data = pd.read_pickle(path)
        data["topic"] = data.apply(topic_toarray, axis=1)
        data["topic_"] = data.apply(topic_ , axis=1)
        data["tfidf_"] = data.apply(tfidf_, axis=1)
    else:
        print("dataset loaded")
    data_train, data_test = train_test_split(data, shuffle=True, test_size=0.2)
    if not balanced:
        data_test_0 = data_test.query("label == 0")
        data_test_1 = data_test.query("label == 1")
        data_test = pd.concat([data_test_0,data_test_1.sample(56)])



    data_topic = {
        "train_x": np.stack(data_train["topic_"]),
        "train_y": np.array(data_train["label"].values),
        "test_x": np.stack(data_test["topic_"]),
        "test_y": np.array(data_test["label"].values),
        # "test_x_":np.stack(data_test_["topic"]),
        # "test_y_":np.array(data_test_["label"].values)

    }

    data_tfidf = {
        "train_x": np.vstack(list(data_train["tfidf_"].values)),
        "train_y": np.array(data_train["label"].values),
        "test_x": np.vstack(list(data_test["tfidf_"].values)),
        "test_y": np.array(data_test["label"].values),
        # "test_x_":scipy.sparse.vstack(list(data_test_["tf_idf"].values)),
        # "test_y_":np.array(data_test_["label"].values)
    }

    return data_topic,data_tfidf


def get_data_ml(path,balanced=False):
    global data
    if data is None:
        print("load data for disk")
        data = pd.read_pickle(path)
        data["topic"] = data.apply(topic_toarray, axis=1)
    else:
        print("dataset loaded")
    data_train, data_test = train_test_split(data, shuffle=True, test_size=0.2)
    if not balanced:
        data_test_0 = data_test.query("label == 0")
        data_test_1 = data_test.query("label == 1")
        data_test = pd.concat([data_test_0,data_test_1.sample(56)])

    data_topic = {
        "train_x": np.stack(data_train["topic"]),
        "train_y": np.array(data_train["label"].values),
        "test_x": np.stack(data_test["topic"]),
        "test_y": np.array(data_test["label"].values),

    }

    data_tfidf = {
        "train_x": scipy.sparse.vstack(list(data_train["tfidf_sp"].values)),
        "train_y": np.array(data_train["label"].values),
        "test_x": scipy.sparse.vstack(list(data_test["tfidf_sp"].values)),
        "test_y": np.array(data_test["label"].values),

    }

    return data_topic,data_tfidf





