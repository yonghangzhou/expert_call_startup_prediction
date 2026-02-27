# -*- coding:utf-8 -*- 


import torch
from torch.utils.data import Dataset

# for batch_size = 1
class VCDataset_B1(Dataset):
    def __init__(self, data_pd, feature="_gptsummary",has_topic=True):
        # features -> [mpnet_features, qwen3_features]
        super(VCDataset_B1, self).__init__()
        self.data = data_pd
        self.feature = feature
        self.has_topic = has_topic

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        line = self.data.iloc[idx]
        a = []
        features = line[self.feature]

        for l in range(len(features)):
            d = torch.Tensor(features[l])  # length * 768
            a.append(d)

        company_id = torch.tensor([line["company_id"]])

        env = torch.Tensor(line["crunch_feature_2"].astype(float))
        call_record = torch.Tensor(line["call_record"].astype(float))


        if self.has_topic:
            topic = torch.Tensor(line["topic"].astype(float))
            env = torch.concat([env, call_record, topic])
        else:
            env = torch.concat([env, call_record])

        return {
            "q_a": a,
            "env": env,
            "label_o": torch.Tensor([line["label"]]).long(),
            "company_id": company_id,
        }