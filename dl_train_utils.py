import torch
import torch.nn.functional as F
import traceback





def attention_entropy_loss(dialog_attention_list, call_attention):
    dialog_attention_entropy = 0
    call_attention_entropy = 0
    for dialig_attention in dialog_attention_list:
        dialig_attention_ = dialig_attention.squeeze(2) #1 * dialog_len
        dialog_attention_entropy += torch.sum(dialig_attention_ * torch.log(dialig_attention_))
    call_attention_ = call_attention.squeeze(1)
    call_attention_entropy += torch.sum(call_attention_ * torch.log(call_attention_))
    return (dialog_attention_entropy + call_attention_entropy * 10) * -1.0




def KL_loss(mu_list, logvar_list):
    kl = 0
    for i in range(len(mu_list)):
        mu = mu_list[i]
        logvar = logvar_list[i]
        kl_ = (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)).mean()
        assert kl_ >= 0
        kl += kl_
    return kl

def YT_loss(yt, label,device):
    l = yt.shape[0]
    label_ = label.repeat(l,1).squeeze(1)
    loss_ = F.binary_cross_entropy(yt, label_.unsqueeze(1).float(), reduction='none')
    weight = torch.exp2(torch.flip(torch.arange(l),dims=[0]) * -1.0).to(device)
    loss = torch.sum(loss_ * weight)
    return loss

def YT_KL_loss(yt, yt_prior):
    eps = 1e-6
    q = torch.clamp(yt, eps, 1 - eps)
    p = torch.clamp(yt_prior, eps, 1 - eps)
    kl = q * torch.log(q / p) - (1-q) * torch.log((1-q) / (1-p))
    return kl.mean()




def HAN_batch1_train_one_epoch_generative(model, dataloader,optim, loss_fn, device, n_batch=32, l1=0.01, l2=0.01, l3=0.01):

    model.train()
    total_loss = 0
    output_list = []
    label_list = []
    step = 0
    metrics = dict()
    for batch in dataloader:
        try:
            step += 1
            q_a = [i.to(device) for i in batch["q_a"]]
            label_o = batch["label_o"].squeeze(1).to(device)

            env = batch["env"].to(device)
            output, mu_list, logvar_list, yt, yt_prior,dialog_weight_list,call_weight = model(q_a, env, reparameterize=True)
            loss = loss_fn(output, label_o) / n_batch
            kl_loss = KL_loss(mu_list, logvar_list) / n_batch
            yt_loss = YT_loss(yt, label_o, device)
            yt_kl_loss = YT_KL_loss(yt, yt_prior)
            loss = loss + l1 * kl_loss + l2 * yt_loss + l3 * yt_kl_loss
            loss.backward()

            if step % n_batch == 0:
                optim.step()
                optim.zero_grad()
            total_loss += loss.item()

            output_list.append(output.cpu().detach())
            label_list.append(label_o.cpu().detach())

        except:
            traceback.print_exc()

    outputs = F.softmax(torch.concat(output_list), dim=-1)
    labels = torch.concat(label_list)

    # metrics = evaluate(labels, outputs)
    metric_loss  = total_loss / len(dataloader)
    return metric_loss, outputs, labels

def HAN_batch1_test_one_epoch_generative(model,dataloader,loss_fn,device):
    model.eval()
    total_loss = 0
    output_list = []
    label_list = []
    company_ids = []
    metrics = dict()
    yt_list = []
    dialog_weight_list = []
    call_weight_list = []

    for batch in dataloader:
        try:
            q_a = [i.to(device) for i in batch["q_a"]]
            label_o = batch["label_o"].squeeze(1).to(device)
            company_id = batch["company_id"]
            env = batch["env"].to(device)

            with torch.no_grad():
                output_list_ = []
                for i in range(16):

                    output, mu_list, logvar_list, yt, yt_prior,dialog_weight,call_weight = model(q_a, env, reparameterize=False)
                    output_list_.append(output)

                yt_list.append(yt)
                dialog_weight_list.append(dialog_weight)
                call_weight_list.append(call_weight)

                output = torch.concat(output_list_, dim=0)
                output = torch.mean(output, dim=0, keepdim=True)

                loss = loss_fn(output, label_o)
            total_loss += loss.item()
            output_list.append(output.cpu().detach())
            label_list.append(label_o.cpu().detach())
            company_ids.append(company_id)
        except:

            traceback.print_exc()
    outputs = F.softmax(torch.concat(output_list), dim=-1)
    labels = torch.concat(label_list)
    com_ids = torch.concat(company_ids)
    # metrics = evaluate(labels, outputs)
    metric_loss = total_loss / len(dataloader)

    return metric_loss, outputs, labels, com_ids,yt_list, (dialog_weight_list,call_weight_list)



