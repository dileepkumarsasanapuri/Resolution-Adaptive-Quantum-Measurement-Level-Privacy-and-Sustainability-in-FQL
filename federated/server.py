import torch

def federated_average(models):
    """
    FedAvg over quantum model parameters.
    """
    global_model = models[0]
    global_dict = global_model.state_dict()

    for key in global_dict.keys():
        global_dict[key] = torch.mean(
            torch.stack([m.state_dict()[key] for m in models]), dim=0
        )

    global_model.load_state_dict(global_dict)
    return global_model
