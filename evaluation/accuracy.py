import torch

def evaluate_accuracy(model, X, y):
    correct = 0
    with torch.no_grad():
        for i in range(len(X)):
            probs = model(X[i])
            pred = torch.argmax(probs).item()
            if pred == (y[i] % 2):
                correct += 1
    return correct / len(X)
