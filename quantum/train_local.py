import torch
import torch.nn.functional as F

def train_local_vqc(model, X, y, epochs=5, lr=0.015):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    leakage_log = []

    batch_size = 16
    optimizer.zero_grad()

    for _ in range(epochs):
        epoch_loss = 0.0
        for i in range(len(X)):
            # optimizer.zero_grad() <-- REMOVED

            probs = model(X[i])
            loss = F.nll_loss(
                torch.log(probs.unsqueeze(0)),
                torch.tensor([y[i] % 2])  # binary task
            )

            loss.backward()
            
            if (i + 1) % batch_size == 0 or (i + 1) == len(X):
                optimizer.step()
                optimizer.zero_grad()

            # Store raw measurement (LEAKAGE)
            leakage_log.append(probs.detach().numpy())
            
            epoch_loss += loss.item()
            
        # Early Stopping
        if epoch_loss / len(X) < 0.3:
            break

    return leakage_log

def train_dp_sgd_vqc(model, X, y, epochs=5, lr=0.015, epsilon=0.5, delta=1e-5, max_grad_norm=1.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    leakage_log = []

    batch_size = 16
    
    import math
    sigma = (math.sqrt(2 * math.log(1.25 / delta)) * 2 * max_grad_norm) / epsilon

    for _ in range(epochs):
        epoch_loss = 0.0
        
        # We process in batches to accumulate clipped grads and add noise once per batch
        n_samples = len(X)
        for batch_start in range(0, n_samples, batch_size):
            batch_end = min(n_samples, batch_start + batch_size)
            current_batch_size = batch_end - batch_start
            
            # Initialize accumulated gradients dictionary
            acc_grads = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
            
            for i in range(batch_start, batch_end):
                model.zero_grad()
                
                probs = model(X[i])
                loss = F.nll_loss(
                    torch.log(probs.unsqueeze(0)),
                    torch.tensor([y[i] % 2])
                )
                loss.backward()
                
                # Clip per-sample gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                
                # Accumulate clipped gradients
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if p.grad is not None:
                            acc_grads[name] += p.grad
                            
                # Store raw measurement
                leakage_log.append(probs.detach().numpy())
                epoch_loss += loss.item()
                
            # Now add noise to accumulated gradients and take an optimizer step
            optimizer.zero_grad()
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in acc_grads:
                        # Add Gaussian noise
                        noise = torch.normal(mean=0.0, std=sigma, size=acc_grads[name].shape).to(acc_grads[name].device)
                        noisy_grad = acc_grads[name] + noise
                        # Average over batch size
                        p.grad = noisy_grad / current_batch_size
            
            optimizer.step()

        if epoch_loss / len(X) < 0.3:
            break

    return leakage_log
