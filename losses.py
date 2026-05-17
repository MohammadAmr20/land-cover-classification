import torch
import torch.nn as nn
import torch.nn.functional as F

class SymmetricCrossEntropyLoss(nn.Module):
    """
    Symmetric Cross Entropy Loss for robust learning with noisy labels.
    Formula: Loss = alpha * CE + beta * RCE
    Where:
    - CE is the standard Cross Entropy Loss
    - RCE is the Reverse Cross Entropy: -sum(pred_probs * log(true_one_hot))
    """
    def __init__(self, alpha=0.1, beta=1.0, num_classes=5, ignore_index=0):
        super(SymmetricCrossEntropyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, pred, labels):
        # 1. Standard Cross Entropy Loss (CE)
        ce = F.cross_entropy(pred, labels, ignore_index=self.ignore_index)

        # 2. Reverse Cross Entropy (RCE)
        # Apply softmax to get predictions as probabilities
        pred_probs = F.softmax(pred, dim=1)
        # Clamp predictions to avoid log(0) mathematically
        pred_probs = torch.clamp(pred_probs, min=1e-7, max=1.0)
        
        # We need to create one-hot labels, but handle the ignore_index securely
        # Temporarily replace ignore_index with 0 so F.one_hot doesn't throw an out-of-bounds error
        mask = (labels != self.ignore_index)
        safe_labels = labels.clone()
        safe_labels[~mask] = 0
        
        # Convert to one-hot: [B, H, W] -> [B, H, W, C] -> [B, C, H, W]
        label_one_hot = F.one_hot(safe_labels, num_classes=self.num_classes).float().permute(0, 3, 1, 2)
        # Clamp one-hot labels to avoid log(0) in RCE calculation (as per Wang et al.)
        label_one_hot = torch.clamp(label_one_hot, min=1e-4, max=1.0)
        
        # Calculate RCE: - sum(pred_probs * log(label_one_hot))
        rce = -1 * (pred_probs * torch.log(label_one_hot)).sum(dim=1)
        
        # Apply the mask to cleanly drop ignore_index pixels from the RCE term
        if mask.sum() > 0:
            rce = rce[mask].mean()
        else:
            rce = 0.0
            
        # Combine weighted losses
        loss = (self.alpha * ce) + (self.beta * rce)
        return loss
