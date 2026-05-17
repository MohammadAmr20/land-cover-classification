import torch
import numpy as np

class SegmentationMetrics:
    def __init__(self, num_classes=5, ignore_index=0, class_names=None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names if class_names else [f"Class {i}" for i in range(num_classes)]
        self.reset()
        
    def reset(self):
        """Resets the accumulated metrics for a new epoch."""
        self.total_tp = np.zeros(self.num_classes)
        self.total_fp = np.zeros(self.num_classes)
        self.total_fn = np.zeros(self.num_classes)
        
    def update(self, preds, targets):
        """
        Updates the metric tracker with predictions and targets from a single batch.
        Args:
            preds: Tensor of shape [B, C, H, W] or [B, H, W]
            targets: Tensor of shape [B, H, W] containing class indices
        """
        if preds.dim() == 4:
            preds = torch.argmax(preds, dim=1)
            
        preds = preds.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()
        
        for cls in range(self.num_classes):
            if cls == self.ignore_index:
                continue
                
            pred_inds = preds == cls
            target_inds = targets == cls
            
            tp = (pred_inds & target_inds).sum()
            fp = (pred_inds & ~target_inds).sum()
            fn = (~pred_inds & target_inds).sum()
            
            self.total_tp[cls] += tp
            self.total_fp[cls] += fp
            self.total_fn[cls] += fn
            
    def get_metrics(self):
        """Computes current Precision, Recall, F1, and IoU based on accumulated values."""
        iou = self.total_tp / np.maximum(self.total_tp + self.total_fp + self.total_fn, 1)
        precision = self.total_tp / np.maximum(self.total_tp + self.total_fp, 1)
        recall = self.total_tp / np.maximum(self.total_tp + self.total_fn, 1)
        f1 = 2 * (precision * recall) / np.maximum(precision + recall, 1e-8)
        
        # Calculate miou over classes that actually appeared in targets or predictions
        valid_classes = []
        for i in range(self.num_classes):
            if i != self.ignore_index and (self.total_tp[i] + self.total_fp[i] + self.total_fn[i]) > 0:
                valid_classes.append(i)
        
        if not valid_classes:
            miou = 0.0
        else:
            miou = np.mean([iou[i] for i in valid_classes])
            
        return {
            'iou': iou,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'miou': miou,
            'valid_classes': valid_classes
        }
        
    def get_classification_report(self):
        """Returns a formatted string report for all metrics and the computed mIoU."""
        metrics = self.get_metrics()
        
        report = "\n" + "="*68 + "\n"
        report += f"{'Class Name':<15} | {'IoU (%)':<9} | {'Precision':<9} | {'Recall':<9} | {'F1-Score':<9}\n"
        report += "-"*68 + "\n"
        
        for cls in range(self.num_classes):
            if cls == self.ignore_index:
                continue
                
            if cls not in metrics['valid_classes']:
                report += f"{self.class_names[cls]:<15} | {'N/A':<9} | {'N/A':<9} | {'N/A':<9} | {'N/A':<9}\n"
                continue
                
            iou = metrics['iou'][cls] * 100
            prec = metrics['precision'][cls] * 100
            rec = metrics['recall'][cls] * 100
            f1 = metrics['f1'][cls] * 100
            
            report += f"{self.class_names[cls]:<15} | {iou:>6.2f}    | {prec:>6.2f}    | {rec:>6.2f}    | {f1:>6.2f}\n"
            
        report += "="*68 + "\n"
        report += f"Mean IoU (mIoU) Ignored Unknown: {metrics['miou']*100:.2f}%\n"
        report += "="*68 + "\n"
        
        return report, metrics['miou']
