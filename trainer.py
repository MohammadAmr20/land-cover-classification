import os
import torch
from tqdm import tqdm
from metrics import SegmentationMetrics

class SegmentationTrainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, device, args,scheduler):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.args = args
        self.scheduler = scheduler

        # State tracking
        self.best_miou = 0.0
        self.epochs_no_improve = 0
        self.history = {'train_loss': [], 'val_loss': [], 'val_miou': []}
        
        # Metrics
        class_names = ['Unknown', 'Greenery', 'Sand', 'Water', 'Cement']
        self.val_metric_tracker = SegmentationMetrics(
            num_classes=args.num_classes, ignore_index=0, class_names=class_names
        )

        self.out_dir = os.path.join('experiments', args.exp_name)
        os.makedirs(self.out_dir, exist_ok=True)

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.args.epochs} [Train]")
        
        for images, masks in pbar:
            images, masks = images.to(self.device), masks.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, masks)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        return total_loss / len(self.train_loader)

    def validate(self, epoch):
        self.model.eval()
        total_loss = 0.0
        self.val_metric_tracker.reset()
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{self.args.epochs} [Valid]")
        with torch.no_grad():
            for images, masks in pbar:
                images, masks = images.to(self.device), masks.to(self.device)

                logits = self.model(images)
                loss = self.criterion(logits, masks)
                total_loss += loss.item()
                
                self.val_metric_tracker.update(logits, masks)
                pbar.set_postfix({'loss': loss.item()})

        report, epoch_miou = self.val_metric_tracker.get_classification_report()
        return total_loss / len(self.val_loader), epoch_miou, report

    def run(self):
        print(f"Starting Training on {self.device}...")
        for epoch in range(1, self.args.epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss, val_miou, report = self.validate(epoch)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_miou'].append(val_miou)
            
            print(f"\n--- Epoch {epoch} Results ---")
            print(f"Train Loss: {train_loss:.4f} | Validation Loss: {val_loss:.4f}")
            print(report)

            # --- NEW: Step the Scheduler ---
            if self.scheduler is not None:
                # ReduceLROnPlateau requires a metric to monitor (we use val_miou)
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_miou)
                else:
                    # Other schedulers like StepLR or CosineAnnealing just step normally
                    self.scheduler.step()
                
                # Print the current learning rate to monitor it
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f"[*] Current Learning Rate: {current_lr:.6f}")

            # Checkpoint & Early Stopping logic
            if val_miou > self.best_miou:
                self.best_miou = val_miou
                self.epochs_no_improve = 0
                ckpt_path = os.path.join(self.out_dir, 'best_model.pth')
                torch.save(self.model.state_dict(), ckpt_path)
                print(f"[*] New Best mIoU! Model saved to {ckpt_path}\n")
            else:
                self.epochs_no_improve += 1
                if self.epochs_no_improve >= self.args.patience:
                    print(f"\n[!] Early Stopping at Epoch {epoch}. Best mIoU: {self.best_miou*100:.2f}%.")
                    break
        return self.best_miou