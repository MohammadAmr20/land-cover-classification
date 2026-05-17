import argparse
import torch
import optuna
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import SatelliteSegmentationDataset
from losses import SymmetricCrossEntropyLoss
from trainer import SegmentationTrainer
from factory import get_model 

def objective(trial, args):
    # ---------------------------------------------------------
    # 1. DEFINE THE SEARCH SPACE
    # Tell Optuna what values it is allowed to guess
    # ---------------------------------------------------------
    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True) # Log scale is best for learning rates
    batch_size = trial.suggest_categorical('batch_size', [4, 8, 16])
    optimizer_name = trial.suggest_categorical('optimizer', ['Adam', 'AdamW', 'SGD'])
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    print(f"\n--- Starting Trial {trial.number} ---")
    print(f"Params: lr={lr:.6f}, batch={batch_size}, opt={optimizer_name}, wd={weight_decay:.6f}")

    # ---------------------------------------------------------
    # 2. SETUP DATA & MODEL (Using Trial's batch_size)
    # ---------------------------------------------------------
    train_data = SatelliteSegmentationDataset(args.data_root, split='train', augment=True)
    val_data = SatelliteSegmentationDataset(args.data_root, split='val')
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=4)

    model = get_model(args.model_name, args.in_channels, args.num_classes)
    criterion = SymmetricCrossEntropyLoss(alpha=0.1, beta=1.0, num_classes=args.num_classes, ignore_index=0)

    # ---------------------------------------------------------
    # 3. SETUP OPTIMIZER (Using Trial's choices)
    # ---------------------------------------------------------
    if optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)

    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    # ---------------------------------------------------------
    # 4. RUN TRAINER AND RETURN METRIC
    # ---------------------------------------------------------
    # Make sure experiments are saved in separate folders per trial
    args.exp_name = f"tune_{args.model_name}_trial_{trial.number}"

    trainer = SegmentationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=args.device,
        args=args,
        scheduler=scheduler
    )
    
    # Run training and get the best mIoU for this trial
    best_miou = trainer.run()
    
    return best_miou

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='dataset/splits_processed_256')
    parser.add_argument('--epochs', type=int, default=20) # Keep epochs lower during tuning
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--in_channels', type=int, default=12)
    parser.add_argument('--num_classes', type=int, default=5)
    parser.add_argument('--model_name', type=str, default='unet')
    parser.add_argument('--n_trials', type=int, default=30, help="How many total models to test")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    # Create an Optuna study. Since we want highest mIoU, direction is 'maximize'
    study = optuna.create_study(direction="maximize", study_name="segmentation_tuning")
    
    # Run the optimization
    # Note: We use a lambda to pass 'args' into the objective function
    study.optimize(lambda trial: objective(trial, args), n_trials=args.n_trials)

    # Print the final results
    print("\n==================================================")
    print("HYPERPARAMETER TUNING COMPLETE!")
    print("==================================================")
    print(f"Best Trial: {study.best_trial.number}")
    print(f"Best mIoU: {study.best_value * 100:.2f}%")
    print("Best Hyperparameters:")
    for key, value in study.best_params.items():
        print(f"    {key}: {value}")

if __name__ == '__main__':
    main()