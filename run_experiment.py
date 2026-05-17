import os
import sys
import subprocess
import argparse

def main():
    parser = argparse.ArgumentParser(description="Experiment Tracker and Runner")
    parser.add_argument('exp_name', type=str, help="Name of the experiment to run")
    # We use parse_known_args so we can pass the rest of the args cleanly to train.py
    args, unknown = parser.parse_known_args()

    exp_dir = os.path.join('experiments', args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    log_file = os.path.join(exp_dir, 'train_log.txt')

    print(f"==================================================")
    print(f"🚀 STARTING EXPERIMENT: {args.exp_name}")
    print(f"==================================================")
    print(f"[*] Training logs will be redirected to: {log_file}")

    # Build train command
    train_cmd = [sys.executable, 'train.py', '--exp_name', args.exp_name] + unknown
    
    # Run training
    print(f"[*] Executing: {' '.join(train_cmd)}")
    with open(log_file, 'w') as f:
        process = subprocess.Popen(train_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        # Tee output to both console and file
        for line in process.stdout:
            print(line, end='')
            f.write(line)
            f.flush()
            
        process.wait()
        
    if process.returncode != 0:
        print("[!] Training failed! Aborting error analysis.")
        sys.exit(process.returncode)

    print(f"\n==================================================")
    print(f"📊 TRAINING COMPLETE. STARTING ERROR ANALYSIS...")
    print(f"==================================================")

    # Build error analysis command
    eval_cmd = [sys.executable, 'error_analysis.py', '--exp_name', args.exp_name]
    subprocess.run(eval_cmd, check=True)
    
    print(f"\n✅ EXPERIMENT {args.exp_name} FULLY COMPLETE.")
    print(f"Artifacts saved in: experiments/{args.exp_name}/")

if __name__ == '__main__':
    main()
