#!/bin/bash
#SBATCH --job-name=rank_t2v2
#SBATCH -p defq
#SBATCH --nodelist=node207
#SBATCH --gres=gpu:A10:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=02:00:00
#SBATCH --output=/home/skalra/FlexLLaVA/jobs/rank_t2v2_%j.out
# Table II (side draft, tab:rank) re-check, 2026-12-12. Projected-token rank at n=256 for every model
# that still exists, on the paper protocol (COCO train2017, seed 0, 24 images) and on 256 images.
# Adds scale-robust metrics (rank after per-token L2 norm, entropy effective rank, linear rank).
# CUDA: cuda12.6/toolkit/12.6 (matryoshka-mm env, torch +cu12x), as the eval launchers.
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda12.6/toolkit/12.6
eval "$(conda shell.bash hook)"
conda activate matryoshka-mm
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "torch sees no GPU"; exit 4; }
export HF_HOME=/var/scratch/skalra/.cache/huggingface
cd /home/skalra/FlexLLaVA
C=/var/scratch/skalra/flexllava/checkpoints

for N in 24 256; do
  echo "######## N_IMAGES=$N  $(date)"
  python3 debug/measure_token_rank.py --ckpt $C/elastic-finetune-tinyllama-m3-pool-lora   --tag anchors-only-ssa-run2   --n_images $N --seed 0
  python3 debug/measure_token_rank.py --ckpt $C/elastic-finetune-tinyllama-m3-pool-nolora --tag anchors-only-nossa-run3 --n_images $N --seed 0
  python3 debug/measure_token_rank.py --ckpt $C/elastic-finetune-tinyllama-v8-parcel      --tag ntr-v8-final          --n_images $N --seed 0
  python3 debug/measure_token_rank.py --ckpt $C/baseline-tinyllama-ladder-finetune       --tag m3-tinyllama --m3_tokens 256 --n_images $N --seed 0
  # MQT's own package must shadow ours (see debug/measure_mqt_rank.py); subshell keeps PYTHONPATH local.
  (
    export PYTHONPATH=/home/skalra/FlexLLaVA/MQT-LLaVA${PYTHONPATH:+:${PYTHONPATH}}
    python3 debug/measure_mqt_rank.py --ckpt $C/baseline-tinyllama-mqt-finetune --model_name llava_baseline-tinyllama-mqt-finetune \
        --tag mqt-tinyllama --n_images $N --seed 0 --num_visual_tokens 256
    python3 debug/measure_mqt_rank.py --ckpt gordonhu/MQT-LLaVA-7b --tag mqt-7b-official --n_images $N --seed 0 --num_visual_tokens 256
  )
done
echo "all done $(date)"
