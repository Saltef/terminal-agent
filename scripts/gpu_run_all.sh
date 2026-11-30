#!/usr/bin/env bash
# Full pipeline runner for a GPU box that has already been set up with gpu_setup.sh.
# Run: bash gpu_run_all.sh
set -e

cd "$(dirname "$0")/.."
source .venv/bin/activate

echo "=== Terminal Agent Probe: Full Pipeline ==="
START=$(date +%s)

# 1. Generate tasks
echo ""
echo ">>> [1/9] Generating tasks..."
python scripts/01_build_tasks.py

# 2. Oracle validation
echo ""
echo ">>> [2/9] Oracle check (must be 100%)..."
python scripts/02_run_eval.py --client oracle --name oracle --workers 4
grep -q '"pass_rate": 1.0' runs/oracle/summary.json || { echo "FATAL: oracle is not 100%"; exit 1; }
echo "  Oracle: 100% — checkers validated."

# 3. Arm A: Baseline
echo ""
echo ">>> [3/9] Arm A: Baseline eval..."
python scripts/02_run_eval.py --client STUDENT --name baseline --workers 4
echo "  Baseline complete."

# 4. Teacher collection
echo ""
echo ">>> [4/9] Collecting teacher trajectories (Command A+, 2 samples per task)..."
python scripts/03_collect_teacher.py --samples 2
echo "  Teacher collection complete."

# 5. Arm B: Few-shot
echo ""
echo ">>> [5/9] Arm B: Few-shot eval..."
python scripts/02_run_eval.py --client STUDENT --name fewshot2 --fewshot data/sft/sft.jsonl --k 2 --workers 4
echo "  Few-shot eval complete."

# 6. Arm C: LoRA training
echo ""
echo ">>> [6/9] Arm C: LoRA fine-tune..."
pip install -q -r requirements-train.txt 2>/dev/null || true
python scripts/04_train_lora.py \
    --model CohereLabs/c4ai-command-r7b-12-2024 \
    --data data/sft/sft.jsonl \
    --load-4bit
echo "  LoRA training complete."

# 7. Serve LoRA model + run eval
echo ""
echo ">>> [7/9] Starting vLLM with LoRA adapter..."
vllm serve CohereLabs/c4ai-command-r7b-12-2024 \
    --enable-lora \
    --lora-modules probe=out/lora \
    --max-lora-rank 16 \
    --port 8000 &
VLLM_PID=$!

echo "  Waiting for vLLM to be ready..."
for i in $(seq 1 60); do
    if curl -s http://localhost:8000/v1/models >/dev/null 2>&1; then
        echo "  vLLM ready."
        break
    fi
    sleep 5
done

# Save original .env student settings and switch to vLLM
cp .env .env.bak
sed -i 's|^STUDENT_BASE_URL=.*|STUDENT_BASE_URL=http://localhost:8000/v1|' .env
sed -i 's|^STUDENT_MODEL=.*|STUDENT_MODEL=probe|' .env

echo ""
echo ">>> [8/9] Arm C: LoRA eval..."
python scripts/02_run_eval.py --client STUDENT --name lora --workers 4
echo "  LoRA eval complete."

# Also re-run baseline through vLLM for fair comparison
sed -i 's|^STUDENT_MODEL=.*|STUDENT_MODEL=CohereLabs/c4ai-command-r7b-12-2024|' .env
echo "  Re-running baseline through vLLM for fair comparison..."
python scripts/02_run_eval.py --client STUDENT --name baseline_vllm --workers 4

# Restore .env and stop vLLM
cp .env.bak .env
rm .env.bak
kill $VLLM_PID 2>/dev/null || true

# 9. Comparisons
echo ""
echo ">>> [9/9] Paired comparisons..."
echo ""
echo "--- Baseline vs Few-shot ---"
python scripts/05_compare.py runs/baseline runs/fewshot2
echo ""
echo "--- Baseline (vLLM) vs LoRA ---"
python scripts/05_compare.py runs/baseline_vllm runs/lora
echo ""

# Package results
echo ">>> Packaging results..."
tar czf results.tar.gz runs/ data/tasks/manifest.json
ELAPSED=$(( $(date +%s) - START ))
echo ""
echo "============================================"
echo "  Pipeline complete in $(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s"
echo "  Results: results.tar.gz"
echo "============================================"
echo ""
echo "Download with:  scp <host>:$(pwd)/results.tar.gz ."
