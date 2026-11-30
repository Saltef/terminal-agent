#!/usr/bin/env bash
# Setup script for a rented GPU box (Ubuntu, 24GB GPU, Docker pre-installed).
# Run: bash gpu_setup.sh
set -e

echo "=== Terminal Agent Probe: GPU Box Setup ==="
echo ""

# 1. Clone repo
if [ -d "terminal-agent" ]; then
    echo "[1/7] Repo already cloned, pulling latest..."
    cd terminal-agent && git pull
else
    echo "[1/7] Cloning repo..."
    git clone https://github.com/Saltef/terminal-agent.git
    cd terminal-agent
fi
ROOT=$(pwd)

# 2. Python venv + deps
echo "[2/7] Setting up Python environment..."
python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
pip install -q -r requirements-train.txt 2>/dev/null || echo "  (requirements-train.txt not found — install later for LoRA step)"

# 3. Install Ollama + pull model
echo "[3/7] Installing Ollama and pulling command-r7b..."
if ! command -v ollama &>/dev/null; then
    curl -fsSL https://ollama.com/install.sh | sh
fi
ollama serve &>/dev/null &
OLLAMA_PID=$!
sleep 3
ollama pull command-r7b
echo "  Ollama running (PID $OLLAMA_PID), command-r7b ready."

# 4. Build Docker image
echo "[4/7] Building Docker sandbox image..."
docker build -t tprobe-sandbox docker/

# 5. Create .env
echo "[5/7] Setting up .env..."
if [ -f .env ]; then
    echo "  .env already exists:"
    cat .env
    echo ""
    read -p "  Overwrite? [y/N] " yn
    if [[ ! "$yn" =~ ^[Yy]$ ]]; then
        echo "  Keeping existing .env."
    else
        rm .env
    fi
fi

if [ ! -f .env ]; then
    read -sp "  Paste your Cohere API key (input hidden): " COHERE_KEY
    echo ""
    cat > .env <<EOF
# Student = Cohere Command R7B via Ollama
STUDENT_BASE_URL=http://localhost:11434/v1
STUDENT_MODEL=command-r7b
STUDENT_API_KEY=

# Teacher = Cohere Command A+ via API
TEACHER_BASE_URL=https://api.cohere.ai/compatibility/v1
TEACHER_MODEL=command-a-plus
TEACHER_API_KEY=${COHERE_KEY}
EOF
    echo "  .env created."
fi

# 6. Self-test
echo "[6/7] Running self-test (no model, no Docker)..."
python tests/test_pipeline.py
echo "  Self-test passed."

# 7. Oracle check
echo "[7/7] Running oracle check (Docker backend, must be 100%)..."
python scripts/02_run_eval.py --client oracle --name _setup_oracle --backend docker
# Clean up
rm -rf runs/_setup_oracle

echo ""
echo "============================================"
echo "  Setup complete! GPU box is ready."
echo "============================================"
echo ""
echo "Next steps — run each one and check the output:"
echo ""
echo "  source .venv/bin/activate"
echo ""
echo "  # 1. Generate tasks (300 train, 150 test)"
echo "  python scripts/01_build_tasks.py"
echo ""
echo "  # 2. Oracle validation (must be 100%)"
echo "  python scripts/02_run_eval.py --client oracle --name oracle"
echo ""
echo "  # 3. Arm A: Baseline"
echo "  python scripts/02_run_eval.py --client STUDENT --name baseline"
echo ""
echo "  # 4. Teacher trajectories"
echo "  python scripts/03_collect_teacher.py --samples 2"
echo ""
echo "  # 5. Arm B: Few-shot"
echo "  python scripts/02_run_eval.py --client STUDENT --name fewshot2 --fewshot data/sft/sft.jsonl --k 2"
echo ""
echo "  # 6. Arm C: LoRA (requires requirements-train.txt)"
echo "  python scripts/04_train_lora.py --model CohereLabs/c4ai-command-r7b-12-2024 --data data/sft/sft.jsonl --load-4bit"
echo "  vllm serve CohereLabs/c4ai-command-r7b-12-2024 --enable-lora --lora-modules probe=out/lora --max-lora-rank 16 &"
echo "  # Update .env: STUDENT_BASE_URL=http://localhost:8000/v1, STUDENT_MODEL=probe"
echo "  python scripts/02_run_eval.py --client STUDENT --name lora"
echo ""
echo "  # 7. Compare"
echo "  python scripts/05_compare.py runs/baseline runs/fewshot2"
echo "  python scripts/05_compare.py runs/baseline runs/lora"
echo ""
echo "Or run everything automatically:"
echo "  bash scripts/gpu_run_all.sh"
echo ""
echo "To download results when done:"
echo "  tar czf results.tar.gz runs/ data/tasks/manifest.json"
