#!/usr/bin/env bash
# =============================================================================
# setup-voxtral.sh
#
# Installs vLLM (nightly/main branch) on macOS Apple Silicon and downloads
# the Voxtral-Mini-4B-Realtime-2602 model for local serving.
#
# Everything is deployed to the directory this script is run from.
# Target: 16 GB M2 Mac Mini running macOS 14+
#
# NOTE ON METAL/GPU ACCELERATION:
#   As of Feb 2026, Voxtral's novel architecture is only in vLLM's main branch.
#   The vllm-metal plugin (GPU via MLX) is pinned to vLLM 0.13.0 and does NOT
#   yet support Voxtral. This script builds vLLM from source for CPU execution,
#   which is the only working path for Voxtral on macOS right now.
#
#   When vllm-metal catches up to support Voxtral's architecture, you can
#   switch to: curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash
#   for full Metal GPU acceleration.
#
# Usage:
#   mkdir voxtral && cd voxtral
#   chmod +x setup-voxtral.sh
#   ./setup-voxtral.sh
# =============================================================================

set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
BASE_DIR="$(pwd)"
VENV_DIR="$BASE_DIR/.venv"
MODEL_ID="mistralai/Voxtral-Mini-4B-Realtime-2602"
MODEL_CACHE="$BASE_DIR/models"
API_KEY_FILE="$BASE_DIR/.api_key"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ── Pre-flight checks ───────────────────────────────────────────────────────
info "Deploying to: $BASE_DIR"
info "Running pre-flight checks..."

# Must be macOS on Apple Silicon
if [[ "$(uname)" != "Darwin" ]]; then
    error "This script is for macOS only."
fi
if [[ "$(uname -m)" != "arm64" ]]; then
    error "This script requires Apple Silicon (arm64). Got: $(uname -m)"
fi
success "macOS on Apple Silicon detected"

# Check available RAM
total_mem_gb=$(sysctl -n hw.memsize | awk '{printf "%.0f", $1 / 1073741824}')
info "Total system memory: ${total_mem_gb} GB"
if (( total_mem_gb < 16 )); then
    warn "Less than 16 GB RAM detected. The model may not fit comfortably."
fi

# Check Xcode Command Line Tools (needed for building from source)
if ! xcode-select -p &>/dev/null; then
    info "Installing Xcode Command Line Tools (required for building vLLM)..."
    xcode-select --install
    echo ""
    warn "Xcode CLT installation started. Please complete the dialog, then re-run this script."
    exit 0
fi
success "Xcode Command Line Tools found"

# ── Install uv if not present ────────────────────────────────────────────────
if ! command -v uv &>/dev/null; then
    info "Installing uv (fast Python package manager)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Source the uv env so it's available in this session
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

    if ! command -v uv &>/dev/null; then
        error "uv installation failed. Please install manually: https://docs.astral.sh/uv/"
    fi
    success "uv installed"
else
    success "uv already installed: $(uv --version)"
fi

# ── Create virtual environment ───────────────────────────────────────────────
info "Creating Python 3.11 virtual environment at $VENV_DIR ..."
uv venv --python 3.11 "$VENV_DIR"

# Activate for the rest of the script
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
success "Virtual environment created and activated"

# ── Install PyTorch (CPU, macOS) ─────────────────────────────────────────────
info "Installing PyTorch (CPU/MPS) for macOS..."
uv pip install torch torchvision torchaudio
success "PyTorch installed"

# ── Build & install vLLM from source (main branch = nightly) ────────────────
info "Cloning vLLM main branch (this contains Voxtral architecture support)..."
WORK_DIR=$(mktemp -d)
trap 'rm -rf "$WORK_DIR"' EXIT

cd "$WORK_DIR"
git clone --depth 1 https://github.com/vllm-project/vllm.git
cd vllm

info "Installing vLLM build dependencies..."
uv pip install -r requirements/cpu.txt --index-strategy unsafe-best-match 2>/dev/null || \
    uv pip install -r requirements/cpu.txt || true

info "Building and installing vLLM from source (this takes a few minutes)..."
export VLLM_TARGET_DEVICE=cpu
uv pip install -e .
success "vLLM installed from source (main branch)"

cd "$BASE_DIR"

# ── Install Voxtral-specific dependencies ────────────────────────────────────
info "Installing mistral_common with audio support..."
uv pip install "mistral_common[audio]"
success "mistral_common[audio] installed"

info "Installing additional audio dependencies..."
uv pip install soundfile librosa
success "Audio dependencies installed"

# ── Download the Voxtral model ───────────────────────────────────────────────
info "Downloading Voxtral-Mini-4B-Realtime-2602 (~8.9 GB)..."
mkdir -p "$MODEL_CACHE"
info "Model will be cached at: $MODEL_CACHE"
echo ""

# Check if HF_TOKEN is set (model may be gated)
if [[ -z "${HF_TOKEN:-}" ]]; then
    warn "HF_TOKEN is not set. If the model is gated, download will fail."
    warn "Set it with: export HF_TOKEN=hf_your_token_here"
    echo ""
fi

# Download into local models directory
export HF_HOME="$MODEL_CACHE"
python -c "
from huggingface_hub import snapshot_download
import os

token = os.environ.get('HF_TOKEN', None)
print('Downloading model (this may take a while on first run)...')
path = snapshot_download(
    '$MODEL_ID',
    token=token,
    resume_download=True,
)
print(f'Model downloaded to: {path}')
"
success "Model downloaded"

# ── Generate API key ─────────────────────────────────────────────────────────
info "Generating API key for authenticated access..."

if [[ -f "$API_KEY_FILE" ]]; then
    warn "Existing API key found at $API_KEY_FILE — keeping it."
    VLLM_API_KEY=$(cat "$API_KEY_FILE")
else
    VLLM_API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
    echo "$VLLM_API_KEY" > "$API_KEY_FILE"
    chmod 600 "$API_KEY_FILE"
    success "API key generated and stored at: $API_KEY_FILE"
fi

# ── Create the launch script ────────────────────────────────────────────────
LAUNCH_SCRIPT="$BASE_DIR/serve-voxtral.sh"
cat > "$LAUNCH_SCRIPT" << 'LAUNCH_EOF'
#!/usr/bin/env bash
# =============================================================================
# serve-voxtral.sh — Launch vLLM serving Voxtral-Mini-4B-Realtime-2602
#
# Authentication is REQUIRED. The API key is loaded from .api_key
# Clients must include: Authorization: Bearer <key>
#
# Usage:
#   ./serve-voxtral.sh                    # default settings
#   MAX_MODEL_LEN=8192 ./serve-voxtral.sh # custom context length
#   PORT=9000 ./serve-voxtral.sh          # custom port
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
MODEL_ID="mistralai/Voxtral-Mini-4B-Realtime-2602"
API_KEY_FILE="$SCRIPT_DIR/.api_key"

# ── Load API key ─────────────────────────────────────────────────────────────
if [[ ! -f "$API_KEY_FILE" ]]; then
    echo "ERROR: No API key found at $API_KEY_FILE"
    echo "Re-run setup-voxtral.sh or manually create the file with your key."
    exit 1
fi
VLLM_API_KEY=$(cat "$API_KEY_FILE")

if [[ -z "$VLLM_API_KEY" ]]; then
    echo "ERROR: API key file is empty."
    exit 1
fi

# ── Defaults (tuned for 16 GB M2 Mac Mini) ──────────────────────────────────
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"     # ~22 min recording at 80ms/token
KV_CACHE_SPACE="${VLLM_CPU_KVCACHE_SPACE:-4}"
PORT="${PORT:-8000}"

# Activate venv
source "$VENV_DIR/bin/activate"

# Model cache lives in the project directory
export HF_HOME="$SCRIPT_DIR/models"

# macOS CPU-specific tuning
export VLLM_TARGET_DEVICE=cpu
export VLLM_CPU_KVCACHE_SPACE="$KV_CACHE_SPACE"
export VLLM_CPU_OMP_THREADS_BIND=auto

# API key auth — vLLM reads this env var automatically
export VLLM_API_KEY

# Disable compile caching (recommended by Mistral)
export VLLM_DISABLE_COMPILE_CACHE=1

echo "============================================="
echo " Voxtral-Mini-4B-Realtime-2602"
echo " Port:          $PORT"
echo " Max model len: $MAX_MODEL_LEN"
echo " KV cache:      ${KV_CACHE_SPACE} GB"
echo " Device:        CPU (Apple Silicon)"
echo " Auth:          ENABLED (Bearer token required)"
echo "============================================="
echo ""
echo "Authenticated endpoints (/v1/*):"
echo "  Models:   http://localhost:$PORT/v1/models"
echo "  Chat:     http://localhost:$PORT/v1/chat/completions"
echo "  Realtime: ws://localhost:$PORT/v1/realtime"
echo ""
echo "Other endpoints:"
echo "  Health:   http://localhost:$PORT/health"
echo ""
echo "Your API key: $VLLM_API_KEY"
echo ""
echo "Client usage:"
echo "  curl -H 'Authorization: Bearer $VLLM_API_KEY' http://localhost:$PORT/v1/models"
echo ""

vllm serve "$MODEL_ID" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --dtype float16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --tensor-parallel-size 1 \
    --api-key "$VLLM_API_KEY"
LAUNCH_EOF

chmod +x "$LAUNCH_SCRIPT"
success "Launch script created at: $LAUNCH_SCRIPT"

# ── Create a quick test script ───────────────────────────────────────────────
TEST_SCRIPT="$BASE_DIR/test-voxtral.sh"
cat > "$TEST_SCRIPT" << 'TEST_EOF'
#!/usr/bin/env bash
# Quick health check and model listing for the authenticated vLLM server
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8000}"
BASE="http://localhost:$PORT"
API_KEY_FILE="$SCRIPT_DIR/.api_key"

# Load API key
if [[ -f "$API_KEY_FILE" ]]; then
    API_KEY=$(cat "$API_KEY_FILE")
else
    echo "No API key found at $API_KEY_FILE"
    echo "Provide it manually: VLLM_API_KEY=your-key ./test-voxtral.sh"
    API_KEY="${VLLM_API_KEY:-}"
fi

if [[ -z "$API_KEY" ]]; then
    echo "ERROR: No API key available. Cannot authenticate."
    exit 1
fi

AUTH_HEADER="Authorization: Bearer $API_KEY"

echo "Testing vLLM server at $BASE ..."
echo ""

echo "── Health check (no auth required) ──"
curl -s "$BASE/health" && echo " ✓" || echo " ✗ (server not running?)"
echo ""

echo "── Available models (authenticated) ──"
curl -s -H "$AUTH_HEADER" "$BASE/v1/models" | python3 -m json.tool 2>/dev/null || echo "Failed (401 Unauthorized?)"
echo ""

echo "── Without auth (should get 401) ──"
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "$BASE/v1/models")
if [[ "$HTTP_CODE" == "401" ]]; then
    echo "✓ Unauthenticated request correctly rejected (HTTP 401)"
else
    echo "⚠ Got HTTP $HTTP_CODE — expected 401. Check API key config."
fi
echo ""

echo "── Simple completion test (authenticated) ──"
curl -s -H "$AUTH_HEADER" \
    -H "Content-Type: application/json" \
    "$BASE/v1/chat/completions" \
    -d '{
        "model": "mistralai/Voxtral-Mini-4B-Realtime-2602",
        "messages": [{"role": "user", "content": "Hello, can you hear me?"}],
        "max_tokens": 64
    }' | python3 -m json.tool 2>/dev/null || echo "Failed to reach /v1/chat/completions"

echo ""
echo "For realtime audio streaming, connect via WebSocket to:"
echo "  ws://localhost:$PORT/v1/realtime"
echo "  (include the API key as a query param or in the WebSocket headers)"
TEST_EOF

chmod +x "$TEST_SCRIPT"

# ── Create key management helper ─────────────────────────────────────────────
MANAGE_SCRIPT="$BASE_DIR/manage-voxtral-key.sh"
cat > "$MANAGE_SCRIPT" << 'MANAGE_EOF'
#!/usr/bin/env bash
# =============================================================================
# manage-voxtral-key.sh — View or rotate the vLLM API key
#
# Usage:
#   ./manage-voxtral-key.sh show       # Display current key
#   ./manage-voxtral-key.sh rotate     # Generate a new key (requires restart)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
API_KEY_FILE="$SCRIPT_DIR/.api_key"

case "${1:-show}" in
    show)
        if [[ -f "$API_KEY_FILE" ]]; then
            echo "Current API key:"
            cat "$API_KEY_FILE"
        else
            echo "No API key found. Run setup-voxtral.sh first."
            exit 1
        fi
        ;;
    rotate)
        NEW_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
        echo "$NEW_KEY" > "$API_KEY_FILE"
        chmod 600 "$API_KEY_FILE"
        echo "New API key generated: $NEW_KEY"
        echo ""
        echo "IMPORTANT: Restart the vLLM server for the new key to take effect."
        echo "  1. Stop  serve-voxtral.sh (Ctrl+C)"
        echo "  2. Start serve-voxtral.sh"
        echo "  3. Update all clients with the new key"
        ;;
    *)
        echo "Usage: $0 {show|rotate}"
        exit 1
        ;;
esac
MANAGE_EOF

chmod +x "$MANAGE_SCRIPT"
success "Key management script created at: $MANAGE_SCRIPT"

# ── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo "============================================="
echo -e " ${GREEN}Setup complete!${NC}"
echo "============================================="
echo ""
echo " Deployed to:         $BASE_DIR"
echo " Virtual environment: .venv/"
echo " Model cache:         models/"
echo ""
echo -e " ${GREEN}API key:${NC}              $VLLM_API_KEY"
echo " Key stored at:       .api_key  (chmod 600)"
echo ""
echo " Start server:        ./serve-voxtral.sh"
echo " Test server:         ./test-voxtral.sh"
echo " View/rotate key:     ./manage-voxtral-key.sh show | rotate"
echo ""
echo " Customize:           MAX_MODEL_LEN=8192 PORT=9000 ./serve-voxtral.sh"
echo ""
echo " API key auth is enabled on all /v1/* endpoints."
echo " Rotate keys with: ./manage-voxtral-key.sh rotate"
echo ""
echo "┌─────────────────────────────────────────────────────────────────┐"
echo "│  CPU NOTE: Currently running on CPU (not Metal GPU).            │"
echo "│  Voxtral's architecture is not yet in vllm-metal.               │"
echo "│  Track: https://github.com/vllm-project/vllm-metal              │"
echo "└─────────────────────────────────────────────────────────────────┘"
echo ""
