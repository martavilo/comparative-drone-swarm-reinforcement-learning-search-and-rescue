#!/bin/bash

#==============================================================================
# TRAIN ALL 3 MODELS SEQUENTIALLY
#==============================================================================
# This script trains Model 1, 2, and 3 one after the other
# Estimated total time: 6-10 hours
# Can be run overnight without user intervention
#==============================================================================

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Logging function
log() {
    echo -e "${BLUE}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')] ✓ $1${NC}"
}

log_error() {
    echo -e "${RED}[$(date '+%Y-%m-%d %H:%M:%S')] ✗ $1${NC}"
}

log_section() {
    echo ""
    echo -e "${YELLOW}════════════════════════════════════════════════════════════${NC}"
    echo -e "${YELLOW}  $1${NC}"
    echo -e "${YELLOW}════════════════════════════════════════════════════════════${NC}"
    echo ""
}

#==============================================================================
# TRAINING FUNCTION
#==============================================================================
train_model() {
    local model_num=$1
    local model_name=$2
    local script=$3
    local model_dir
    case $model_num in
        1) model_dir="model_1_dumb_rl" ;;
        2) model_dir="model_2_memory_rl" ;;
        3) model_dir="model_3_bfs_rl" ;;
    esac
    local log_file="$SCRIPT_DIR/$model_dir/training.log"
    
    log_section "Training Model $model_num: $model_name"
    
    log "Starting training at $(date '+%Y-%m-%d %H:%M:%S')"
    log "Output: $log_file"
    log ""
    
    if python "$script" 2>&1 | tee "$log_file"; then
        log_success "Model $model_num ($model_name) training completed successfully!"
        return 0
    else
        log_error "Model $model_num ($model_name) training FAILED!"
        return 1
    fi
}

#==============================================================================
# MAIN TRAINING SEQUENCE
#==============================================================================

log_section "🚀 STARTING 3-MODEL TRAINING SEQUENCE"
log "Total estimated time: 6-10 hours"
log "All output will be logged to training_*.log files"
log ""

START_TIME=$(date +%s)

# Model 1: Dumb RL (fast - ~30-60 min)
if ! train_model 1 "Dumb_RL" "model_1_dumb_rl/train_model_1_dumb_rl.py"; then
    log_error "Model 1 training failed. Aborting."
    exit 1
fi

# Model 2: Memory RL (slow - ~4-8 hours)
if ! train_model 2 "Memory_RL" "model_2_memory_rl/train_model_2_memory_rl.py"; then
    log_error "Model 2 training failed. Aborting."
    exit 1
fi

# Model 3: RL+BFS (medium - ~1-2 hours)
if ! train_model 3 "BFS_RL" "model_3_bfs_rl/train_model_3_bfs_rl.py"; then
    log_error "Model 3 training failed. Aborting."
    exit 1
fi

#==============================================================================
# TRAINING COMPLETE
#==============================================================================

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
MINUTES=$((ELAPSED / 60))
HOURS=$((MINUTES / 60))
MINS=$((MINUTES % 60))

log_section "✅ ALL MODELS TRAINED SUCCESSFULLY!"
log "Total training time: ${HOURS}h ${MINS}m"
log ""
log "Next steps:"
log "  1. Run: python analyze_models.py"
log "  2. Review training results and compare models"
log "  3. Test each model with: python test_all_models.py"
log ""

# Try to run analyzer automatically
log_section "Analyzing training results..."
if python analyze_models.py 2>&1 | tee "analysis_results.log"; then
    log_success "Analysis complete! See analysis_results.log for details"
else
    log_error "Analysis failed. Run manually with: python analyze_models.py"
fi

log_section "🎉 TRAINING PIPELINE COMPLETE!"
