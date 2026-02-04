#!/bin/bash
# Submit benchmark SLURM jobs for efficient DNA language models
# Supports running all benchmarks or specific ones with configurable resources
#
# Benchmark Modes:
#   INFERENCE:   Forward pass only (speed, memory, perplexity, quantization)
#   TRAINING:    Full training with backward pass (memory ablation, training time)
#   FINETUNING:  Task-specific adaptation (downstream, LoRA ablation)
#
# Usage: ./submit_all_benchmarks.sh [OPTIONS] [BENCHMARK...]
#
# Examples:
#   ./submit_all_benchmarks.sh --email user@example.com              # Run all benchmarks
#   ./submit_all_benchmarks.sh --email user@example.com inference    # Run inference benchmarks only
#   ./submit_all_benchmarks.sh --email user@example.com training     # Run training benchmarks only
#   ./submit_all_benchmarks.sh --email user@example.com perplexity memory_ablation
#   ./submit_all_benchmarks.sh --list                                # List available benchmarks

set -e

# =============================================================================
# Default Configuration
# =============================================================================
EMAIL=""
TIME="12:00:00"
MEM="120G"
CPUS="24"
PARTITION="h100"
GPUS="1"
NODES="1"
CONDA_ENV="efficient_glm"
WORK_DIR="/work/gr-fe/saadat/efficient_glm"
LOG_DIR="${WORK_DIR}/log"
OUTPUT_BASE="results"
MODELS="genalm-110m genalm-336m nt-500m nt-2.5b"
DRY_RUN=false
SKIP_LORA_BENCHMARKS=false
INCLUDE_OPTIONAL=false

# Array to track submitted job IDs for dependency management
SUBMITTED_JOB_IDS=()

# =============================================================================
# Benchmark Definitions
# Each benchmark: job_name|output_subdir|extra_args
#
# Naming conventions:
#   - Canonical benchmark names (see benchmarks/run_all_experiments.py)
#   - Directory format: {mode}_{benchmark}_bs{batch_size}[_seq{length}][_r{lora_rank}]
#   - No abbreviations (e.g., 'memory_ablation' not 'mem_ablation')
#
# Organized by mode:
#   INFERENCE:   perplexity, throughput, quantization
#   TRAINING:    memory_ablation, training_time, memory_progressive
#   FINETUNING:  tasks, lora_sweep, efficiency_comparison
# =============================================================================
declare -A BENCHMARKS=(
    # INFERENCE MODE: Forward pass only, no gradients
    # Default: batch_size=16, seq_lengths=[256,512,1024,2048]
    ["perplexity"]="perplexity|inference_perplexity_bs16|--benchmark perplexity"
    ["throughput"]="throughput|inference_throughput_bs16_seq256-2048|--inference"
    ["quantization"]="quantization|inference_quantization_bs16|--benchmark quantization"
    ["quantization_embedding"]="quantization_embedding|inference_quantization_embedding_bs16|--inference --quantization"
    
    # TRAINING MODE: Full training with backward pass
    # Default: batch_size=16, seq_length=1000, DeepSpeed ZeRO-offload ENABLED
    ["memory_ablation"]="memory_ablation|training_memory_ablation_bs16_seq1000|--benchmark memory_ablation --include-zero --batch-size 16"
    ["training_time"]="training_time|training_time_bs16_seq1000|--benchmark training_time --batch-size 16"
    ["memory_progressive"]="memory_progressive|training_memory_progressive_bs16_seq1000|--benchmark memory_progressive --batch-size 16"
    
    # FINETUNING MODE: LoRA or head-only fine-tuning
    # Default: batch_size=16, lora_rank=16, epochs=5
    ["lora_finetuning"]="lora_finetuning|finetuning_tasks_bs16_r16|--downstream --epochs 5 --batch-size 16 --lora-rank 16"
    ["lora_sweep"]="lora_sweep|finetuning_lora_sweep_bs16|--benchmark lora_sweep"
    ["efficiency_comparison"]="efficiency_comparison|finetuning_comparison_bs16|--benchmark efficiency_comparison"
    
    # COMBINED: Full benchmark suite (inference + baseline comparison)
    ["core"]="core_benchmarks|all_benchmarks_bs16_r16|--all --baseline-comparison --epochs 5 --batch-size 16 --lora-rank 16"
)

# Ordered list for consistent iteration - grouped by mode
BENCHMARK_ORDER=(
    # Inference benchmarks
    perplexity
    throughput
    quantization
    quantization_embedding
    # Training benchmarks
    memory_ablation
    training_time
    memory_progressive
    # Finetuning benchmarks
    lora_finetuning
    lora_sweep
    efficiency_comparison
)

# Default main benchmark set (required for paper figures)
MAIN_BENCHMARKS=(
    perplexity
    throughput
    memory_ablation
    efficiency_comparison
    quantization_embedding
)

# Optional benchmarks (only run when explicitly enabled)
OPTIONAL_BENCHMARKS=(
    quantization
    lora_finetuning
    lora_sweep
    memory_progressive
)

# Mode groups for convenience
declare -A MODE_GROUPS=(
    ["inference"]="perplexity throughput quantization quantization_embedding"
    ["training"]="memory_ablation training_time memory_progressive"
    ["finetuning"]="lora_finetuning lora_sweep efficiency_comparison"
    ["all"]="${BENCHMARK_ORDER[*]}"
)

# =============================================================================
# Helper Functions
# =============================================================================
usage() {
    cat <<EOF
Usage: $0 [OPTIONS] [BENCHMARK...]

Submit SLURM benchmark jobs for efficient DNA language models.

Options:
  -e, --email EMAIL       Email for SLURM notifications (required)
  -t, --time TIME         Job time limit (default: $TIME)
  -m, --mem MEMORY        Memory allocation (default: $MEM)
  -c, --cpus CPUS         CPUs per task (default: $CPUS)
  -p, --partition PART    SLURM partition (default: $PARTITION)
  -g, --gpus NUM          Number of GPUs (default: $GPUS)
  -n, --nodes NUM         Number of nodes (default: $NODES)
      --conda-env ENV     Conda environment name (default: $CONDA_ENV)
      --models "M1 M2..."  Models to benchmark (default: $MODELS)
      --output-base DIR   Base output directory (default: $OUTPUT_BASE)
      --dry-run           Print job scripts without submitting
      --skip-lora-benchmarks  Skip LoRA-specific benchmarks (lora_finetuning, lora_sweep)
                              These are useful for LoRA tuning but not for efficient vs original comparison
      --include-optional  Include optional benchmarks (LoRA + training memory)
  -l, --list              List available benchmarks and exit
  -h, --help              Show this help message

Available Benchmarks (by mode):

  INFERENCE MODE (forward pass only, no gradients)
  ------------------------------------------------
    perplexity             Pseudo-perplexity validation (original vs efficient)
    throughput             Throughput and memory benchmarks (seq/s, peak GB)
    quantization           Quantization impact on downstream tasks (4-bit, 8-bit)
    quantization_embedding Embedding correlation analysis for quantization (cosine similarity)

  TRAINING MODE (full training with backward pass, DeepSpeed ZeRO-offload)
  ------------------------------------------------------------------------
    memory_ablation        Memory ablation (FlashAttn/Checkpointing/ZeRO comparison)
    training_time          Training time benchmark (seconds per epoch)
    memory_progressive     Training memory with progressive optimizations

  FINETUNING MODE (LoRA or head-only fine-tuning)
  -----------------------------------------------
    lora_finetuning        Downstream tasks with LoRA (promoter, enhancer, TF binding)
    lora_sweep             LoRA hyperparameter sweep (rank, alpha)
    efficiency_comparison  Efficient vs original implementation comparison

  COMBINED
  --------
    core                   Full benchmark suite (inference + downstream + baseline)

  MODE SHORTCUTS
  --------------
    inference              Run all inference benchmarks
    training               Run all training benchmarks
    finetuning             Run all finetuning benchmarks

If no benchmarks are specified, only the main benchmark set will be submitted.

Examples:
  $0 --email user@example.com                                     # Submit main benchmarks only
  $0 --email user@example.com --include-optional                  # Submit main + optional
  $0 --email user@example.com inference                           # All inference benchmarks
  $0 --email user@example.com training                            # All training benchmarks
  $0 --email user@example.com perplexity_validation memory_ablation  # Specific benchmarks
  $0 --email user@example.com --time 24:00:00 --mem 120G core
  $0 --dry-run --email user@example.com training                  # Preview without submitting
  $0 --email user@example.com --skip-lora-benchmarks              # Skip LoRA tuning benchmarks
EOF
    exit 0
}

list_benchmarks() {
    cat <<EOF
Available benchmarks organized by mode:

INFERENCE MODE (forward pass only, batch_size=16, seq_lengths=256-2048)
-----------------------------------------------------------------------
  perplexity             Pseudo-perplexity validation (original vs efficient) [MAIN]
  throughput             Throughput and memory benchmarks (seq/s, peak GB) [MAIN]
  quantization           Quantization impact on downstream tasks (4-bit, 8-bit) [MAIN]
  quantization_embedding Embedding correlation analysis for quantization [OPTIONAL]

TRAINING MODE (full training, batch_size=16, seq_length=1000, DeepSpeed ON)
--------------------------------------------------------------------------
  memory_ablation        Memory ablation (FlashAttn/Checkpointing/ZeRO comparison) [MAIN]
  training_time          Training time benchmark (seconds per epoch)
  memory_progressive     Training memory with progressive optimizations [OPTIONAL]

FINETUNING MODE (LoRA/head-only, batch_size=16, lora_rank=16, epochs=5)
-----------------------------------------------------------------------
  lora_finetuning        Downstream tasks with LoRA (promoter, enhancer, TF binding) [OPTIONAL]
  lora_sweep             LoRA hyperparameter sweep (rank, alpha) [OPTIONAL]
  efficiency_comparison  Efficient vs original implementation comparison [MAIN]

COMBINED
--------
  core                   Full benchmark suite (inference + downstream + baseline)

MODE SHORTCUTS (submit all benchmarks in a mode):
-------------------------------------------------
  inference   = perplexity + throughput + quantization + quantization_embedding
  training    = memory_ablation + training_time + memory_progressive
  finetuning  = lora_finetuning + lora_sweep + efficiency_comparison

Default settings:
  - DeepSpeed ZeRO Stage 2 with CPU offload: ENABLED for training benchmarks
  - Precision: BF16
  - Models: genalm-110m genalm-336m nt-500m nt-2.5b
EOF
    exit 0
}

error() {
    echo "Error: $1" >&2
    exit 1
}

# Expand mode shortcuts to individual benchmarks
expand_mode() {
    local mode="$1"
    if [ -n "${MODE_GROUPS[$mode]}" ]; then
        echo "${MODE_GROUPS[$mode]}"
    else
        echo "$mode"
    fi
}

# =============================================================================
# Job Submission Function
# =============================================================================
submit_job() {
    local benchmark_key="$1"
    local config="${BENCHMARKS[$benchmark_key]}"
    
    if [ -z "$config" ]; then
        error "Unknown benchmark: $benchmark_key"
    fi
    
    # Parse config: job_name|output_subdir|extra_args
    local job_name output_subdir extra_args
    job_name=$(echo "$config" | cut -d'|' -f1)
    output_subdir=$(echo "$config" | cut -d'|' -f2)
    extra_args=$(echo "$config" | cut -d'|' -f3-)
    
    local output_dir="${OUTPUT_BASE}/${output_subdir}"
    
    local job_script="#!/bin/bash
#SBATCH --chdir ${WORK_DIR}
#SBATCH --nodes ${NODES}
#SBATCH --ntasks 1
#SBATCH --cpus-per-task ${CPUS}
#SBATCH --partition=${PARTITION}
#SBATCH --gres=gpu:${GPUS}
#SBATCH --mem ${MEM}
#SBATCH --time ${TIME}
#SBATCH --mail-user=${EMAIL}
#SBATCH --mail-type=END
#SBATCH -J ${job_name}
#SBATCH -o ${LOG_DIR}/${job_name}_%J.out
#SBATCH -e ${LOG_DIR}/${job_name}_%J.err

echo \"========================================\"
echo \"Benchmark: ${benchmark_key}\"
echo \"Job ID: \${SLURM_JOB_ID}\"
echo \"Node: \$(hostname)\"
echo \"GPU: \$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)\"
echo \"Start time: \$(date)\"
echo \"========================================\"

eval \"\$(conda shell.bash hook)\"
conda activate ${CONDA_ENV}

# Ensure DeepSpeed is installed (required for training benchmarks)
python -c \"import deepspeed\" 2>/dev/null || pip install deepspeed --quiet

# Set up single-GPU DeepSpeed environment (no MPI needed for single GPU)
export MASTER_ADDR=localhost
export MASTER_PORT=29500
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1

# Print environment info
python -c \"import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')\"
python -c \"from efficient_glm import __version__; print(f'efficient_glm: {__version__}')\"
python -c \"import deepspeed; print(f'DeepSpeed: {deepspeed.__version__}')\" 2>/dev/null || echo \"DeepSpeed: not installed\"

echo \"\"
echo \"Running benchmark...\"
echo \"\"

python -m benchmarks.run_all_experiments \\
    ${extra_args} \\
    --models ${MODELS} \\
    --output-dir ${output_dir} \\
    --device cuda

echo \"\"
echo \"========================================\"
echo \"End time: \$(date)\"
echo \"Benchmark completed!\"
echo \"========================================\""

    if [ "$DRY_RUN" = true ]; then
        echo "=========================================="
        echo "DRY RUN: $benchmark_key ($job_name)"
        echo "=========================================="
        echo "$job_script"
        echo ""
    else
        echo -n "Submitting: $benchmark_key ($job_name)... "
        local job_id
        job_id=$(sbatch --parsable <<< "$job_script")
        SUBMITTED_JOB_IDS+=("$job_id")
        echo "Job ID: $job_id"
    fi
}

# =============================================================================
# Argument Parsing
# =============================================================================
BENCHMARKS_TO_RUN=()

while [[ $# -gt 0 ]]; do
    case $1 in
        -e|--email)
            EMAIL="$2"
            shift 2
            ;;
        -t|--time)
            TIME="$2"
            shift 2
            ;;
        -m|--mem)
            MEM="$2"
            shift 2
            ;;
        -c|--cpus)
            CPUS="$2"
            shift 2
            ;;
        -p|--partition)
            PARTITION="$2"
            shift 2
            ;;
        -g|--gpus)
            GPUS="$2"
            shift 2
            ;;
        -n|--nodes)
            NODES="$2"
            shift 2
            ;;
        --conda-env)
            CONDA_ENV="$2"
            shift 2
            ;;
        --models)
            MODELS="$2"
            shift 2
            ;;
        --output-base)
            OUTPUT_BASE="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --include-optional)
            INCLUDE_OPTIONAL=true
            shift
            ;;
        --skip-lora-benchmarks)
            SKIP_LORA_BENCHMARKS=true
            shift
            ;;
        -l|--list)
            list_benchmarks
            ;;
        -h|--help)
            usage
            ;;
        -*)
            error "Unknown option: $1"
            ;;
        *)
            # Positional argument = benchmark name or mode
            # Expand mode shortcuts
            expanded=$(expand_mode "$1")
            for bm in $expanded; do
                BENCHMARKS_TO_RUN+=("$bm")
            done
            shift
            ;;
    esac
done

# =============================================================================
# Validation
# =============================================================================
if [ -z "$EMAIL" ]; then
    error "Email is required. Use --email or -e option."
fi

# Validate specified benchmarks
for bm in "${BENCHMARKS_TO_RUN[@]}"; do
    if [ -z "${BENCHMARKS[$bm]}" ]; then
        error "Unknown benchmark: $bm. Use --list to see available benchmarks."
    fi
done

# If no benchmarks specified, run main benchmarks by default
if [ ${#BENCHMARKS_TO_RUN[@]} -eq 0 ]; then
    BENCHMARKS_TO_RUN=("${MAIN_BENCHMARKS[@]}")
    if [ "$INCLUDE_OPTIONAL" = true ]; then
        BENCHMARKS_TO_RUN+=("${OPTIONAL_BENCHMARKS[@]}")
    fi
fi

# Filter out LoRA-specific benchmarks if --skip-lora-benchmarks is set
# These benchmarks (lora_finetuning, lora_sweep) are useful for LoRA hyperparameter tuning
# but not for comparing efficient vs original implementations
if [ "$SKIP_LORA_BENCHMARKS" = true ]; then
    filtered_benchmarks=()
    for bm in "${BENCHMARKS_TO_RUN[@]}"; do
        if [ "$bm" != "lora_finetuning" ] && [ "$bm" != "lora_sweep" ]; then
            filtered_benchmarks+=("$bm")
        fi
    done
    BENCHMARKS_TO_RUN=("${filtered_benchmarks[@]}")
    echo "Note: Skipping LoRA-specific benchmarks (lora_finetuning, lora_sweep)"
fi

# Remove duplicates while preserving order
declare -A seen
unique_benchmarks=()
for bm in "${BENCHMARKS_TO_RUN[@]}"; do
    if [ -z "${seen[$bm]}" ]; then
        seen[$bm]=1
        unique_benchmarks+=("$bm")
    fi
done
BENCHMARKS_TO_RUN=("${unique_benchmarks[@]}")

# =============================================================================
# Main Execution
# =============================================================================
# Create log directory
mkdir -p "$LOG_DIR"

echo "========================================"
echo "Efficient DNA LM Benchmark Submission"
echo "========================================"
echo "Email:      $EMAIL"
echo "Time:       $TIME"
echo "Memory:     $MEM"
echo "CPUs:       $CPUS"
echo "Partition:  $PARTITION"
echo "GPUs:       $GPUS"
echo "Nodes:      $NODES"
echo "Conda env:  $CONDA_ENV"
echo "Models:     $MODELS"
echo "Output:     $OUTPUT_BASE"
echo "Benchmarks: ${BENCHMARKS_TO_RUN[*]}"
echo "Dry run:    $DRY_RUN"
echo ""
echo "Benchmark Modes:"
echo "  INFERENCE:  perplexity, throughput, quantization, quantization_embedding"
echo "  TRAINING:   memory_ablation, training_time, memory_progressive (DeepSpeed ON)"
echo "  FINETUNING: lora_finetuning, lora_sweep, efficiency_comparison"
echo "Optional:   lora_finetuning, lora_sweep, memory_progressive"
echo "========================================"
echo ""

# Submit jobs
submitted_count=0
for benchmark in "${BENCHMARKS_TO_RUN[@]}"; do
    submit_job "$benchmark"
    submitted_count=$((submitted_count + 1))
done

echo ""
echo "========================================"
if [ "$DRY_RUN" = true ]; then
    echo "Dry run complete. $submitted_count benchmark job(s) would be submitted."
else
    echo "Successfully submitted $submitted_count benchmark job(s)!"
    echo ""
    echo "Monitor jobs:      squeue -u \$USER"
    echo "Cancel all:        scancel -u \$USER"
    echo "View logs:         ls -la $LOG_DIR/"
    echo ""
    echo "To regenerate figures after benchmarks complete:"
    echo "  python scripts/regenerate_figures.py --results-dir $OUTPUT_BASE"
fi
echo "========================================"
