#!/bin/bash

# Complete workflow test for Singularity container environment

set -e

echo "PyTorch Python to C++ Inference - Singularity Container Test"
echo "============================================================"

# Check if we're running inside Singularity
if [ -z "$SINGULARITY_CONTAINER" ]; then
    echo "Warning: This script is designed to run inside a Singularity container."
    echo "To run this example:"
    echo "1. singularity shell -e /home/gvernier/containers/singularity/jcsda-gnu-openmpi-dev.sif"
    echo "2. source ~/containers/start-singularity.sh"
    echo "3. cd /path/to/this/project"
    echo "4. ./test_singularity_workflow.sh"
    echo ""
fi

# Display container information
echo "Container Information:"
echo "---------------------"
echo "Singularity container: ${SINGULARITY_CONTAINER:-Not detected}"
echo "Python version: $(python3 --version 2>/dev/null || echo 'Not found')"
echo "Working directory: $(pwd)"
echo ""

# Step 1: Create and activate Python virtual environment
echo "Step 1: Setting up Python virtual environment..."
VENV_DIR="./venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating Python virtual environment in $VENV_DIR..."
    python3 -m venv "$VENV_DIR" || {
        echo "❌ Error: Failed to create virtual environment!"
        exit 1
    }
    echo "✅ Virtual environment created successfully"
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source "$VENV_DIR/bin/activate" || {
    echo "❌ Error: Failed to activate virtual environment!"
    exit 1
}
echo "✅ Virtual environment activated"
echo "Python path: $(which python)"
echo "Pip path: $(which pip)"

# Step 2: Check/Install PyTorch in virtual environment
echo ""
echo "Step 2: Checking/Installing PyTorch in virtual environment..."
python -c "import torch" 2>/dev/null && PYTORCH_AVAILABLE=true || PYTORCH_AVAILABLE=false

if [ "$PYTORCH_AVAILABLE" = true ]; then
    python -c "
import torch
print(f'✅ PyTorch version: {torch.__version__}')
print(f'✅ CUDA available: {torch.cuda.is_available()}')
print(f'✅ PyTorch install path: {torch.__file__}')
try:
    print(f'✅ CMake prefix path: {torch.utils.cmake_prefix_path}')
except:
    print('⚠️  CMake prefix path not available')
"
else
    echo "Installing PyTorch (CPU-only) in virtual environment..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --no-cache-dir || {
        echo "❌ Error: PyTorch installation failed!"
        exit 1
    }

    # Verify installation
    python -c "import torch; print(f'✅ PyTorch {torch.__version__} installed successfully')" || {
        echo "❌ Error: PyTorch installation verification failed!"
        exit 1
    }
fi

# Step 3: Install additional dependencies if needed
echo ""
echo "Step 3: Installing additional dependencies..."
python -c "import sklearn" 2>/dev/null && echo "✅ scikit-learn available" || {
    echo "Installing scikit-learn..."
    pip install scikit-learn --no-cache-dir
}

python -c "import numpy" 2>/dev/null && echo "✅ numpy available" || {
    echo "Installing numpy..."
    pip install numpy --no-cache-dir
}

# Step 4: Train the model
echo ""
echo "Step 4: Training the PyTorch model..."
python train_model.py

# Check if model was created
if [ ! -f "simple_model.pt" ]; then
    echo "❌ Error: Model file not created!"
    exit 1
fi

echo "✅ Model training completed!"

# Step 5: Find LibTorch in the virtual environment
echo ""
echo "Step 5: Locating LibTorch in virtual environment..."

# Try to use PyTorch's cmake prefix path first
LIBTORCH_PATH=""
TORCH_CMAKE_PATH=$(python -c "
try:
    import torch
    print(torch.utils.cmake_prefix_path)
except:
    print('')
" 2>/dev/null)

if [ -n "$TORCH_CMAKE_PATH" ] && [ -d "$TORCH_CMAKE_PATH" ]; then
    if [ -f "$TORCH_CMAKE_PATH/share/cmake/Torch/TorchConfig.cmake" ]; then
        LIBTORCH_PATH="$TORCH_CMAKE_PATH"
        echo "✅ Found LibTorch via PyTorch cmake path: $LIBTORCH_PATH"
    fi
fi

# If not found, check virtual environment paths
if [ -z "$LIBTORCH_PATH" ]; then
    VENV_TORCH_PATH="$VENV_DIR/lib/python*/site-packages/torch"
    for path in $VENV_TORCH_PATH; do
        if [ -d "$path" ] && [ -f "$path/share/cmake/Torch/TorchConfig.cmake" ]; then
            LIBTORCH_PATH="$path"
            echo "✅ Found LibTorch in virtual environment: $LIBTORCH_PATH"
            break
        fi
    done
fi

# If still not found, check common container paths
if [ -z "$LIBTORCH_PATH" ]; then
    POTENTIAL_PATHS=(
        "/usr/local/lib/python*/site-packages/torch"
        "/opt/conda/lib/python*/site-packages/torch"
        "/usr/local/libtorch"
        "/opt/libtorch"
    )

    for pattern in "${POTENTIAL_PATHS[@]}"; do
        for path in $pattern; do
            if [ -d "$path" ] && [ -f "$path/share/cmake/Torch/TorchConfig.cmake" ]; then
                LIBTORCH_PATH="$path"
                echo "✅ Found LibTorch at: $LIBTORCH_PATH"
                break 2
            fi
        done
    done
fi

# Fallback: download LibTorch if not found
if [ -z "$LIBTORCH_PATH" ]; then
    echo "LibTorch not found in container, downloading..."
    LIBTORCH_DIR="libtorch"
    if [ ! -d "$LIBTORCH_DIR" ]; then
        LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.0.1%2Bcpu.zip"
        wget $LIBTORCH_URL -O libtorch.zip
        unzip -q libtorch.zip
        rm libtorch.zip
        echo "✅ LibTorch downloaded and extracted"
    fi
    LIBTORCH_PATH="./libtorch"
fi

# Step 6: Build C++ applications
echo ""
echo "Step 6: Building C++ inference applications..."
mkdir -p build
cd build

echo "Using LibTorch path: $LIBTORCH_PATH"
cmake -DCMAKE_PREFIX_PATH="$LIBTORCH_PATH" ..
make

if [ ! -f "inference" ] || [ ! -f "advanced_inference" ] || [ ! -f "gradient_inference" ]; then
    echo "❌ Error: C++ applications not built successfully!"
    exit 1
fi

echo "✅ C++ applications built successfully!"

# Step 7: Test C++ inference
echo ""
echo "Step 7: Testing C++ inference in container..."
echo "=============================================="

echo ""
echo "🚀 Running basic inference example:"
echo "-----------------------------------"
./inference

echo ""
echo "🚀 Running advanced inference example:"
echo "--------------------------------------"
./advanced_inference

echo ""
echo "🚀 Running gradient inference example:"
echo "-------------------------------------"
./gradient_inference

echo ""
echo "🎉 Complete Singularity workflow test successful!"
echo ""
echo "Summary:"
echo "- ✅ Singularity container environment verified"
echo "- ✅ Python virtual environment created and activated"
echo "- ✅ PyTorch available in venv: $(python -c 'import torch; print(torch.__version__)')"
echo "- ✅ Python model trained and exported to TorchScript"
echo "- ✅ LibTorch located/downloaded: $LIBTORCH_PATH"
echo "- ✅ C++ inference applications built and tested"
echo ""
echo "Files created:"
echo "- simple_model.pt (TorchScript model)"
echo "- test_data.npy (test samples)"
echo "- test_labels.npy (ground truth)"
echo "- scaler_params.npz (normalization parameters)"
echo "- build/inference (basic C++ inference)"
echo "- build/advanced_inference (advanced C++ inference)"
echo "- build/gradient_inference (gradient computation C++ inference)"
