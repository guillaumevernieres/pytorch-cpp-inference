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

# Step 1: Check/Install PyTorch availability
echo "Step 1: Checking PyTorch in container..."
python3 -c "import torch" 2>/dev/null && PYTORCH_AVAILABLE=true || PYTORCH_AVAILABLE=false

if [ "$PYTORCH_AVAILABLE" = true ]; then
    python3 -c "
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
    echo "⚠️  PyTorch not found in container, attempting to install..."

    # Check if pip is available
    if command -v pip3 &> /dev/null; then
        echo "Installing PyTorch using pip3..."
        pip3 install --user torch torchvision
    elif python3 -m pip --version &> /dev/null; then
        echo "Installing PyTorch using python3 -m pip..."
        python3 -m pip install --user torch torchvision
    elif python3 -c "import ensurepip" 2>/dev/null; then
        echo "Installing pip and PyTorch..."
        python3 -m ensurepip --user
        python3 -m pip install --user torch torchvision
    else
        echo "❌ Error: Cannot install PyTorch - no pip available!"
        echo "This container does not have PyTorch pre-installed and pip is not available."
        echo "Please use a container with PyTorch pre-installed or pip available."
        exit 1
    fi

    # Verify installation
    python3 -c "import torch; print(f'✅ PyTorch {torch.__version__} installed successfully')" || {
        echo "❌ Error: PyTorch installation failed!"
        exit 1
    }
fi

# Step 2: Install additional dependencies if needed
echo ""
echo "Step 2: Checking additional dependencies..."
python3 -c "import sklearn" 2>/dev/null && echo "✅ scikit-learn available" || {
    echo "Installing scikit-learn..."
    pip3 install --user scikit-learn
}

python3 -c "import numpy" 2>/dev/null && echo "✅ numpy available" || {
    echo "Installing numpy..."
    pip3 install --user numpy
}

# Step 3: Train the model
echo ""
echo "Step 3: Training the PyTorch model..."
python3 train_model.py

# Check if model was created
if [ ! -f "simple_model.pt" ]; then
    echo "❌ Error: Model file not created!"
    exit 1
fi

echo "✅ Model training completed!"

# Step 4: Find LibTorch in the container
echo ""
echo "Step 4: Locating LibTorch in container..."

# Try to use PyTorch's cmake prefix path first
LIBTORCH_PATH=""
TORCH_CMAKE_PATH=$(python3 -c "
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

# If not found, check common container paths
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

# Step 5: Build C++ applications
echo ""
echo "Step 5: Building C++ inference applications..."
mkdir -p build
cd build

echo "Using LibTorch path: $LIBTORCH_PATH"
cmake -DCMAKE_PREFIX_PATH="$LIBTORCH_PATH" ..
make

if [ ! -f "inference" ] || [ ! -f "advanced_inference" ]; then
    echo "❌ Error: C++ applications not built successfully!"
    exit 1
fi

echo "✅ C++ applications built successfully!"

# Step 6: Test C++ inference
echo ""
echo "Step 6: Testing C++ inference in container..."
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
echo "🎉 Complete Singularity workflow test successful!"
echo ""
echo "Summary:"
echo "- ✅ Singularity container environment verified"
echo "- ✅ PyTorch available in container: $(python3 -c 'import torch; print(torch.__version__)')"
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
