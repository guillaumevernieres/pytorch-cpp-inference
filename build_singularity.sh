#!/bin/bash

# Singularity container setup and build script for PyTorch C++ Inference Example
# This script is designed to run inside the Singularity container

set -e

echo "PyTorch C++ Inference Example - Singularity Container Version"
echo "============================================================"

# Check if we're running inside Singularity
if [ -z "$SINGULARITY_CONTAINER" ]; then
    echo "Warning: This script is designed to run inside a Singularity container."
    echo "Please start the container first:"
    echo "  singularity shell -e /home/gvernier/containers/singularity/jcsda-gnu-openmpi-dev.sif"
    echo "  source /home/gvernier/containers/start-singularity.sh"
    echo ""
fi

# Check if Python and PyTorch are available
echo "Checking container environment..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Error: Python3 not found in container!"
    exit 1
fi

# Check if PyTorch is available in the container
python3 -c "import torch; print(f'✅ PyTorch version: {torch.__version__}')" || {
    echo "❌ Error: PyTorch not available in container!"
    exit 1
}

# Check if scikit-learn is available, install if needed
python3 -c "import sklearn" 2>/dev/null || {
    echo "Installing scikit-learn (not in container)..."
    pip3 install --user scikit-learn
}

# Train the model using the container's PyTorch
echo "Training the PyTorch model using container environment..."
python3 train_model.py

# Check if the model was created
if [ ! -f "simple_model.pt" ]; then
    echo "❌ Error: Model file not created!"
    exit 1
fi

echo "✅ Model training completed successfully!"

# Find LibTorch in the container
echo "Looking for LibTorch in container..."

# Common paths where LibTorch might be installed in the container
POTENTIAL_LIBTORCH_PATHS=(
    "/usr/local/libtorch"
    "/opt/libtorch"
    "/usr/lib/libtorch"
    "/usr/local/lib/python*/site-packages/torch"
    "$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)' 2>/dev/null)"
)

LIBTORCH_PATH=""
for path in "${POTENTIAL_LIBTORCH_PATHS[@]}"; do
    if [ -d "$path" ] && [ -f "$path/share/cmake/Torch/TorchConfig.cmake" ]; then
        LIBTORCH_PATH="$path"
        echo "✅ Found LibTorch at: $LIBTORCH_PATH"
        break
    fi
done

# If not found in standard locations, try to use PyTorch's cmake prefix path
if [ -z "$LIBTORCH_PATH" ]; then
    TORCH_CMAKE_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)" 2>/dev/null || echo "")
    if [ -n "$TORCH_CMAKE_PATH" ] && [ -d "$TORCH_CMAKE_PATH" ]; then
        LIBTORCH_PATH="$TORCH_CMAKE_PATH"
        echo "✅ Using PyTorch's cmake prefix path: $LIBTORCH_PATH"
    fi
fi

# If still not found, download LibTorch
if [ -z "$LIBTORCH_PATH" ] || [ ! -d "$LIBTORCH_PATH" ]; then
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

# Create build directory
mkdir -p build
cd build

# Configure with CMake using the found LibTorch path
echo "Configuring with CMake using LibTorch at: $LIBTORCH_PATH"
cmake -DCMAKE_PREFIX_PATH="$LIBTORCH_PATH" ..

# Build the application
echo "Building the C++ inference applications..."
make

echo "✅ Build completed successfully!"
echo ""
echo "To run the inference applications:"
echo "1. cd build"
echo "2. ./inference"
echo "3. ./advanced_inference"
echo ""
echo "The trained model 'simple_model.pt' is ready for C++ inference!"
