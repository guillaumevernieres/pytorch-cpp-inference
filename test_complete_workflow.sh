#!/bin/bash

# Complete test script to demonstrate the entire workflow

set -e

echo "PyTorch Python to C++ Inference - Complete Test"
echo "==============================================="

# Step 1: Train the model
echo "Step 1: Training the PyTorch model..."
python3 train_model.py

# Check if model was created
if [ ! -f "simple_model.pt" ]; then
    echo "❌ Error: Model file not created!"
    exit 1
fi

echo "✅ Model training completed!"

# Step 2: Download LibTorch if not present
LIBTORCH_DIR="libtorch"
if [ ! -d "$LIBTORCH_DIR" ]; then
    echo "Step 2: Downloading LibTorch..."

    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.0.1%2Bcpu.zip"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-macos-2.0.1.zip"
    else
        echo "❌ Unsupported OS for automatic LibTorch download"
        echo "Please download LibTorch manually from: https://pytorch.org/get-started/locally/"
        exit 1
    fi

    wget $LIBTORCH_URL -O libtorch.zip
    unzip -q libtorch.zip
    rm libtorch.zip
    echo "✅ LibTorch downloaded and extracted"
else
    echo "✅ LibTorch already present"
fi

# Step 3: Build C++ applications
echo "Step 3: Building C++ inference applications..."
mkdir -p build
cd build

cmake -DCMAKE_PREFIX_PATH=../libtorch ..
make

if [ ! -f "inference" ] || [ ! -f "advanced_inference" ]; then
    echo "❌ Error: C++ applications not built successfully!"
    exit 1
fi

echo "✅ C++ applications built successfully!"

# Step 4: Test C++ inference
echo ""
echo "Step 4: Testing C++ inference..."
echo "================================"

echo ""
echo "🚀 Running basic inference example:"
echo "-----------------------------------"
./inference

echo ""
echo "🚀 Running advanced inference example:"
echo "--------------------------------------"
./advanced_inference

echo ""
echo "🎉 Complete workflow test successful!"
echo ""
echo "Summary:"
echo "- ✅ Python model trained and exported to TorchScript"
echo "- ✅ LibTorch downloaded and configured"
echo "- ✅ C++ inference applications built"
echo "- ✅ Both basic and advanced inference tested"
echo ""
echo "Files created:"
echo "- simple_model.pt (TorchScript model)"
echo "- test_data.npy (test samples)"
echo "- test_labels.npy (ground truth)"
echo "- scaler_params.npz (normalization parameters)"
echo "- build/inference (basic C++ inference)"
echo "- build/advanced_inference (advanced C++ inference)"
