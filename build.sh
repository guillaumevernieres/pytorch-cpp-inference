#!/bin/bash

# Script to set up the environment and build the C++ inference application

set -e

echo "Setting up PyTorch C++ Inference Example"
echo "========================================"

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Python3 is required but not found. Please install Python3."
    exit 1
fi

# Install Python dependencies
echo "Installing Python dependencies..."
pip3 install torch torchvision scikit-learn numpy

# Train the model
echo "Training the PyTorch model..."
python3 train_model.py

# Check if the model was created
if [ ! -f "simple_model.pt" ]; then
    echo "Error: Model file not created!"
    exit 1
fi

echo "Model training completed successfully!"

# Download and setup LibTorch if not present
LIBTORCH_DIR="libtorch"
if [ ! -d "$LIBTORCH_DIR" ]; then
    echo "Downloading LibTorch..."

    # Determine the appropriate LibTorch version based on system
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.0.1%2Bcpu.zip"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        LIBTORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-macos-2.0.1.zip"
    else
        echo "Unsupported OS. Please download LibTorch manually from https://pytorch.org/get-started/locally/"
        exit 1
    fi

    wget $LIBTORCH_URL -O libtorch.zip
    unzip libtorch.zip
    rm libtorch.zip
    echo "LibTorch downloaded and extracted"
fi

# Create build directory
mkdir -p build
cd build

# Configure with CMake
echo "Configuring with CMake..."
cmake -DCMAKE_PREFIX_PATH=../libtorch ..

# Build the application
echo "Building the C++ inference application..."
make

echo "Build completed successfully!"
echo ""
echo "To run the inference:"
echo "1. cd build"
echo "2. ./inference"
echo ""
echo "The trained model 'simple_model.pt' is ready for C++ inference!"
