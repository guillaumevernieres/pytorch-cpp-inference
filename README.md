# PyTorch Python to C++ Inference Example

This project demonstrates how to train a simple neural network in Python using PyTorch and then use it for inference in a C++ application.

## Project Structure

- `train_model.py` - Python script that trains a simple neural network and exports it to TorchScript
- `inference.cpp` - C++ application that loads the trained model and performs inference
- `advanced_inference.cpp` - Advanced C++ application with batch processing support
- `CMakeLists.txt` - CMake configuration for building the C++ application
- `build.sh` - Automated build script for native environments
- `build_singularity.sh` - Build script optimized for Singularity containers
- `test_singularity_workflow.sh` - Complete workflow test for Singularity environments
- `run_in_singularity.sh` - Wrapper script to execute everything in a container
- `requirements.txt` - Python dependencies

## Model Description

The example uses a simple 2-layer neural network for binary classification:
- Input: 4 features
- Hidden layer: 10 neurons with ReLU activation
- Output: 2 classes (binary classification)

The model is trained on synthetic data generated using scikit-learn's `make_classification` function.

## Quick Start

### Option 1: Singularity Container (Recommended for HPC environments)

If you have access to a Singularity container with pre-built PyTorch:

**Automated container execution:**
```bash
./run_in_singularity.sh
```

**Manual container execution:**
```bash
# Start the container
singularity shell -e /home/gvernier/containers/singularity/jcsda-gnu-openmpi-dev.sif
source /home/gvernier/containers/start-singularity.sh

# Run the workflow
./test_singularity_workflow.sh
```

### Option 2: Automated Setup (Native Linux/macOS)

Run the automated build script:

```bash
./build.sh
```

This script will:
1. Install Python dependencies
2. Train the model and export it to TorchScript
3. Download LibTorch
4. Build the C++ inference application

### Option 3: Manual Setup

1. **Install Python dependencies:**
   ```bash
   pip3 install torch torchvision scikit-learn numpy
   ```

2. **Train the model:**
   ```bash
   python3 train_model.py
   ```

3. **Download LibTorch:**
   Download the appropriate LibTorch version from [PyTorch website](https://pytorch.org/get-started/locally/) and extract it to a `libtorch` directory.

4. **Build the C++ application:**
   ```bash
   mkdir build
   cd build
   cmake -DCMAKE_PREFIX_PATH=../libtorch ..
   make
   ```

## Running the Example

### Singularity Container Environment

1. **Using the automated wrapper script:**
   ```bash
   ./run_in_singularity.sh
   ```

2. **Manual container execution:**
   ```bash
   # Enter container
   singularity shell -e /home/gvernier/containers/singularity/jcsda-gnu-openmpi-dev.sif
   source /home/gvernier/containers/start-singularity.sh

   # Run workflow
   ./test_singularity_workflow.sh
   ```

### Native Environment

1. **Train the model (if not done already):**
   ```bash
   python3 train_model.py
   ```

2. **Run C++ inference:**
   ```bash
   cd build
   ./inference
   ./advanced_inference
   ```

## Files Generated

After training, the following files are created:
- `simple_model.pt` - The exported TorchScript model
- `test_data.npy` - Sample test data for validation
- `test_labels.npy` - Ground truth labels for test data
- `scaler_params.npz` - Normalization parameters from training

## Key Features

### Python Training (`train_model.py`)
- Creates synthetic classification dataset
- Trains a simple neural network
- Exports model using TorchScript tracing
- Saves test data and normalization parameters

### C++ Inference (`inference.cpp`)
- Loads TorchScript model
- Handles input normalization
- Performs inference with single samples
- Supports both class prediction and probability output

### Build System
- CMake configuration for cross-platform building
- Automatic LibTorch detection and linking
- Compatible with Linux and macOS

## Extending the Example

This example can be extended in several ways:

1. **Different Model Architectures**: Replace the simple neural network with CNNs, RNNs, or other architectures
2. **Real Data**: Use actual datasets instead of synthetic data
3. **Batch Processing**: Modify C++ code to handle batch inference
4. **GPU Support**: Add CUDA support for GPU inference
5. **Model Quantization**: Add INT8 quantization for optimized inference

## Requirements

### Python
- Python 3.7+
- PyTorch 1.9+
- scikit-learn
- numpy

### C++
- CMake 3.12+
- C++14 compatible compiler (GCC 5+, Clang 3.4+, MSVC 2017+)
- LibTorch (downloaded automatically by build script)

## Troubleshooting

### Common Issues

1. **LibTorch not found**: Ensure LibTorch is in the correct path and CMAKE_PREFIX_PATH is set properly
2. **Model loading errors**: Verify that the model file `simple_model.pt` exists and was created successfully
3. **Linking errors**: Make sure you have the correct LibTorch version for your system

### Platform-Specific Notes

- **Linux**: Uses CPU-only LibTorch with C++11 ABI
- **macOS**: Uses CPU-only LibTorch for macOS
- **Windows**: Additional DLL copying may be required (handled in CMakeLists.txt)

## Performance Considerations

This example is designed for simplicity and educational purposes. For production use, consider:

- Using GPU acceleration with CUDA
- Implementing model quantization
- Adding batch processing for multiple samples
- Optimizing memory usage
- Using TorchScript optimization passes

## Singularity Container Support

This project includes full support for Singularity containers, which is common in HPC environments. The Singularity workflow:

### Container Requirements
- Singularity container with pre-built PyTorch
- Container path: `/home/gvernier/containers/singularity/jcsda-gnu-openmpi-dev.sif`
- Startup script: `/home/gvernier/containers/start-singularity.sh`

### Key Features for Singularity
- **Automatic LibTorch Detection**: Finds LibTorch installed in the container
- **Container Environment Validation**: Checks PyTorch availability and version
- **Fallback Downloads**: Downloads LibTorch if not found in container
- **Dependency Management**: Installs missing Python packages (scikit-learn, numpy)

### Singularity Scripts
- `run_in_singularity.sh` - Wrapper to execute everything from outside the container
- `test_singularity_workflow.sh` - Complete workflow test inside the container
- `build_singularity.sh` - Container-optimized build script

### Container Detection
The scripts automatically detect if running inside a Singularity container using the `$SINGULARITY_CONTAINER` environment variable and provide appropriate guidance.
