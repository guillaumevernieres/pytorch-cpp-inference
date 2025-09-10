# Singularity Container Configuration

This file documents the container setup for the PyTorch C++ inference example.

## Container Information

- **Container Path**: `/home/gvernier/containers/singularity/jcsda-gnu-openmpi-dev.sif`
- **Startup Script**: `~/containers/start-singularity.sh`

✅ **Status**: Successfully tested and working!

## Modifying Container Paths

If your container or startup script are in different locations, update the following files:

### 1. Update `run_in_singularity.sh`
```bash
# Change these lines near the top of the file:
CONTAINER_PATH="/your/path/to/container.sif"
STARTUP_SCRIPT="/your/path/to/startup-script.sh"
```

### 2. Update `test_singularity_workflow.sh`
```bash
# Change this line in the startup script source section:
source ~/containers/start-singularity.sh
```

## Container Requirements

The container should have:
- Python 3.7+
- PyTorch (any recent version)
- C++ compiler (GCC 5+ or Clang 3.4+)
- CMake 3.12+
- wget and unzip utilities

Optional but recommended:
- Pre-installed LibTorch C++ libraries
- scikit-learn and numpy

## Typical Container Usage

```bash
# Start container interactively
singularity shell -e /path/to/container.sif

# Source environment setup
source /path/to/startup-script.sh

# Navigate to project
cd /path/to/pytorch-test

# Run the workflow
./test_singularity_workflow.sh
```

## Troubleshooting

### LibTorch Not Found
If LibTorch isn't found in the container, the scripts will automatically download it. This is normal and expected for many containers.

### Permission Issues
If you get permission errors, ensure:
- The project directory is accessible from inside the container
- You have write permissions in the project directory
- The container allows network access for downloading LibTorch

### Python Package Issues
The scripts will try to install missing Python packages (scikit-learn, numpy) using `pip3 install --user`. If this fails, you may need to:
- Install packages in the container definition
- Use a container with these packages pre-installed
- Mount a Python environment from the host

## Testing the Container

To test if your container has the required components:

```bash
singularity exec container.sif python3 -c "import torch; print(f'PyTorch {torch.__version__} available')"
singularity exec container.sif gcc --version
singularity exec container.sif cmake --version
```

## Test Results

✅ **Successfully Tested** (September 10, 2025)

The complete workflow has been tested successfully in the Singularity container:

### Environment Details
- **Container**: jcsda-gnu-openmpi-dev.sif
- **Python**: 3.9.20
- **PyTorch**: 2.3.0
- **LibTorch**: Downloaded automatically (2.0.1 CPU)
- **Compiler**: GCC 11.4.0
- **CMake**: Available

### Test Results
- ✅ Container initialization and startup script
- ✅ PyTorch availability and CMake prefix path detection
- ✅ Python model training (accuracy: 94%)
- ✅ TorchScript model export
- ✅ LibTorch download and CMake configuration
- ✅ C++ compilation and linking
- ✅ Basic inference (single samples)
- ✅ Advanced inference (batch processing)

### Performance
- Model training: ~30 seconds
- LibTorch download: ~7 seconds (173MB)
- C++ compilation: ~15 seconds
- Inference: <1ms per sample
