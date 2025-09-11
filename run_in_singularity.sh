#!/bin/bash

# Wrapper script to run the PyTorch C++ inference example inside a Singularity container
# This script should be run from outside the container

set -e

CONTAINER_PATH="/home/gvernier/containers/singularity/jcsda-gnu-openmpi-dev.sif"
STARTUP_SCRIPT="/home/gvernier/containers/start-singularity.sh"
PROJECT_DIR="$(pwd)"

echo "PyTorch C++ Inference - Singularity Container Launcher"
echo "======================================================"

# Check if container file exists
if [ ! -f "$CONTAINER_PATH" ]; then
    echo "❌ Error: Container file not found at: $CONTAINER_PATH"
    echo "Please update CONTAINER_PATH in this script to point to your container."
    exit 1
fi

# Check if startup script exists
if [ ! -f "$STARTUP_SCRIPT" ]; then
    echo "❌ Error: Startup script not found at: $STARTUP_SCRIPT"
    echo "Please update STARTUP_SCRIPT in this script to point to your startup script."
    exit 1
fi

echo "Container: $CONTAINER_PATH"
echo "Startup script: $STARTUP_SCRIPT"
echo "Project directory: $PROJECT_DIR"
echo ""

# Check if we have the required files
REQUIRED_FILES=("train_model.py" "inference.cpp" "advanced_inference.cpp" "CMakeLists.txt")
for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$file" ]; then
        echo "❌ Error: Required file not found: $file"
        echo "Please run this script from the project directory."
        exit 1
    fi
done

echo "✅ All required files found"
echo ""

# Create a temporary script to run inside the container
TEMP_SCRIPT=$(mktemp)
cat > "$TEMP_SCRIPT" << 'EOF'
#!/bin/bash
set -e

echo "Running inside Singularity container..."
echo "Container: $SINGULARITY_CONTAINER"
echo "Working directory: $(pwd)"
echo ""

# Source the startup script
if [ -f "/home/gvernier/containers/start-singularity.sh" ]; then
    echo "Sourcing startup script..."
    source /home/gvernier/containers/start-singularity.sh
fi

# Run the singularity workflow test
if [ -f "test_singularity_workflow.sh" ]; then
    echo "Executing Singularity workflow test..."
    chmod +x test_singularity_workflow.sh
    ./test_singularity_workflow.sh
else
    echo "❌ Error: test_singularity_workflow.sh not found"
    exit 1
fi
EOF

# Make the temporary script executable
chmod +x "$TEMP_SCRIPT"

# Launch the container and run the workflow
echo "Launching Singularity container and running workflow..."
echo "======================================================="
singularity exec -e \
    --bind "$PROJECT_DIR:$PROJECT_DIR" \
    --pwd "$PROJECT_DIR" \
    "$CONTAINER_PATH" \
    "$TEMP_SCRIPT"

# Clean up
rm "$TEMP_SCRIPT"

echo ""
echo "🎉 Container execution completed!"
echo ""
echo "To manually enter the container for development:"
echo "singularity shell -e $CONTAINER_PATH"
echo "source $STARTUP_SCRIPT"
echo "cd $PROJECT_DIR"
