import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Simple neural network for binary classification
class SimpleNet(nn.Module):
    def __init__(self, input_size=4, hidden_size=10, output_size=2):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def create_sample_data():
    """Create sample dataset for training"""
    X, y = make_classification(
        n_samples=1000,
        n_features=4,
        n_classes=2,
        n_redundant=0,
        n_informative=4,
        random_state=42
    )

    # Normalize the data
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, y, scaler

def train_model():
    """Train the model and save it"""
    print("Creating dataset...")
    X, y, scaler = create_sample_data()

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)

    # Create model
    model = SimpleNet(input_size=4, hidden_size=10, output_size=2)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Training loop
    print("Training model...")
    epochs = 100
    for epoch in range(epochs):
        # Forward pass
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

    # Test the model
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        _, predicted = torch.max(test_outputs.data, 1)
        accuracy = (predicted == y_test_tensor).sum().item() / len(y_test_tensor)
        print(f'Test Accuracy: {accuracy:.4f}')

    # Save the trained model for C++ inference
    print("Saving model...")

    # Convert model to TorchScript using tracing
    model.eval()
    example_input = torch.randn(1, 4)  # Batch size 1, 4 features
    traced_model = torch.jit.trace(model, example_input)

    # Save the traced model
    traced_model.save('simple_model.pt')
    print("Model saved as 'simple_model.pt'")

    # Save some test data and scaler parameters for C++ testing
    np.save('test_data.npy', X_test[:5])  # Save first 5 test samples
    np.save('test_labels.npy', y_test[:5])

    # Save scaler parameters (mean and std)
    scaler_params = {
        'mean': scaler.mean_,
        'scale': scaler.scale_
    }
    np.savez('scaler_params.npz', **scaler_params)

    print("Test data and scaler parameters saved")
    print(f"Sample test input shape: {X_test[:1].shape}")
    print(f"Sample test input: {X_test[0]}")
    print(f"Sample test label: {y_test[0]}")

    # Test the traced model with Python to verify it works
    with torch.no_grad():
        python_output = traced_model(torch.FloatTensor(X_test[:1]))
        _, python_pred = torch.max(python_output, 1)
        print(f"Python inference result: {python_pred.item()}")

if __name__ == "__main__":
    train_model()
