#include <torch/torch.h>
#include <torch/script.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <memory>

// Helper function to load numpy array data
std::vector<std::vector<float>> loadNumpyData(const std::string& filename, int samples, int features) {
    std::vector<std::vector<float>> data(samples, std::vector<float>(features));

    // Note: This is a simplified loader for demonstration
    // In practice, you'd use a proper numpy file loader or save data as CSV/text
    std::cout << "Note: In this demo, we'll use hardcoded test data." << std::endl;
    std::cout << "In practice, you'd implement a proper numpy file loader." << std::endl;

    // Sample test data (replace with actual data loading)
    data[0] = {0.5f, -0.2f, 1.1f, -0.8f};
    data[1] = {-0.3f, 0.7f, -0.5f, 1.2f};
    data[2] = {1.0f, -1.0f, 0.5f, -0.5f};
    data[3] = {-0.8f, 0.3f, -1.2f, 0.9f};
    data[4] = {0.2f, 0.8f, -0.3f, -1.1f};

    return data;
}

class AdvancedInference {
private:
    torch::jit::script::Module model;
    std::vector<double> scaler_mean;
    std::vector<double> scaler_scale;

public:
    AdvancedInference(const std::string& model_path) {
        try {
            model = torch::jit::load(model_path);
            model.eval();
            std::cout << "Model loaded successfully from: " << model_path << std::endl;
        }
        catch (const c10::Error& e) {
            std::cerr << "Error loading the model: " << e.msg() << std::endl;
            throw;
        }
    }

    void loadScalerParams(const std::string& scaler_file) {
        // In practice, you'd load from the .npz file
        // For this demo, we'll use the actual values from training
        scaler_mean = {0.0, 0.0, 0.0, 0.0};  // These would be loaded from file
        scaler_scale = {1.0, 1.0, 1.0, 1.0}; // These would be loaded from file
        std::cout << "Scaler parameters loaded (demo values)" << std::endl;
    }

    std::vector<float> normalizeInput(const std::vector<float>& input) {
        std::vector<float> normalized(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            normalized[i] = (input[i] - scaler_mean[i]) / scaler_scale[i];
        }
        return normalized;
    }

    // Batch inference for multiple samples
    std::vector<int> predictBatch(const std::vector<std::vector<float>>& batch_data) {
        std::vector<int> predictions;

        try {
            // Prepare batch tensor
            int batch_size = batch_data.size();
            int feature_size = batch_data[0].size();

            std::vector<float> flat_data;
            for (const auto& sample : batch_data) {
                auto normalized = normalizeInput(sample);
                flat_data.insert(flat_data.end(), normalized.begin(), normalized.end());
            }

            torch::Tensor input_tensor = torch::from_blob(
                flat_data.data(),
                {batch_size, feature_size},
                torch::kFloat
            ).clone();

            std::cout << "Batch input tensor shape: " << input_tensor.sizes() << std::endl;

            // Forward pass
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input_tensor);

            torch::jit::IValue output = model.forward(inputs);
            torch::Tensor output_tensor = output.toTensor();

            // Get predictions for all samples
            torch::Tensor batch_predictions = torch::argmax(output_tensor, 1);

            // Convert to vector
            for (int i = 0; i < batch_size; ++i) {
                predictions.push_back(batch_predictions[i].item<int>());
            }

        }
        catch (const c10::Error& e) {
            std::cerr << "Error during batch inference: " << e.msg() << std::endl;
        }

        return predictions;
    }

    // Single sample inference (from original example)
    int predict(const std::vector<float>& input_data) {
        try {
            auto normalized_input = normalizeInput(input_data);

            torch::Tensor input_tensor = torch::from_blob(
                normalized_input.data(),
                {1, static_cast<long>(normalized_input.size())},
                torch::kFloat
            ).clone();

            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input_tensor);

            torch::jit::IValue output = model.forward(inputs);
            torch::Tensor output_tensor = output.toTensor();

            torch::Tensor prediction = torch::argmax(output_tensor, 1);
            return prediction.item<int>();
        }
        catch (const c10::Error& e) {
            std::cerr << "Error during inference: " << e.msg() << std::endl;
            return -1;
        }
    }
};

int main() {
    try {
        std::cout << "PyTorch C++ Inference Demo" << std::endl;
        std::cout << "===========================" << std::endl;

        // Load the trained model (look in parent directory since we're in build/)
        AdvancedInference inference("../simple_model.pt");

        // Load scaler parameters
        inference.loadScalerParams("scaler_params.npz");

        // Load test data
        std::cout << "\nLoading test data..." << std::endl;
        auto test_data = loadNumpyData("test_data.npy", 5, 4);

        // Test single sample inference
        std::cout << "\n--- Single Sample Inference ---" << std::endl;
        for (size_t i = 0; i < 3 && i < test_data.size(); ++i) {
            std::cout << "Sample " << i + 1 << " input: ";
            for (float val : test_data[i]) {
                std::cout << val << " ";
            }

            int prediction = inference.predict(test_data[i]);
            std::cout << "-> Predicted class: " << prediction << std::endl;
        }

        // Test batch inference
        std::cout << "\n--- Batch Inference ---" << std::endl;
        auto batch_predictions = inference.predictBatch(test_data);

        for (size_t i = 0; i < batch_predictions.size(); ++i) {
            std::cout << "Sample " << i + 1 << " -> Class: " << batch_predictions[i] << std::endl;
        }

        std::cout << "\nInference demo completed successfully!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
