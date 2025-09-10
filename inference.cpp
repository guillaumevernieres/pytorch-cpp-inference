#include <torch/torch.h>
#include <torch/script.h>
#include <iostream>
#include <vector>
#include <memory>

class SimpleInference {
private:
    torch::jit::script::Module model;
    std::vector<double> scaler_mean;
    std::vector<double> scaler_scale;

public:
    // Constructor to load the model
    SimpleInference(const std::string& model_path) {
        try {
            // Load the model
            model = torch::jit::load(model_path);
            model.eval();
            std::cout << "Model loaded successfully from: " << model_path << std::endl;
        }
        catch (const c10::Error& e) {
            std::cerr << "Error loading the model: " << e.msg() << std::endl;
            throw;
        }
    }

    // Set scaler parameters (mean and scale from sklearn StandardScaler)
    void setScalerParams(const std::vector<double>& mean, const std::vector<double>& scale) {
        scaler_mean = mean;
        scaler_scale = scale;
        std::cout << "Scaler parameters set" << std::endl;
    }

    // Normalize input data using stored scaler parameters
    std::vector<float> normalizeInput(const std::vector<float>& input) {
        std::vector<float> normalized(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            normalized[i] = (input[i] - scaler_mean[i]) / scaler_scale[i];
        }
        return normalized;
    }

    // Perform inference
    int predict(const std::vector<float>& input_data) {
        try {
            // Normalize the input
            auto normalized_input = normalizeInput(input_data);

            // Convert input to tensor
            torch::Tensor input_tensor = torch::from_blob(
                normalized_input.data(),
                {1, static_cast<long>(normalized_input.size())},
                torch::kFloat
            ).clone();

            std::cout << "Input tensor shape: " << input_tensor.sizes() << std::endl;

            // Create inputs vector for the model
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input_tensor);

            // Forward pass
            torch::jit::IValue output = model.forward(inputs);
            torch::Tensor output_tensor = output.toTensor();

            std::cout << "Output tensor: " << output_tensor << std::endl;

            // Get the predicted class (argmax)
            torch::Tensor prediction = torch::argmax(output_tensor, 1);
            int predicted_class = prediction.item<int>();

            return predicted_class;
        }
        catch (const c10::Error& e) {
            std::cerr << "Error during inference: " << e.msg() << std::endl;
            return -1;
        }
    }

    // Get prediction probabilities
    std::vector<float> predictProba(const std::vector<float>& input_data) {
        try {
            // Normalize the input
            auto normalized_input = normalizeInput(input_data);

            // Convert input to tensor
            torch::Tensor input_tensor = torch::from_blob(
                normalized_input.data(),
                {1, static_cast<long>(normalized_input.size())},
                torch::kFloat
            ).clone();

            // Create inputs vector for the model
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input_tensor);

            // Forward pass
            torch::jit::IValue output = model.forward(inputs);
            torch::Tensor output_tensor = output.toTensor();

            // Apply softmax to get probabilities
            torch::Tensor probabilities = torch::softmax(output_tensor, 1);

            // Convert to vector
            std::vector<float> result;
            for (int i = 0; i < probabilities.size(1); ++i) {
                result.push_back(probabilities[0][i].item<float>());
            }

            return result;
        }
        catch (const c10::Error& e) {
            std::cerr << "Error during probability prediction: " << e.msg() << std::endl;
            return {};
        }
    }
};

int main() {
    try {
        // Load the trained model (look in parent directory since we're in build/)
        SimpleInference inference("../simple_model.pt");

        // Set scaler parameters (these should match the ones from training)
        // In a real application, you'd load these from a file
        std::vector<double> mean = {0.0, 0.0, 0.0, 0.0};  // Will be loaded from file
        std::vector<double> scale = {1.0, 1.0, 1.0, 1.0}; // Will be loaded from file

        // Note: In practice, you'd load these from the scaler_params.npz file
        // For simplicity, we'll use dummy values here and show how to load them

        inference.setScalerParams(mean, scale);

        // Example input data (4 features)
        std::vector<float> sample_input = {0.5f, -0.2f, 1.1f, -0.8f};

        std::cout << "Input data: ";
        for (float val : sample_input) {
            std::cout << val << " ";
        }
        std::cout << std::endl;

        // Make prediction
        int prediction = inference.predict(sample_input);
        std::cout << "Predicted class: " << prediction << std::endl;

        // Get prediction probabilities
        std::vector<float> probabilities = inference.predictProba(sample_input);
        std::cout << "Class probabilities: ";
        for (size_t i = 0; i < probabilities.size(); ++i) {
            std::cout << "Class " << i << ": " << probabilities[i] << " ";
        }
        std::cout << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
