#include <torch/torch.h>
#include <torch/script.h>
#include <iostream>
#include <vector>
#include <memory>
#include <iomanip>
#include <algorithm>

class GradientInference {
private:
    torch::jit::script::Module model;
    std::vector<double> scaler_mean;
    std::vector<double> scaler_scale;

public:
    // Constructor to load the model
    GradientInference(const std::string& model_path) {
        try {
            // Load the model
            model = torch::jit::load(model_path);
            model.train(); // Important: set to train mode for gradient computation
            std::cout << "Model loaded successfully from: " << model_path << std::endl;
        }
        catch (const c10::Error& e) {
            std::cerr << "Error loading the model: " << e.msg() << std::endl;
            throw;
        }
    }

    // Set scaler parameters
    void setScalerParams(const std::vector<double>& mean, const std::vector<double>& scale) {
        scaler_mean = mean;
        scaler_scale = scale;
        std::cout << "Scaler parameters set" << std::endl;
    }

    // Normalize input data
    std::vector<float> normalizeInput(const std::vector<float>& input) {
        std::vector<float> normalized(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            normalized[i] = (input[i] - scaler_mean[i]) / scaler_scale[i];
        }
        return normalized;
    }

    // Compute gradients of output with respect to input
    std::vector<std::vector<float>> computeInputGradients(const std::vector<float>& input_data) {
        try {
            // Normalize the input
            auto normalized_input = normalizeInput(input_data);

            // Create input tensor with gradient tracking enabled
            torch::Tensor input_tensor = torch::tensor(normalized_input,
                torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true))
                .unsqueeze(0); // Add batch dimension

            // Retain gradients for non-leaf tensors
            input_tensor.retain_grad();

            std::cout << "Input tensor shape: " << input_tensor.sizes() << std::endl;
            std::cout << "Requires grad: " << input_tensor.requires_grad() << std::endl;

            // Create inputs vector for the model
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input_tensor);

            // Forward pass
            torch::jit::IValue output = model.forward(inputs);
            torch::Tensor output_tensor = output.toTensor();

            std::cout << "Output tensor shape: " << output_tensor.sizes() << std::endl;
            std::cout << "Output: " << output_tensor << std::endl;

            // Compute gradients for each output class
            std::vector<std::vector<float>> all_gradients;
            int num_classes = output_tensor.size(1);

            for (int class_idx = 0; class_idx < num_classes; ++class_idx) {
                // Clear previous gradients
                if (input_tensor.grad().defined()) {
                    input_tensor.grad().zero_();
                }

                // Create a tensor to select the specific output
                torch::Tensor class_output = output_tensor[0][class_idx];

                std::cout << "\nComputing gradients for class " << class_idx
                          << " (output value: " << class_output.item<float>() << ")" << std::endl;

                // Compute gradients
                class_output.backward({}, /*keep_graph=*/true);

                // Get the gradients
                if (input_tensor.grad().defined()) {
                    torch::Tensor grad_tensor = input_tensor.grad();
                    std::cout << "Gradient tensor shape: " << grad_tensor.sizes() << std::endl;
                    std::cout << "Gradients: " << grad_tensor << std::endl;

                    // Convert to vector
                    std::vector<float> gradients;
                    auto grad_flat = grad_tensor.flatten();
                    for (int i = 0; i < grad_flat.numel(); ++i) {
                        gradients.push_back(grad_flat[i].item<float>());
                    }
                    all_gradients.push_back(gradients);
                } else {
                    std::cout << "Warning: No gradients computed for class " << class_idx << std::endl;
                    all_gradients.push_back(std::vector<float>(input_data.size(), 0.0f));
                }
            }

            return all_gradients;

        } catch (const c10::Error& e) {
            std::cerr << "Error during gradient computation: " << e.msg() << std::endl;
            return {};
        }
    }

    // Compute saliency map (absolute gradients for predicted class)
    std::vector<float> computeSaliencyMap(const std::vector<float>& input_data) {
        try {
            auto normalized_input = normalizeInput(input_data);

            torch::Tensor input_tensor = torch::tensor(normalized_input,
                torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true))
                .unsqueeze(0);

            // Retain gradients for non-leaf tensors
            input_tensor.retain_grad();

            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input_tensor);

            // Forward pass
            torch::jit::IValue output = model.forward(inputs);
            torch::Tensor output_tensor = output.toTensor();

            // Get predicted class
            torch::Tensor prediction = torch::argmax(output_tensor, 1);
            int predicted_class = prediction.item<int>();

            std::cout << "Predicted class: " << predicted_class << std::endl;
            std::cout << "Class probability: "
                      << torch::softmax(output_tensor, 1)[0][predicted_class].item<float>()
                      << std::endl;

            // Compute gradient for predicted class
            torch::Tensor class_output = output_tensor[0][predicted_class];
            class_output.backward();

            // Get saliency (absolute gradients)
            torch::Tensor gradients = input_tensor.grad();
            torch::Tensor saliency = torch::abs(gradients).squeeze();

            std::cout << "Saliency map: " << saliency << std::endl;

            // Convert to vector
            std::vector<float> saliency_vec;
            for (int i = 0; i < saliency.numel(); ++i) {
                saliency_vec.push_back(saliency[i].item<float>());
            }

            return saliency_vec;

        } catch (const c10::Error& e) {
            std::cerr << "Error during saliency computation: " << e.msg() << std::endl;
            return {};
        }
    }

    // Regular inference for comparison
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
        std::cout << "PyTorch C++ Gradient Computation Demo" << std::endl;
        std::cout << "=====================================" << std::endl;

        // Load the trained model
        GradientInference inference("../simple_model.pt");

        // Set scaler parameters (dummy values for demo)
        std::vector<double> mean = {0.0, 0.0, 0.0, 0.0};
        std::vector<double> scale = {1.0, 1.0, 1.0, 1.0};
        inference.setScalerParams(mean, scale);

        // Example input data
        std::vector<float> sample_input = {0.5f, -0.2f, 1.1f, -0.8f};

        std::cout << "\nInput data: ";
        for (float val : sample_input) {
            std::cout << val << " ";
        }
        std::cout << std::endl;

        // Regular prediction
        std::cout << "\n=== Regular Inference ===" << std::endl;
        int prediction = inference.predict(sample_input);
        std::cout << "Predicted class: " << prediction << std::endl;

        // Compute input gradients
        std::cout << "\n=== Input Sensitivity Analysis ===" << std::endl;
        auto gradients = inference.computeInputGradients(sample_input);

        if (!gradients.empty()) {
            for (size_t class_idx = 0; class_idx < gradients.size(); ++class_idx) {
                std::cout << "\nGradients for class " << class_idx << ": ";
                for (size_t i = 0; i < gradients[class_idx].size(); ++i) {
                    std::cout << std::fixed << std::setprecision(6)
                              << gradients[class_idx][i] << " ";
                }
                std::cout << std::endl;

                // Interpret the gradients
                std::cout << "Feature importance (absolute gradients): ";
                for (size_t i = 0; i < gradients[class_idx].size(); ++i) {
                    std::cout << std::fixed << std::setprecision(6)
                              << std::abs(gradients[class_idx][i]) << " ";
                }
                std::cout << std::endl;
            }
        }

        // Compute saliency map for predicted class
        std::cout << "\n=== Saliency Map (Predicted Class) ===" << std::endl;
        auto saliency = inference.computeSaliencyMap(sample_input);

        if (!saliency.empty()) {
            std::cout << "Saliency values: ";
            for (size_t i = 0; i < saliency.size(); ++i) {
                std::cout << std::fixed << std::setprecision(6) << saliency[i] << " ";
            }
            std::cout << std::endl;

            // Find most important feature
            auto max_it = std::max_element(saliency.begin(), saliency.end());
            size_t most_important = std::distance(saliency.begin(), max_it);
            std::cout << "Most important feature: " << most_important
                      << " (saliency: " << *max_it << ")" << std::endl;
        }

        std::cout << "\nGradient computation demo completed!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
