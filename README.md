# PyTorch Neural Network: Manual Architecture & Backpropagation 🧠🚀

A deep-dive project into the fundamentals of **Artificial Neural Networks (ANN)** using **PyTorch**. This repository demonstrates how to build a neural network layer-by-layer, initialize manual parameters, and implement a complete training loop with automated backpropagation.

---

## 📌 Project Overview
The goal of this project is to demystify the "black box" of deep learning. Instead of relying on high-level `nn.Linear` layers, the architecture is constructed using **`nn.Parameter`** to explicitly control every weight and bias. This provides a clear view of how tensors flow during the forward pass and how gradients are calculated during the learning process.

---

## ✨ Key Technical Features

* **Custom Class Architecture:** Built a `FirstNN` model inheriting from **`nn.Module`** to manage the model's lifecycle and parameters.
* **Manual Parameter Management:** Explicitly defined weights ($W$) and biases ($b$) using **`nn.Parameter`**, allowing for precise initialization and gradient tracking.
* **Layer-by-Layer Forward Pass:** Implemented manual mathematical transformations combined with non-linear activation functions:
    * **ReLU:** Used for hidden layer non-linearity.
    * **Tanh:** Applied for final output scaling.
* **Automated Backpropagation:** Leveraged PyTorch’s Autograd engine using **`loss.backward()`** to calculate gradients (derivatives) for all trainable parameters.
* **Weight Optimization:** Integrated a PyTorch **Optimizer** to update model weights based on the calculated gradients, minimizing the error over time.
* **Computational Graph Visualization:** Included a visual representation of the network’s operations to track the data flow through the neurons.

---

## 🔬 Mathematical Foundations

The model processes input data through a structured sequence of operations:

1. **Linear Transformation:**
   $$Z = (Input \times W) + b$$
2. **Activation Logic:**
   * **Hidden Layers:** $f(x) = \max(0, x)$ (ReLU).
   * **Output Layer:** $f(x) = \tanh(x)$.
3. **The Learning Rule (Gradient Descent):**
   Weights are updated according to:
   $$W_{new} = W_{old} - (\eta \times \nabla Loss)$$
   *(where $\eta$ is the learning rate)*.

---

## 💻 Implementation Snippet

Here is the core logic of the manual forward pass implemented in the model:

```python
def forward(self, input):
    # Layer 01 processing
    input_to_layer_01 = input * self.w00 + self.b00
    layer_01_output = torch.relu(input_to_layer_01) * self.w11

    # Final output logic
    output = torch.tanh(layer_01_output + ...)
    output = output * self.w20
    return output
