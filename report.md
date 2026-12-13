# Final Project Report: Practical Customization in Deep Learning

**Author:** Mackenzie Richardson  
**Course:** DSCI 619 Deep Learning

## Introduction

The objective of this project was to investigate how custom deep learning components influence the classification of outdoor environments using the Intel Image Classification dataset. The application was designed with potential deployment on drones, kiosks, mobile devices, and desktop computers in mind. Five primary model configurations and five additional ablation configurations were evaluated to identify an appropriate balance between classification performance, computational complexity, and inference latency.

## Model Design and Methodology

The baseline CNN incorporated convolutional layers, batch normalization, ReLU activation, max pooling, and global average pooling. An augmented version of the baseline architecture was trained using random resized cropping, horizontal flipping, and color jitter to evaluate whether additional training variation improved generalization.

Transfer learning was implemented using a pretrained ResNet18 architecture. Both frozen and fully fine tuned configurations were evaluated to determine whether updating the pretrained feature extraction layers improved classification performance.

CustomNet incorporated Swish activation, ResidualConv, and SqueezeExcite2d layers. Swish was selected because its smooth activation function allows gradients to propagate through negative input values. HardSwish was implemented as a computationally simpler approximation with a custom backward function. ResidualConv was designed to improve gradient propagation through residual connections, while SqueezeExcite2d introduced channel attention to emphasize informative features.

Standard Cross Entropy was used as the primary loss function because of its suitability for multiclass classification. Label Smoothing was evaluated to reduce model overconfidence, while Focal Loss was evaluated to increase the emphasis placed on difficult observations.

All custom activation gradient checks, layer functionality tests, loss function tests, and metric verification tests passed successfully.

### Hyperparameters and Rationale

| Hyperparameter | Value | Rationale |
|---|---|---|
| Random Seed | 42 | Improve reproducibility |
| Image Dimensions | 224 × 224 | Maintain compatibility with ResNet18 |
| Batch Size | 64 | Balance memory usage and training efficiency |
| Epochs | 10 | Provide a consistent experimental training budget |
| Optimizer | Adam | Adaptive gradient optimization |
| Learning Rate | 0.001 | Conventional starting learning rate for Adam |
| Validation Split | 10% | Evaluate generalization during training |
| Residual Scaling | 0.1 | Initially preserve the original feature representation |
| Dropout | 0.1 | Provide moderate regularization |
| SE Reduction Ratio | 16 | Limit additional parameter requirements |
| Label Smoothing | 0.1 | Reduce overconfidence |
| Focal Loss Gamma | 2 | Emphasize difficult observations |

Macro F1 was selected as the primary evaluation metric because it gives equal consideration to each of the six classes. The model weights corresponding to the highest validation Macro F1 score were retained for each experiment.

## Model Performance

| Model | Test Accuracy | Test Macro F1 | Test Loss | Parameters |
|---|---:|---:|---:|---:|
| Baseline CNN | 83.57% | 0.8383 | 0.4603 | 390,918 |
| Augmented CNN | 83.13% | 0.8336 | 0.4688 | 390,918 |
| Frozen ResNet18 | 90.77% | 0.9096 | 0.2468 | 11,179,590 |
| Fine Tuned ResNet18 | 91.30% | 0.9144 | 0.2388 | 11,179,590 |
| CustomNet | 86.67% | 0.8681 | 0.3730 | 1,186,152 |

Fine Tuned ResNet18 achieved the strongest overall performance, demonstrating the effectiveness of adapting pretrained features to the Intel dataset. The frozen configuration achieved comparable results while requiring only 3,078 trainable parameters, demonstrating that pretrained features were already effective at distinguishing outdoor environments.

CustomNet improved test accuracy by 3.10 percentage points compared to the Baseline CNN. However, this improvement cannot be attributed exclusively to its custom components because the architectures differ in depth, parameter count, and training augmentation.

Data augmentation slightly improved baseline validation performance but reduced test accuracy by 0.44 percentage points. Therefore, the selected augmentation policy did not demonstrate a clear improvement in generalization.

## Ablation Studies

Three controlled ablation studies were conducted while maintaining consistent data splits, random seeds, augmentation policies, optimizers, learning rates, and training budgets.

### Activation Ablation

| Activation | Validation Accuracy | Macro F1 | CPU Latency (ms) |
|---|---:|---:|---:|
| ReLU | 86.61% | 0.8678 | 4.2505 |
| Swish | 87.11% | 0.8728 | 4.5516 |
| HardSwish | 86.11% | 0.8617 | 4.3477 |

Swish achieved the highest validation Macro F1 score, potentially benefiting from its smooth gradients and ability to retain information from negative inputs. ReLU achieved the lowest inference latency. HardSwish did not improve classification performance or provide a substantial computational advantage in this experiment.

### Loss Function Ablation

| Loss Function | Validation Accuracy | Macro F1 |
|---|---:|---:|
| Cross Entropy | 87.11% | 0.8728 |
| Label Smoothing | 87.18% | 0.8734 |
| Focal Loss | 86.68% | 0.8675 |

Label Smoothing achieved the strongest validation performance, although the improvement over standard Cross Entropy was minimal. Focal Loss performed slightly worse, potentially because the relatively balanced dataset did not benefit from placing additional emphasis on difficult observations.

### Custom Layer Ablation

| Configuration | Validation Accuracy | Macro F1 | Parameters | CPU Latency (ms) |
|---|---:|---:|---:|---:|
| ResidualConv + SE | 87.11% | 0.8728 | 1,186,152 | 4.4527 |
| Plain Convolution | 87.46% | 0.8772 | 1,174,758 | 3.7969 |

Replacing the residual and channel attention mechanisms with plain convolutional layers improved validation performance while reducing inference latency by approximately 14.7%. The architectures differed in parameter count by approximately 0.97%, maintaining comparable model complexity.

These results suggest that the additional architectural complexity was unnecessary under the selected training conditions. Overall, Swish, Label Smoothing, and plain convolutional layers achieved the strongest individual ablation results. However, these configurations were not evaluated together.

## Error Analysis

Fine Tuned ResNet18 correctly classified 2,739 of the 3,000 testing observations, resulting in 261 incorrect predictions. Forest achieved the highest classification accuracy at 98.95%, while glacier achieved the lowest at 85.17%.

| Actual Class | Predicted Class | Count |
|---|---|---:|
| Glacier | Mountain | 54 |
| Mountain | Glacier | 52 |
| Street | Buildings | 47 |
| Glacier | Sea | 18 |
| Buildings | Street | 17 |

Glaciers and mountains accounted for 106 incorrect predictions, representing approximately 40.6% of all classification errors. These categories frequently contain similar textures, snow covered terrain, and mountainous backgrounds.

Representative mistakes also included streets surrounded by prominent buildings and a mountain landscape containing clouds and a distant horizon that was incorrectly classified as sea. These examples suggest that overlapping environmental features, lighting conditions, and background composition may influence classification decisions.

Future improvements could include targeted augmentation, additional training observations representing ambiguous environments, and greater emphasis on distinguishing visually similar classes.

![Final Model Confusion Matrix](artifacts/plots/final_confusion_matrix.png)

![Representative Incorrect Predictions](artifacts/plots/incorrect_predictions.png)

## Practical Deployment Recommendations

| Model | Test Accuracy | Size (MiB) | CPU Latency (ms) |
|---|---:|---:|---:|
| Fine Tuned ResNet18 | 91.30% | 42.72 | 12.8595 |
| CustomNet | 86.67% | 4.56 | 4.3259 |
| Baseline CNN | 83.57% | 1.50 | 1.8591 |

For desktop deployment, Fine Tuned ResNet18 is recommended because it achieved the highest classification accuracy and Macro F1 score. The model was successfully exported using TorchScript, producing a 42.84 MiB artifact that was verified against the original model.

The notebook's mobile selection procedure also identified Fine Tuned ResNet18 because it required candidate models to remain within 0.02 Macro F1 points of the strongest model. However, CustomNet would be a practical alternative for devices with more restrictive memory and computational requirements.

Compared to Fine Tuned ResNet18, CustomNet was approximately 89.3% smaller and demonstrated approximately 66.4% lower CPU inference latency while sacrificing 4.63 percentage points of test accuracy. The Baseline CNN would be appropriate when minimizing storage requirements and latency is the primary objective.

Actual mobile deployment would require additional benchmarking on the intended hardware, including memory consumption, energy efficiency, and inference latency.

## Conclusion

This project demonstrated the effectiveness of transfer learning while highlighting the importance of controlled experimentation when implementing custom deep learning components. Although Fine Tuned ResNet18 achieved the strongest classification performance, CustomNet provided a favorable balance between predictive performance and computational efficiency.

The ablation studies demonstrated that additional architectural complexity does not necessarily improve classification performance. Swish and Label Smoothing provided modest improvements, while plain convolutional layers outperformed the custom residual and attention mechanisms.

Because the experiments were conducted using a single random seed and training budget, additional experiments would be necessary to establish whether the observed improvements are statistically reliable. Ultimately, model selection should consider both predictive performance and the practical requirements of the intended deployment environment.