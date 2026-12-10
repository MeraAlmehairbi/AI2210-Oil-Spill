# ResNet18 Retraining Results

## Configuration
- Trained from scratch
- Input: VV and VH, 256 x 256
- Epochs: 5
- Batch size: 8
- Learning rate: 0.001
- Optimizer: Adam
- Loss: CrossEntropyLoss
- Seed: 2210

## Validation Results
- Accuracy: 41.80%
- Macro F1: 0.3750
- Log loss: 1.8657

## Figures
- [Loss curves](resnet18_loss.png)
- [Accuracy](resnet18_accuracy.png)
- [Confusion matrix](resnet18_confusion_matrix.png)
- [Training history](history.json)

## Discussion
Training loss decreased, but validation loss fluctuated
and increased in the final epoch.

The original run achieved 83.01% accuracy. This second
run achieved 41.80%, suggesting training instability.
The exact cause has not been established.

Both runs are preserved separately.
