"""
CNN Model Architecture for CIFAR-10 Classification

This module defines the Convolutional Neural Network architecture
used for CIFAR-10 image classification.
"""

import torch
import torch.nn as nn


class CNN(nn.Module):
    """
    Custom Convolutional Neural Network for CIFAR-10 Classification
    
    Architecture:
        - 3 Convolutional blocks with progressive feature extraction (32->64->128)
        - ReLU activation and MaxPooling after each conv layer
        - 2 Fully connected layers for classification
        
    Args:
        num_classes (int): Number of output classes (default: 10 for CIFAR-10)
    """
    
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        
        # Convolutional layers
        self.conv_layers = nn.Sequential(
            # First convolutional block
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            
            # Second convolutional block
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
            
            # Third convolutional block
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)   # 8x8 -> 4x4
        )
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Linear(4 * 4 * 128, 256),  # Flattened: 4x4x128 = 2048
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 32, 32)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        # Pass through convolutional layers
        x = self.conv_layers(x)
        
        # Flatten the output for fully connected layers
        x = x.view(x.size(0), -1)  # (batch_size, 4*4*128)
        
        # Pass through fully connected layers
        x = self.fc_layers(x)
        
        return x
    
    def get_num_parameters(self):
        """
        Calculate the total number of trainable parameters
        
        Returns:
            int: Total number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_model():
    """Test function to verify model architecture"""
    model = CNN()
    print(f"Total parameters: {model.get_num_parameters():,}")
    
    # Test with dummy input
    dummy_input = torch.randn(1, 3, 32, 32)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    assert output.shape == (1, 10), "Output shape mismatch!"
    print("Model test passed! ✓")


if __name__ == "__main__":
    test_model()
