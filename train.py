"""
Training Script for CIFAR-10 CNN Classification

This script handles the training loop for the CNN model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from model import CNN


def get_dataloaders(batch_size=64):
    """
    Create training and test dataloaders for CIFAR-10
    
    Args:
        batch_size (int): Batch size for training
        
    Returns:
        tuple: (trainloader, testloader)
    """
    # Data transformation: normalize images to [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Load CIFAR-10 dataset
    trainset = torchvision.datasets.CIFAR10(
        root='./data/DEEPLEARNING',
        train=True,
        download=True,
        transform=transform
    )
    
    testset = torchvision.datasets.CIFAR10(
        root='./data/DEEPLEARNING',
        train=False,
        download=True,
        transform=transform
    )
    
    # Create dataloaders
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader


def train_model(model, trainloader, criterion, optimizer, device, epoch, total_epochs):
    """
    Train the model for one epoch
    
    Args:
        model: CNN model
        trainloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        total_epochs: Total number of epochs
        
    Returns:
        float: Average training loss for the epoch
    """
    model.train()
    epoch_loss = 0.0
    
    # Progress bar
    pbar = tqdm(trainloader, desc=f'Epoch {epoch+1}/{total_epochs}')
    
    for images, labels in pbar:
        # Move data to device
        images, labels = images.to(device), labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass and optimization
        loss.backward()
        optimizer.step()
        
        # Accumulate loss
        epoch_loss += loss.item()
        
        # Update progress bar
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Average loss for the epoch
    avg_loss = epoch_loss / len(trainloader)
    return avg_loss


def evaluate_model(model, testloader, device):
    """
    Evaluate the model on test dataset
    
    Args:
        model: CNN model
        testloader: Test data loader
        device: Device to evaluate on
        
    Returns:
        float: Test accuracy percentage
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(testloader, desc='Evaluating'):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            # Calculate accuracy
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy


def plot_training_loss(losses, save_path='results/loss_curve.png'):
    """
    Plot and save training loss curve
    
    Args:
        losses (list): List of training losses per epoch
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses) + 1), losses, marker='o', linewidth=2)
    plt.title('Training Loss over Epochs', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Loss curve saved to {save_path}")


def main():
    """Main training function"""
    
    # Hyperparameters
    BATCH_SIZE = 64
    EPOCHS = 10
    LEARNING_RATE = 0.001
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading CIFAR-10 dataset...")
    trainloader, testloader = get_dataloaders(BATCH_SIZE)
    print(f"Training samples: {len(trainloader.dataset)}")
    print(f"Test samples: {len(testloader.dataset)}")
    
    # Initialize model
    print("\nInitializing model...")
    model = CNN().to(device)
    print(f"Total parameters: {model.get_num_parameters():,}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    print("\nStarting training...\n")
    training_losses = []
    
    for epoch in range(EPOCHS):
        # Train for one epoch
        avg_loss = train_model(model, trainloader, criterion, optimizer, device, epoch, EPOCHS)
        training_losses.append(avg_loss)
        
        print(f"Epoch {epoch+1}/{EPOCHS} - Average Loss: {avg_loss:.4f}\n")
    
    # Evaluate model
    print("\nEvaluating model on test set...")
    test_accuracy = evaluate_model(model, testloader, device)
    print(f"\n{'='*50}")
    print(f"Final Test Accuracy: {test_accuracy:.2f}%")
    print(f"{'='*50}\n")
    
    # Save model
    model_path = 'models/cifar10_cnn.pth'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
    # Plot training loss
    plot_training_loss(training_losses)
    
    print("\nTraining complete! ✓")


if __name__ == "__main__":
    main()
