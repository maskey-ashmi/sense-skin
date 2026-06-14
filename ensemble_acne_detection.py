#!/usr/bin/env python3
"""
Ensemble Acne Detection System
Inspired by "Acne Detection by Ensemble Neural Networks" by Zhang & Ma (2022)

This system combines:
1. Classification Module (ResNet50) - Predicts acne severity and count
2. Localization Module (YOLOv5) - Detects acne positions with bounding boxes
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import numpy as np
import cv2
from PIL import Image
import yaml
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.metrics import accuracy_score, mean_squared_error
import albumentations as A
from albumentations.pytorch import ToTensorV2
import random
from collections import defaultdict

class AcneSeverityClassifier(nn.Module):
    """Classification Module using ResNet50 for acne severity and count prediction"""
    
    def __init__(self, num_classes=3, pretrained=True):
        """
        Initialize the classification module
        
        Args:
            num_classes (int): Number of severity classes (3: mild, moderate, severe)
            pretrained (bool): Whether to use pretrained ResNet50
        """
        super(AcneSeverityClassifier, self).__init__()
        
        self.model = models.resnet50(pretrained=pretrained)
        
        # Modify the final layer for our classification task
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # Add count regression head
        self.count_head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.ReLU()  # Ensure non-negative count
        )
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def forward(self, x):
        """Forward pass through the model"""
        features = self.model.conv1(x)
        features = self.model.bn1(features)
        features = self.model.relu(features)
        features = self.model.maxpool(features)
        
        features = self.model.layer1(features)
        features = self.model.layer2(features)
        features = self.model.layer3(features)
        features = self.model.layer4(features)
        
        features = self.model.avgpool(features)
        features = features.view(features.size(0), -1)
        
        # Severity classification
        severity_logits = self.model.fc(features)
        
        # Count regression
        count = self.count_head(features)
        
        return severity_logits, count
    
    def predict(self, x):
        """Make predictions"""
        self.eval()
        with torch.no_grad():
            severity_logits, count = self.forward(x)
            severity_probs = torch.softmax(severity_logits, dim=1)
            severity_pred = torch.argmax(severity_probs, dim=1)
            return severity_pred, count.squeeze(), severity_probs

class AcneDataset(Dataset):
    """Dataset for acne detection with severity classification"""
    
    def __init__(self, root_dir, transform=None, mode='train'):
        """
        Initialize the dataset
        
        Args:
            root_dir (str): Root directory containing images and labels
            transform: Image transformations
            mode (str): 'train', 'val', or 'test'
        """
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode
        
        self.image_dir = os.path.join(root_dir, 'images')
        self.label_dir = os.path.join(root_dir, 'labels')
        
        # Get all image files
        self.images = sorted([f for f in os.listdir(self.image_dir) 
                            if f.endswith(('.jpg', '.jpeg', '.png'))])
        
        # Calculate severity labels and counts
        self.severity_labels = []
        self.acne_counts = []
        self.bounding_boxes = []
        
        for img_name in self.images:
            label_path = os.path.join(self.label_dir, 
                                     img_name.replace('.jpg', '.txt').replace('.png', '.txt'))
            
            if os.path.exists(label_path):
                boxes = []
                with open(label_path, 'r') as f:
                    for line in f:
                        class_id, x_center, y_center, width, height = map(float, line.strip().split())
                        boxes.append([x_center, y_center, width, height])
                
                # Calculate acne count
                acne_count = len(boxes)
                
                # Classify severity based on count
                if acne_count <= 5:
                    severity = 0  # Mild
                elif acne_count <= 20:
                    severity = 1  # Moderate
                else:
                    severity = 2  # Severe
                
                self.severity_labels.append(severity)
                self.acne_counts.append(acne_count)
                self.bounding_boxes.append(boxes)
            else:
                # No acne detected
                self.severity_labels.append(0)
                self.acne_counts.append(0)
                self.bounding_boxes.append([])
        
        # Address class imbalance for training
        if mode == 'train':
            self.balance_dataset()
    
    def balance_dataset(self):
        """Balance the dataset by oversampling minority classes"""
        # Count samples per severity class
        severity_counts = defaultdict(list)
        for i, severity in enumerate(self.severity_labels):
            severity_counts[severity].append(i)
        
        # Find the maximum count
        max_count = max(len(indices) for indices in severity_counts.values())
        
        # Oversample minority classes
        balanced_indices = []
        for severity, indices in severity_counts.items():
            if len(indices) < max_count:
                # Duplicate samples to reach max_count
                additional_samples = max_count - len(indices)
                balanced_indices.extend(indices)
                balanced_indices.extend(random.choices(indices, k=additional_samples))
            else:
                balanced_indices.extend(indices)
        
        # Update dataset with balanced indices
        self.images = [self.images[i] for i in balanced_indices]
        self.severity_labels = [self.severity_labels[i] for i in balanced_indices]
        self.acne_counts = [self.acne_counts[i] for i in balanced_indices]
        self.bounding_boxes = [self.bounding_boxes[i] for i in balanced_indices]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # Load image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transformations
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        # Get labels
        severity = torch.tensor(self.severity_labels[idx], dtype=torch.long)
        count = torch.tensor(self.acne_counts[idx], dtype=torch.float32)
        
        return image, severity, count, self.bounding_boxes[idx]

def get_classification_transforms():
    """Get transforms for classification module"""
    train_transform = A.Compose([
        A.Resize(height=224, width=224),
        A.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomBrightnessContrast(p=0.2),
        A.HueSaturationValue(p=0.2),
        A.RandomGamma(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    
    val_transform = A.Compose([
        A.Resize(height=224, width=224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    
    return train_transform, val_transform

class KLLoss(nn.Module):
    """Kullback-Leibler divergence loss with Gaussian smoothing"""
    
    def __init__(self, sigma=3):
        super(KLLoss, self).__init__()
        self.sigma = sigma
    
    def forward(self, pred, target):
        """
        Compute KL divergence loss
        
        Args:
            pred: Predicted logits
            target: Target labels
        """
        # Apply Gaussian smoothing to targets
        smoothed_targets = self.gaussian_smoothing(target, self.sigma)
        
        # Compute KL divergence
        kl_loss = nn.KLDivLoss(reduction='batchmean')(
            torch.log_softmax(pred, dim=1),
            smoothed_targets
        )
        
        return kl_loss
    
    def gaussian_smoothing(self, targets, sigma):
        """Apply Gaussian smoothing to target labels"""
        num_classes = 3
        smoothed = torch.zeros(targets.size(0), num_classes, device=targets.device)
        
        for i in range(num_classes):
            # Create Gaussian distribution centered at each class
            gaussian = torch.exp(-0.5 * ((torch.arange(num_classes, device=targets.device) - i) / sigma) ** 2)
            gaussian = gaussian / gaussian.sum()  # Normalize
            
            # Apply to targets
            mask = (targets == i)
            smoothed[mask] = gaussian
        
        return smoothed

def train_classification_module(model, train_loader, val_loader, num_epochs=120):
    """Train the classification module"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Loss functions
    kl_loss = KLLoss(sigma=3).to(device)
    count_loss = nn.MSELoss()
    
    # Optimizer
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    # Training history
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_severity_correct = 0
        train_total = 0
        
        with tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}') as pbar:
            for images, severities, counts, _ in pbar:
                images = images.to(device)
                severities = severities.to(device)
                counts = counts.to(device)
                
                optimizer.zero_grad()
                
                severity_logits, pred_counts = model(images)
                
                # Compute losses
                severity_loss = kl_loss(severity_logits, severities)
                count_loss_val = count_loss(pred_counts.squeeze(), counts)
                
                total_loss = severity_loss + 0.1 * count_loss_val
                
                total_loss.backward()
                optimizer.step()
                
                # Calculate accuracy
                severity_preds = torch.argmax(torch.softmax(severity_logits, dim=1), dim=1)
                train_severity_correct += (severity_preds == severities).sum().item()
                train_total += severities.size(0)
                
                train_loss += total_loss.item()
                
                pbar.set_postfix({
                    'loss': total_loss.item(),
                    'severity_acc': train_severity_correct / train_total
                })
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_severity_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, severities, counts, _ in val_loader:
                images = images.to(device)
                severities = severities.to(device)
                counts = counts.to(device)
                
                severity_logits, pred_counts = model(images)
                
                # Compute losses
                severity_loss = kl_loss(severity_logits, severities)
                count_loss_val = count_loss(pred_counts.squeeze(), counts)
                
                total_loss = severity_loss + 0.1 * count_loss_val
                
                # Calculate accuracy
                severity_preds = torch.argmax(torch.softmax(severity_logits, dim=1), dim=1)
                val_severity_correct += (severity_preds == severities).sum().item()
                val_total += severities.size(0)
                
                val_loss += total_loss.item()
        
        # Calculate average losses and accuracies
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_accuracy = train_severity_correct / train_total
        val_accuracy = val_severity_correct / val_total
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.4f}')
        print(f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.4f}')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, 'best_classification_model.pth')
        
        scheduler.step()
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History - Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train Accuracy')
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training History - Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('classification_training_history.png')
    plt.close()
    
    return model

def evaluate_classification_module(model, test_loader):
    """Evaluate the classification module"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    
    all_severity_preds = []
    all_severity_targets = []
    all_count_preds = []
    all_count_targets = []
    
    with torch.no_grad():
        for images, severities, counts, _ in test_loader:
            images = images.to(device)
            severities = severities.to(device)
            counts = counts.to(device)
            
            severity_logits, pred_counts = model(images)
            
            severity_preds = torch.argmax(torch.softmax(severity_logits, dim=1), dim=1)
            
            all_severity_preds.extend(severity_preds.cpu().numpy())
            all_severity_targets.extend(severities.cpu().numpy())
            all_count_preds.extend(pred_counts.squeeze().cpu().numpy())
            all_count_targets.extend(counts.cpu().numpy())
    
    # Calculate metrics
    severity_accuracy = accuracy_score(all_severity_targets, all_severity_preds)
    count_rmse = np.sqrt(mean_squared_error(all_count_targets, all_count_preds))
    
    print(f"Classification Results:")
    print(f"Severity Accuracy: {severity_accuracy:.4f}")
    print(f"Count RMSE: {count_rmse:.4f}")
    
    return {
        'severity_accuracy': severity_accuracy,
        'count_rmse': count_rmse,
        'severity_predictions': all_severity_preds,
        'severity_targets': all_severity_targets,
        'count_predictions': all_count_preds,
        'count_targets': all_count_targets
    }

def main():
    """Main training function"""
    
    print("Starting Ensemble Acne Detection System Training")
    print("=" * 50)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Get transforms
    train_transform, val_transform = get_classification_transforms()
    
    # Create datasets
    train_dataset = AcneDataset('train', transform=train_transform, mode='train')
    val_dataset = AcneDataset('valid', transform=val_transform, mode='val')
    test_dataset = AcneDataset('test', transform=val_transform, mode='test')
    
    print(f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # Create classification model
    classification_model = AcneSeverityClassifier(num_classes=3)
    
    # Train classification module
    print("\nTraining Classification Module...")
    trained_model = train_classification_module(classification_model, train_loader, val_loader)
    
    # Evaluate classification module
    print("\nEvaluating Classification Module...")
    classification_results = evaluate_classification_module(trained_model, test_loader)
    
    # Save results
    with open('classification_results.json', 'w') as f:
        json.dump(classification_results, f, indent=2)
    
    print("\nClassification module training completed!")
    print("Results saved to classification_results.json")

if __name__ == "__main__":
    main() 