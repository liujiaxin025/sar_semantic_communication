import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np


class SSDDDataset(Dataset):
    """
    SSDD (SAR Ship Detection Dataset) loader for semantic communication system.
    Handles single-channel SAR images with 224x224 resizing.

    Supports two dataset formats:
    1. Official-SSDD-OPEN format: root_dir/BBox_RBox_PSeg_SSDD/coco_style/images/{split}/
    2. Simple format: root_dir/{train,val,test}/
    """

    def __init__(self, root_dir, split='train', img_size=224, normalize=True, val_split=0.1):
        """
        Args:
            root_dir (str): Path to SSDD dataset root directory
            split (str): 'train', 'val', or 'test'
            img_size (int): Target image size (default: 224)
            normalize (bool): Whether to normalize images to [0, 1]
            val_split (float): Validation split ratio (default: 0.1)
        """
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.normalize = normalize
        self.val_split = val_split

        # Auto-detect dataset format and build image paths
        self.img_dir = self._detect_dataset_format()
        self.images = self._load_image_paths()

        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.Grayscale(num_output_channels=1),  # Ensure single channel
            transforms.ToTensor(),
        ])

    def _detect_dataset_format(self):
        """
        Auto-detect dataset format and return the appropriate image directory.

        Returns:
            str: Path to the image directory for the current split
        """
        # Try Official-SSDD-OPEN format first
        coco_style_path = os.path.join(
            self.root_dir,
            'Official-SSDD-OPEN/BBox_RBox_PSeg_SSDD/coco_style/images',
            self.split
        )

        # Also try with root_dir being the Official-SSDD-OPEN directory itself
        alt_coco_path = os.path.join(
            self.root_dir,
            'BBox_RBox_PSeg_SSDD/coco_style/images',
            self.split
        )

        # Try simple format
        simple_path = os.path.join(self.root_dir, self.split)

        # Check which format exists
        if os.path.exists(coco_style_path):
            print(f"Detected Official-SSDD-OPEN format (with nested Official-SSDD-OPEN)")
            return coco_style_path
        elif os.path.exists(alt_coco_path):
            print(f"Detected Official-SSDD-OPEN format")
            return alt_coco_path
        elif os.path.exists(simple_path):
            print(f"Detected simple dataset format")
            return simple_path
        else:
            # For val split, try to create it from train if it doesn't exist
            if self.split == 'val':
                train_path = os.path.join(self.root_dir, 'train')
                if os.path.exists(train_path):
                    print(f"Warning: Val directory not found. Will split from train set.")
                    return train_path
            print(f"Warning: Could not find {self.split} directory")
            return None

    def _load_image_paths(self):
        """Load all image paths from the directory."""
        img_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif']
        images = []

        if self.img_dir is None or not os.path.exists(self.img_dir):
            print(f"Warning: Directory {self.img_dir} does not exist.")
            return images

        for img_name in os.listdir(self.img_dir):
            if any(img_name.lower().endswith(ext) for ext in img_extensions):
                images.append(os.path.join(self.img_dir, img_name))

        images = sorted(images)

        # Handle validation split: if split is 'val' and no val directory exists,
        # take a portion of train images
        if self.split == 'val' and 'val' not in self.img_dir:
            # Use last val_split portion of train set as validation
            split_idx = int(len(images) * (1 - self.val_split))
            images = images[split_idx:]
            print(f"Using last {self.val_split*100:.1f}% of train images as validation set: {len(images)} images")
        elif self.split == 'train' and self.val_split > 0:
            # Remove validation portion from training set
            split_idx = int(len(images) * (1 - self.val_split))
            images = images[:split_idx]
            print(f"Using first {(1-self.val_split)*100:.1f}% of train images as training set: {len(images)} images")

        return images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """
        Returns:
            img (Tensor): Single-channel SAR image [1, H, W]
        """
        img_path = self.images[idx]

        # Load image
        try:
            img = Image.open(img_path).convert('L')  # Convert to grayscale
            img = self.transform(img)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a blank image if loading fails
            img = torch.zeros(1, self.img_size, self.img_size)

        # Optional normalization
        if self.normalize:
            img = img / 255.0

        return img


def create_dataloaders(root_dir, batch_size=16, num_workers=4, img_size=224, val_split=0.1):
    """
    Create train, validation, and test dataloaders.

    Args:
        root_dir (str): Root directory of SSDD dataset
        batch_size (int): Batch size
        num_workers (int): Number of workers for data loading
        img_size (int): Target image size
        val_split (float): Validation split ratio (default: 0.1)

    Returns:
        dict: Dictionary containing train, val, test dataloaders
    """
    print(f"Loading dataset from: {root_dir}")
    print("-" * 60)

    datasets = {
        'train': SSDDDataset(root_dir, split='train', img_size=img_size, val_split=val_split),
        'val': SSDDDataset(root_dir, split='val', img_size=img_size, val_split=val_split),
        'test': SSDDDataset(root_dir, split='test', img_size=img_size, val_split=0),
    }

    print("-" * 60)
    print(f"Dataset sizes:")
    print(f"  Train: {len(datasets['train'])} images")
    print(f"  Val:   {len(datasets['val'])} images")
    print(f"  Test:  {len(datasets['test'])} images")
    print("-" * 60)

    dataloaders = {}
    for split, dataset in datasets.items():
        shuffle = (split == 'train')
        dataloaders[split] = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True
        )

    return dataloaders


if __name__ == '__main__':
    # Test the dataset loader with different formats
    print("="*60)
    print("Testing SSDD Dataset Loader")
    print("="*60)

    # Example 1: Official-SSDD-OPEN format
    # Replace with your actual path
    root_dir = '/Users/jscc/sar_semantic_communication/dataset'

    print("\n1. Testing with Official-SSDD-OPEN format:")
    try:
        dataloaders = create_dataloaders(
            root_dir=root_dir,
            batch_size=8,
            img_size=224,
            val_split=0.1
        )

        # Test loading a batch
        for split in ['train', 'val', 'test']:
            if len(dataloaders[split]) > 0:
                print(f"\nTesting {split} loader...")
                for i, batch in enumerate(dataloaders[split]):
                    print(f"  Batch {i}: shape = {batch.shape}")
                    print(f"  Range: [{batch.min():.3f}, {batch.max():.3f}]")
                    if i >= 0:  # Only test first batch
                        break
    except Exception as e:
        print(f"Error: {e}")
        print("Please update root_dir to your dataset path")

    print("\n" + "="*60)
    print("Test completed!")
    print("="*60)
