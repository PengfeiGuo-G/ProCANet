import os
import numpy as np
import torchvision
from torchvision import transforms
identity = lambda x:x


norm_dict = {
    'miniImageNet': transforms.Normalize(np.array([x / 255.0 for x in [125.3, 123.0, 113.9]]),
                                         np.array([x / 255.0 for x in [63.0, 62.1, 66.7]])),
    'tieredImageNet': transforms.Normalize(np.array([x / 255.0 for x in [120.39586422, 115.59361427, 104.54012653]]),
                                           np.array([x / 255.0 for x in [70.68188272, 68.27635443, 72.54505529]])),
    'CIFAR-FS': transforms.Normalize((0.5071, 0.4866, 0.4409), (0.2009, 0.1984, 0.2023)),
    'FC100': transforms.Normalize((0.5071, 0.4866, 0.4409), (0.2009, 0.1984, 0.2023)),
}

dataset_dir = {
    'miniImageNet': 'path_to_dataset',
    'tieredImageNet': 'path_to_dataset',
    'CIFAR-FS': 'path_to_dataset',
    'FC100': 'path_to_dataset',
}

train_aug = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
])


test_aug = transforms.Compose([
    transforms.Resize([int(224 * 1.15), int(224 * 1.15)]),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
])


class DatasetWithTextLabel(object):
    def __init__(self, dataset_name, aug, split='test', dataset_path=None):
        self.dataset_name = dataset_name
        if dataset_path is None:
            dataset_path = dataset_dir[dataset_name] + split
        self.dataset = torchvision.datasets.ImageFolder(dataset_path, aug)
        self.idx2text = {}

        if dataset_name == 'miniImageNet' or dataset_name == 'tieredImageNet':
            txt_path = os.path.join(dataset_path, 'imagenet_name.txt')
            with open(txt_path, 'r') as f:
                for line in f.readlines():
                    idx, _, text = line.strip().split()
                    text = text.replace('_', ' ')
                    self.idx2text[idx] = text
        elif dataset_name == 'FC100':
            txt_path = os.path.join(dataset_path, 'fc100_name.txt')
            with open(txt_path, 'r') as f:
                for line in f.readlines():
                    idx, text = line.strip().split()
                    idx = idx.strip(':')
                    text = text.replace('_', ' ')
                    self.idx2text[idx] = text
        elif dataset_name == 'CIFAR-FS':
            for idx in self.dataset.classes:
                text = idx.replace('_', ' ')
                self.idx2text[idx] = text


    def __getitem__(self, i):
        image, label = self.dataset[i]
        return image, label

    def __len__(self):
        return len(self.dataset)










