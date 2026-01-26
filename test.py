import os
import argparse

from sentence_transformers import SentenceTransformer

import clip
import numpy as np
import random
import torch
import torch.utils.data
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

import utils
from model.model import ProCANet

os.environ['TOKENIZERS_PARALLELISM'] = 'true'
from data.dataloader import EpisodeSampler, MultiTrans
from data.dataset import DatasetWithTextLabel, norm_dict

import time

print(time.strftime("%S", time.localtime()))

def prompt_embedd(classname,nlp, templates):
	if nlp == 'clip':
		teacher, _ = clip.load("ViT-B/32", device='cuda:0')
		teacher.float()
		# set the max text length
	elif nlp == 'mpnet':
		teacher = SentenceTransformer('all-mpnet-base-v2', device='cuda:0')
	elif nlp == 'glove':
		teacher = SentenceTransformer('average_word_embeddings_glove.6B.300d', device='cuda:0')
	elif nlp == 'modernbert':
		teacher = SentenceTransformer('nomic-ai/modernbert-embed-base', device='cuda:0')
		templates = ['classification: ' + templates[0]]

	else:
		raise ValueError(f'unknown nlp_model: {nlp}')

	teacher.eval()
	teacher.requires_grad_(False)

	with torch.no_grad():
		classname = [name.replace("_", " ") for name in classname]
		templates_embedd = []
		for i in range(len(classname)):
			texts = [template.format(classname[i]) for template in templates] #format with class
			if nlp == 'clip':
				texts = clip.tokenize(texts).cuda() #tokenize
				class_embeddings = teacher.encode_text(texts)  # embed with text encoder
			else:
				class_embeddings = teacher.encode(texts)
				class_embeddings = torch.tensor(class_embeddings).cuda()

			templates_embedd.append(class_embeddings)
		templates_embedd = torch.stack(templates_embedd, dim=0).cuda()
		# templates_embedd = templates_embedd /templates_embedd.norm(dim=-1, keepdim=True)
	return templates_embedd


def main(args):

    # prepare training and testing dataloader
    norm = norm_dict[args.dataset]
    test_aug = transforms.Compose([transforms.Resize(int(args.image_size * 1.1)),
                                   transforms.CenterCrop(args.image_size),
                                   transforms.ToTensor(),
                                   norm])
    if args.test_aug_num >1:
        aug = transforms.Compose([transforms.RandomResizedCrop(args.image_size),
                                  # transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
                                  transforms.RandomHorizontalFlip(),
                                  transforms.ToTensor(),
                                  norm])
        test_aug = MultiTrans([test_aug] + [aug] * (args.test_aug_num - 1))


    test_dataset = DatasetWithTextLabel(args.dataset, test_aug, split='test')
    episode_sampler = EpisodeSampler(test_dataset.dataset.targets, args.test_episodes, args.way, args.shot + 15,fix_seed=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_sampler=episode_sampler, num_workers=6)


    test_class_idx = test_dataset.dataset.classes
    test_idx2text = test_dataset.idx2text
    test_classnames = [test_idx2text[idx] for idx in test_class_idx]
    test_text = prompt_embedd(test_classnames,args.nlp,['a photo of a {}.'])

    all_classnames = test_classnames # test glabels need add len(train_classnames)

    featdim = 384
    textdim = 512
    model = ProCANet(args,all_classnames, featdim,textdim)
    model = model.cuda()

    checkpoint = torch.load(args.init, map_location=f'cuda:{args.gpu}')
    keys_to_remove = ['img_model.head.weight', 'img_model.head.bias']
    for key in keys_to_remove:
        if key in checkpoint['state_dict']:
            del checkpoint['state_dict'][key]
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    # model.weight = torch.nn.Parameter(torch.tensor([ 2.07, 1.93,  1.79, 1.69], device="cuda:0"))

    model.eval()

    utils.log(f'========================test {args.shot} shot {args.test_episodes} episodes=================================')
    for _ in range(args.epochs):
        test_loss = 0.
        test_acc_list = []
        test_loss_imgs = 0.
        test_acc_imgs = 0.
        test_loss_texts = 0.
        test_acc_texts = 0.

        with torch.no_grad():
            for image, glabels in tqdm(test_loader):
                if args.test_aug_num > 1:
                    image = torch.cat(image,dim=0)
                image = image.cuda(args.gpu)  # way * (shot+15)
                glabels = glabels.cuda(args.gpu)
                glabels = glabels

                loss,acc, loss_img, acc_img, loss_text, acc_text = model(image, glabels, test_text)

                test_loss += loss.item()
                test_acc_list.append(acc)
                test_loss_imgs += loss_img
                test_acc_imgs += acc_img
                test_loss_texts += loss_text
                test_acc_texts += acc_text

        test_loss = test_loss / len(test_acc_list)
        m,h = utils.mean_confidence_interval(test_acc_list)

        utils.log(f'test |{test_loss:.4f}|{m:.4f}+-{h:.4f}|')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='SimpleFSL')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dataset', type=str, default='CIFAR-FS', choices=['miniImageNet', 'tieredImageNet', 'CIFAR-FS', 'FC100','CUB'])
    parser.add_argument('--image_size', type=int, default=224, choices=[224, 84])
    parser.add_argument('--aug', action='store_true', default=True)
    parser.add_argument('--rand_aug', action='store_true')
    parser.add_argument('--aug_support', type=int, default=1)
    parser.add_argument('--model', type=str, default='visformer-t', choices=['visformer-t', 'visformer-t-84','res'])
    parser.add_argument('--nlp', type=str, default='clip', choices=['clip', 'glove', 'mpnet'])
    parser.add_argument('--t', type=float, default=0.2)
    parser.add_argument('--optim', type=str, default='adamw', choices=['sgd', 'adamw'])
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=5e-2)
    parser.add_argument('--encoder_lr', type=float, default=1e-6)
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--text_length', type=int, default=20)

    parser.add_argument('--way', type=int, default=5)
    parser.add_argument('--shot', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--train_episodes', type=int, default=-1)
    parser.add_argument('--test_episodes', type=int, default=2000)
    parser.add_argument('--test_aug_num', type=int, default=1)

    parser.add_argument('--dropout', type=float, default=0.)
    parser.add_argument('--adaptor', type=str, default='linear', choices=['linear', 'mlp', 'bottle'])

    parser.add_argument('--comment', type=str, default='')
    parser.add_argument('--norm', action='store_true', default=False)

    parser.add_argument('--stage', type=int, default=4)

    parser.add_argument('--tgi', action='store_true', default=True)
    parser.add_argument('--adp_proto',action='store_true', default=False)
    parser.add_argument('--que_tgi',action='store_true',default=True)
    parser.add_argument('--del_text',action='store_true',default=False)
    parser.add_argument('--text_loss',action='store_true',default=False)

    parser.add_argument('--sg', action='store_true', default=False)
    parser.add_argument('--fusion', action='store_true', default=True)
    parser.add_argument('--feat',action='store_true',default=False)

    parser.add_argument('--alpha', type=float, default=0.3)

    parser.add_argument('--init', type=str,
                        default='/home/zit/DataDisk/23class/guopengfei/Myfewshot/meta-train/CIFAR-FS/ablation/CIFAR-FS_linear_all_5shot/max-va.pth')

    args = parser.parse_args()

    # ['miniImageNet', 'tieredImageNet', 'CIFAR-FS', 'FC100'])
    if args.dataset == 'FC100':
        args.delta = 60
    elif args.dataset == 'tieredImageNet':
        args.delta = 351
    else:
        args.delta = 64

    args.checkpoint_dir = os.path.dirname(args.init)

    if args.seed >= 0:
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True

    # checkpoint and tensorboard dir
    utils.set_log_path(args.checkpoint_dir)
    main(args)