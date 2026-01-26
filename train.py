import os
import argparse

import numpy as np
import random
import torch
import torch.utils.data
import torch.nn.functional as F
import yaml
from sentence_transformers import SentenceTransformer
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

from torch.cuda.amp import autocast , GradScaler

import clip
import utils

from model.model import ProCANet
from data.dataloader import EpisodeSampler, MultiTrans
from data.dataset import DatasetWithTextLabel
from data.randaugment import RandAugmentMC
from data.dataset import norm_dict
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
    train_aug = transforms.Compose([transforms.Resize(args.image_size),
                                    transforms.CenterCrop(args.image_size),
                                    transforms.RandomHorizontalFlip(),
                                    transforms.ToTensor(),
                                    norm])
    if args.aug:
        train_aug = transforms.Compose([transforms.RandomResizedCrop(args.image_size),
                                        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
                                        transforms.RandomHorizontalFlip(),
                                        transforms.ToTensor(),
                                        norm])
    if args.rand_aug:
        train_aug = transforms.Compose([transforms.RandomResizedCrop(args.image_size),
                                        RandAugmentMC(2, 10, args.image_size),
                                        transforms.ToTensor(),
                                        norm])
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

    train_dataset = DatasetWithTextLabel(args.dataset, train_aug, split='train')
    n_episodes = args.train_episodes
    if n_episodes == -1:
        n_episodes = int(len(train_dataset) / (args.way * (args.shot + 15)))

    episode_sampler = EpisodeSampler(train_dataset.dataset.targets,
                                     n_episodes,
                                     args.way,
                                     args.shot + 15, fix_seed=False)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_sampler=episode_sampler, num_workers=8)

    val_dataset = DatasetWithTextLabel(args.dataset, test_aug, split='val')
    episode_sampler = EpisodeSampler(val_dataset.dataset.targets, args.test_episodes, args.way, args.shot + 15)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_sampler=episode_sampler, num_workers=8)

    train_class_idx = train_dataset.dataset.classes
    train_idx2text = train_dataset.idx2text
    train_classnames = [train_idx2text[idx] for idx in train_class_idx]

    val_class_idx = val_dataset.dataset.classes
    val_idx2text = val_dataset.idx2text
    val_classnames = [val_idx2text[idx] for idx in val_class_idx]

    train_text = prompt_embedd(train_classnames,args.nlp,['a photo of a {}.'])
    val_text = prompt_embedd(val_classnames,args.nlp,['a photo of a {}.'])

    all_classnames = train_classnames + val_classnames # test glabels need add len(train_classnames)

    featdim = 384
    text_dim = 512
    model = ProCANet(args, all_classnames, featdim, text_dim)
    model = model.cuda()

    optim_params_id = [id(param) for param in model.img_model.parameters()]

    optim_params = [param for param in model.parameters() if id(param) in optim_params_id]
    other_params = [param for param in model.parameters() if id(param) not in optim_params_id]

    optimizer = torch.optim.AdamW([{'params':optim_params, 'lr':args.encoder_lr},
                                   {'params':other_params, 'lr':args.lr}])

    if args.init:
        checkpoint = torch.load(args.init, map_location=f'cuda:{args.gpu}')
        keys_to_remove = ['head.weight', 'head.bias']
        for key in keys_to_remove:
            if key in checkpoint['state_dict']:
                del checkpoint['state_dict'][key]
        model.img_model.load_state_dict(checkpoint['state_dict'], strict=False)

    if args.initaltest:
        model.eval()
        val_loss = 0.
        test_acc_list = []
        val_loss_imgs = 0.
        val_acc_imgs = 0.
        val_loss_texts = 0.
        val_acc_texts = 0.

        with torch.no_grad():
            for image, glabels in val_loader:
                if args.test_aug_num > 1:
                    image = torch.cat(image,dim=0)
                image = image.cuda(args.gpu)  # way * (shot+15)
                glabels = glabels.cuda(args.gpu)

                loss,acc, loss_img, acc_img, loss_text, acc_text = model(image, glabels,val_text)

                val_loss += loss.item()
                test_acc_list.append(acc)
                val_loss_imgs += loss_img
                val_acc_imgs += acc_img
                val_loss_texts += loss_text
                val_acc_texts += acc_text
        val_acc = sum(test_acc_list) / len(test_acc_list)
        val_loss = val_loss / len(test_acc_list)
        val_loss_imgs = val_loss_imgs / len(test_acc_list)
        val_acc_imgs = val_acc_imgs / len(test_acc_list)
        val_loss_texts = val_loss_texts / len(test_acc_list)
        val_acc_texts = val_acc_texts / len(test_acc_list)
        utils.log(f'Inital val |{val_loss:.4f}|{val_acc:.4f}|, |{val_loss_imgs:.4f}|{val_acc_imgs:.4f}| '
                  f'|{val_loss_texts:.4f}|{val_acc_texts:.4f}|')
    timer_used = utils.Timer()
    timer_epoch = utils.Timer()
    max_acc = 0.
    max_epoch = 0
    scalar = GradScaler()
    for epoch in range(1, args.epochs+1):
        timer_epoch.s()

        train_loss_imgs = 0.
        train_acc_imgs = 0.
        train_loss_texts = 0.
        train_acc_texts = 0.
        val_loss_imgs = 0.
        val_acc_imgs = 0.
        val_loss_texts = 0.
        val_acc_texts = 0.
        train_loss = 0.
        val_loss = 0.
        train_acc_list = []
        test_acc_list = []

        # ============================train======================#
        model.train()
        for image, glabels in train_loader:
            image = image.cuda()
            glabels = glabels.cuda()

            if args.amp:
                with torch.cuda.amp.autocast():
                    loss, acc, loss_img, acc_img, loss_text, acc_text = model(image,glabels,train_text)
                    scalar.scale(loss).backward()
                    scalar.step(optimizer)
                    optimizer.zero_grad()  
                    scalar.update()
            else:
                loss,acc, loss_img, acc_img, loss_text, acc_text = model(image, glabels,train_text)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item()
            train_loss_imgs +=loss_img
            train_acc_imgs += acc_img
            train_loss_texts += loss_text
            train_acc_texts += acc_text
            train_acc_list.append(acc)

        #train result record
        train_acc = sum(train_acc_list) / len(train_acc_list)
        train_loss = train_loss / len(train_acc_list)

        train_loss_imgs = train_loss_imgs / len(train_acc_list)
        train_acc_imgs = train_acc_imgs / len(train_acc_list)
        train_loss_texts = train_loss_texts / len(train_acc_list)
        train_acc_texts = train_acc_texts / len(train_acc_list)
        writer.add_scalars('epoch', {'train_loss': train_loss}, epoch)
        writer.add_scalars('epoch', {'train_acc': train_acc}, epoch)

        #==========================val=====================#
        model.eval()
        if epoch >= 0:
            with torch.no_grad():
                for image, glabels in val_loader:
                    if args.test_aug_num > 1:
                        image = torch.cat(image, dim=0)
                    image = image.cuda(args.gpu)  # way * (shot+15)
                    glabels = glabels.cuda(args.gpu)

                    loss,acc, loss_img, acc_img, loss_text, acc_text = model(image, glabels,val_text)
                    val_loss += loss.item()
                    test_acc_list.append(acc)
                    val_loss_imgs += loss_img
                    val_acc_imgs += acc_img
                    val_loss_texts += loss_text
                    val_acc_texts += acc_text

            # test result record
            val_acc = sum(test_acc_list) / len(test_acc_list)
            val_loss = val_loss / len(test_acc_list)
            val_loss_imgs = val_loss_imgs / len(test_acc_list)
            val_acc_imgs = val_acc_imgs / len(test_acc_list)
            val_loss_texts = val_loss_texts / len(test_acc_list)
            val_acc_texts = val_acc_texts / len(test_acc_list)

            writer.add_scalars('epoch', {'val_acc':val_acc}, epoch)
            writer.add_scalars('epoch', {'val_loss': val_loss}, epoch)

        # used time and total times predict
        t_epoch = timer_epoch.measure()
        t_used = timer_used.measure()
        t_estimate = utils.time2str(t_used * args.epochs / epoch)
        t_used = utils.time2str(t_used)
        t_epoch = utils.time2str(t_epoch)

        #==================log=================
        utils.log(f'epoch {epoch}, train |{train_loss:.4f}|{train_acc:.4f}|, |{train_loss_imgs:.4f}|{train_acc_imgs:.4f}| '
                  f'|{train_loss_texts:.4f}'
                  f'|{train_acc_texts:.4f}| val |{val_loss:.4f}|{val_acc:.4f}|, |{val_loss_imgs:.4f}|{val_acc_imgs:.4f}| '
                  f'|{val_loss_texts:.4f}'
                  f'|{val_acc_texts:.4f}|, {t_epoch} {t_used}/{t_estimate}')

        save_obj = {
            'file': __file__,
            'epoch': epoch,
            'state_dict': model.state_dict(),
        }

        torch.save(save_obj, os.path.join(args.checkpoint_dir, 'epoch-last.pth'))
        if val_acc > max_acc:
            max_acc = val_acc
            torch.save(save_obj, os.path.join(args.checkpoint_dir, 'max-va.pth'))
            m, h = utils.mean_confidence_interval(test_acc_list)
            utils.log(f'max_va {m:.4f}+-{h:.4f} epoch,save epoch {epoch}')
            max_epoch = epoch

### final test

    checkpoint = torch.load(os.path.join(args.checkpoint_dir, 'max-va.pth'), map_location=f'cuda:{args.gpu}')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    test_dataset = DatasetWithTextLabel(args.dataset, test_aug, split='test')
    episode_sampler = EpisodeSampler(test_dataset.dataset.targets, 2000, args.way, args.shot + 15,fix_seed=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_sampler=episode_sampler, num_workers=8)

    test_class_idx = test_dataset.dataset.classes
    test_idx2text = test_dataset.idx2text
    test_classnames = [test_idx2text[idx] for idx in test_class_idx]
    test_text = prompt_embedd(test_classnames,args.nlp,['a photo of a {}.'])

    for _ in range(args.test_epoch):
        test_loss_imgs = 0.
        test_acc_imgs = 0.
        test_loss_texts = 0.
        test_acc_texts = 0.
        test_loss = 0.
        test_acc_list = []
        with torch.no_grad():
            for image, glabels in test_loader:
                if args.test_aug_num > 1:
                    image = torch.cat(image, dim=0)
                image = image.cuda(args.gpu)  # way * (shot+15)
                glabels = glabels.cuda(args.gpu)

                loss, acc, loss_img, acc_img, loss_text, acc_text = model(image, glabels,test_text)
                test_loss += loss.item()
                test_acc_list.append(acc)
                test_loss_imgs += loss_img
                test_acc_imgs += acc_img
                test_loss_texts += loss_text
                test_acc_texts += acc_text

        test_loss = test_loss / len(test_acc_list)
        m, h = utils.mean_confidence_interval(test_acc_list)
        utils.log(f'test |{test_loss:.4f}|{m:.4f}+-{h:.4f}|')

    # # test result record

    utils.log(f'max_val epoch: {max_epoch}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='ProCANet')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dataset', type=str, default='miniImageNet', choices=['miniImageNet', 'tieredImageNet', 'CIFAR-FS', 'FC100'])
    parser.add_argument('--image_size', type=int, default=224, choices=[224, 84])
    parser.add_argument('--aug', action='store_true', default=True)
    parser.add_argument('--rand_aug', action='store_true',default=False)
    parser.add_argument('--model', type=str, default='visformer-t', choices=['visformer-t', 'visformer-t-84'])
    parser.add_argument('--t', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=5e-2)
    parser.add_argument('--encoder_lr', type=float, default=1e-6)
    parser.add_argument('--init', type=str, default='')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--text_length', type=int, default=20)

    parser.add_argument('--way', type=int, default=5)
    parser.add_argument('--shot', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--train_episodes', type=int, default=200)
    parser.add_argument('--test_epoch', type=int, default=10)
    parser.add_argument('--test_episodes', type=int, default=2000)

    parser.add_argument('--test_freq', type=int, default=1)
    parser.add_argument('--test_aug_num', type=int, default=1)
    parser.add_argument('--initaltest',type=int, default=0)
    parser.add_argument('--comment', type=str, default='')
    parser.add_argument('--stage', type=int, default=4)
    parser.add_argument('--nlp', type=str, default='clip')

    parser.add_argument('--text_loss',action='store_true',default=False)


    args = parser.parse_args()
    from datetime import datetime
    now = datetime.now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")

    now_str = now_str.replace(" ", "_")

    args.init = f'checkpoint/{args.dataset}.pth'
    args.tip =  f'{args.dataset}_{args.comment}_{args.shot}shot_{now_str}'
    args.checkpoint_dir = 'meta-train/' + args.dataset +'/' + args.exp + '/' + args.tip + '/'

    if args.seed >= 0:
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = False

    # checkpoint and tensorboard dir
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    utils.set_log_path(args.checkpoint_dir)
    writer = SummaryWriter(os.path.join(args.checkpoint_dir, 'tensorboard'))

    args_dict = vars(args)
    with open(os.path.join(args.checkpoint_dir, 'config.yaml'), 'w') as file:
        yaml.dump(args_dict, file)

    main(args)