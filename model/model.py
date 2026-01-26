import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
import utils
from backbone.visformer import visformer_tiny
from argparse import Namespace




class ProCANet(nn.Module):
	def __init__(self, args: Namespace, classname, featdim, textdim=512):
		super(ProCANet, self).__init__()
		self.img_model = visformer_tiny(drop_rate=args.dropout, num_classes=1, pool=False)
		self.adaptor_list = nn.ModuleList([nn.Linear(textdim, 384) for _ in range(args.stage)])
		self.adaptor1 = nn.Linear(textdim, 384, bias=True)
		self.weight = nn.Parameter((1 / args.stage) * torch.ones(args.stage))
		self.fusion_weight = nn.Parameter(torch.ones(args.stage - 1))
		self.text_scale = nn.Parameter(torch.tensor(2.0) * torch.ones(args.stage))
		self.que_scale = nn.Parameter(torch.tensor(2.0))
		self.scale = nn.Parameter(torch.tensor(1.0))
		self.args = args
		self.way = args.way
		self.shot = args.shot
		self.label = torch.arange(self.way, device='cuda').unsqueeze(1).expand(self.way, 15).reshape(-1)

	def forward(self, data, glabels, text):
		text = F.normalize(text[glabels], dim=-1)
		text = text.view(self.way, self.shot + 15, -1).transpose(0, 1)[0].squeeze()

		text_list = torch.stack([layer(text) for layer in self.adaptor_list])

		data = self.img_model.Stage_forward(data, num_stage=self.args.stage)
		if not self.training and self.args.test_aug_num > 1:
			s, _, c, h, w = data.shape
			data = data.view(s, self.args.test_aug_num, -1, c, h, w).mean(1)

		s, b, c, h, w = data.size()
		# [Stage, Way, Shot, C, HW]
		sup = data.view(s, self.way, -1, c, h, w)[:, :, :self.shot].flatten(4)
		que = data.view(s, self.way, -1, c, h, w)[:, :, self.shot:].flatten(4)

		# [S, Way, Shot, HW, C]
		sup = sup.permute(0, 1, 2, 4, 3)
		# [S, Way*QShot, HW, C]
		que = que.permute(0, 1, 2, 4, 3).reshape(s, -1, h * w, c)

		text_loss = torch.tensor(0., device='cuda')
		text_acc = torch.tensor(0., device='cuda')
		if self.args.text_loss:
			q_mean = F.normalize(que.mean(2), dim=-1)  # [S, B, C]
			t_norm = F.normalize(text_list, dim=-1)  # [S, W, C]

			text_logits = torch.matmul(q_mean, t_norm.transpose(1, 2))

			for i in range(len(text_logits)):
				text_loss = text_loss + F.cross_entropy(text_logits[i] / 0.2, self.label)
				text_acc = text_acc + utils.compute_acc(text_logits[i], self.label)
			text_loss = text_loss / s
			text_acc = text_acc / s

		# Sup: [S, W, K, HW, C], Text: [S, W, C]
		sup_norm = F.normalize(sup, dim=-1)
		text_norm = F.normalize(text_list, dim=-1)

		# Text: [S, W, 1, 1, C]
		t_expand = text_norm.unsqueeze(2).unsqueeze(2)
		sim_mat = (sup_norm * t_expand).sum(dim=-1) + 1.0
		sim_mat = sim_mat / sim_mat.mean(dim=-1, keepdim=True)
		sim_mat = sim_mat * self.text_scale.view(-1, 1, 1, 1)
		sim_mat = F.softmax(sim_mat, dim=-1)
		sup = sup * sim_mat.unsqueeze(-1)
		sup_mean = sup.mean(3).mean(2)

		proto_list = F.normalize(sup_mean, dim=-1)
		fw = F.softmax(self.fusion_weight, dim=-1)
		residual = torch.matmul(proto_list[1:].permute(1, 2, 0), fw.unsqueeze(-1)).squeeze(-1)
		proto = proto_list[0] + residual
		q_res = torch.matmul(que[1:].permute(1, 2, 3, 0), fw.unsqueeze(-1)).squeeze(-1)
		que_token = que[0] + q_res

		proto = F.normalize(proto, dim=-1) + self.adaptor1(text)
		q_vec = F.normalize(que_token.mean(1), dim=-1)
		p_vec = F.normalize(self.adaptor1(text), dim=-1)
		text_logits_2 = torch.matmul(q_vec, p_vec.t())
		text_acc_2 = utils.compute_acc(text_logits_2, self.label)

		p_norm = F.normalize(proto, dim=-1)
		q_norm = F.normalize(que_token, dim=-1)
		sim_mat = torch.matmul(q_norm, p_norm.t()).permute(0, 2, 1) + 1.0
		sim_mat = sim_mat / sim_mat.mean(dim=-1, keepdim=True)
		sim_mat = sim_mat * self.que_scale
		sim_mat = F.softmax(sim_mat, dim=-1)
		que_expand_token = que_token.unsqueeze(1) * sim_mat.unsqueeze(-1)
		que_expand = F.normalize(que_expand_token.mean(2), dim=-1)  # [B, W, C]
		proto_expand = F.normalize(proto.unsqueeze(0).expand(que_expand.size(0), -1, -1), dim=-1)

		logits = (proto_expand * que_expand).sum(dim=-1) * 5.0
		loss = F.cross_entropy(logits, self.label)
		total_loss = loss + 0.0 * text_loss
		acc = utils.compute_acc(logits, self.label)

		return total_loss, acc, loss, 0., text_loss, text_acc_2
