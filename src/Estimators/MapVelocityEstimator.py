import numpy as np
import time
from math import inf, nan
from copy import deepcopy
import os
from Estimators.Estimator import Estimator
from visualize.visualize import plot_img_map 
from utils.load import load_dataset
import torch
from torch import optim
from utils.utils import *


class MapVelocityEstimator(Estimator):
    def __init__(self, dataset, dataset_path, sequence, Ne, overlap=0, fixed_size = True, padding = 100,
                    optimizer = 'Adam', optim_kwargs = None, lr = 0.05, lr_step = 250, lr_decay = 0.1, iters = 250
                    ) -> None:
        LUT, events_set, height, width, fx, fy, px, py = load_dataset(dataset, dataset_path, sequence)
        super().__init__(height, width, fx, fy, px, py, events_set, LUT)
        self.Ne = Ne
        self.sequence = sequence
        self.overlap = overlap
        self.fixed_size = fixed_size
        self.padding = padding
        self.estimated_val = []
        self.img = []
        self.map = []
        self.time_record = []
        self.count = 1
        self.optimizer_name = optimizer
        self.optim_kwargs = optim_kwargs
        self.lr = lr
        self.lr_step = lr_step
        self.lr_decay = lr_decay
        self.iters = iters
        print("Sequence: {}".format(sequence))

    @timer
    def __call__(self, save_filepath, *args, count = 1, save_figs = True, use_prev = True) -> None:
        Ne = self.Ne
        overlap = self.overlap
        para0 = np.array([0, 0, 0])
        self.count = count

        device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu') 
        self.LUT = torch.from_numpy(self.LUT).float().to(device)

        self.p = torch.tensor([0.4, 0.6]).float().to(device)
        self.p_trans = torch.tensor([[0.8, 0.2], [0.2, 0.8]]).float().to(device)
        while True:
            start_time = time.time()

            if overlap:
                events_batch = deepcopy(self.events_set[int(Ne * (self.count - 1) * overlap): int(Ne + Ne * (self.count - 1) * overlap)])
            else:
                events_batch = deepcopy(self.events_set[Ne * (self.count - 1): Ne * self.count])

            if len(events_batch) < Ne:
                break

            t_ref = events_batch[0][0]
            t_end = events_batch[-1][0]

            events_tensor = torch.from_numpy(events_batch).float().to(device)

            events_tensor = undistortion(events_tensor, self.LUT, t_ref)
            print('{}: {}'.format(self.count, t_ref))

            res, loss = self.optimization(para0,  events_tensor, device, *args)
            self.estimated_val.append(np.append([self.count, t_ref, t_end, loss], res))

            # update new initial guess for next frame
            if use_prev:
                para0 = res
            if save_figs:
                img_path = os.path.join('output', self.sequence)
                _, _, img_0, map_0 = self.calResult(events_tensor, np.array([0. ,0. ,0.]), *args, warp = False, fixed_size = False, padding = 50)
                _, _, img_1, map_1 = self.calResult(events_tensor, res, *args, warp=True, fixed_size=False, padding = 50)
                clim = 4 if 'shapes' not in self.sequence else 10
                cb_max = 8 if 'shapes' not in self.sequence else 20
                plot_img_map([img_0, img_1],[map_0, map_1], clim, cb_max, filepath = img_path, save=True)

            self.count += 1
            duration = time.time() - start_time
            print("Duration:{}s\n".format(duration))
            np.savetxt(save_filepath, np.array(self.estimated_val), fmt=[
                '%d', '%.9f', '%.9f', '%.9f', '%.9f', '%.9f', '%.9f'], delimiter=' ')

    def optimization(self, init_poses, events_tensor, device, *args):
        # initializing local variables for class atrributes
        optimizer_name = self.optimizer_name
        optim_kwargs = self.optim_kwargs
        lr = self.lr
        lr_step = self.lr_step
        lr_decay = self.lr_decay
        iters = self.iters
        if not optim_kwargs:
            optim_kwargs = dict()
        if lr_step <= 0:
            lr_step = max(1, iters)
        
        # preparing data and prameters to be trained
        if init_poses is None:
            init_poses = np.zeros(3, dtype=np.float32)
        
        poses = torch.from_numpy(init_poses.copy()).float().to(device)
        poses.requires_grad = True

        # initializing optimizer
        optimizer = optim.__dict__[optimizer_name]([poses],lr =lr, **optim_kwargs)
        scheduler = optim.lr_scheduler.StepLR(optimizer, lr_step, lr_decay)
        print_interval = 10
        min_loss = inf
        best_poses = poses
        best_it = 0
        # optimization process
        if optimizer_name == 'Adam':
            for it in range(iters):
                optimizer.zero_grad()
                poses_val = poses.cpu().detach().numpy()
                if nan in poses_val:
                    print("nan in the estimated values, something wrong takes place, please check!")
                    exit()
                loss = self.loss_func(poses, events_tensor, *args)
                if it == 0:
                    print('[Initial]\tloss: {:.12f}\tposes: {}'.format(loss.item(), poses_val))
                elif (it + 1) % print_interval == 0:
                    print('[Iter #{}/{}]\tloss: {:.12f}\tposes: {}'.format(it + 1, iters, loss.item(), poses_val))
                if loss < min_loss:
                    best_poses = poses
                    min_loss = loss.item()
                    best_it = it
                try:
                    loss.backward()
                except Exception as e:
                    print(e)
                    return poses_val, loss.item()
                optimizer.step()
                scheduler.step()
            events_tensor = self.warp_event(poses, events_tensor)
            frame = self.events2frame(events_tensor, fixed_size = self.fixed_size, padding = self.padding)
            p = frame.ne(0).any(0).sum().float() / frame[0].numel()
            p = torch.stack([1 - p, p])
            self.p = p * self.p_trans @ self.p
            self.p /= self.p.sum()
        else:
            print("The optimizer is not supported.")

        best_poses = best_poses.cpu().detach().numpy()
        print('[Final Result]\tloss: {:.12f}\tposes: {} @ {}'.format(min_loss, best_poses, best_it))
        if device == torch.device('cuda:0'):
            torch.cuda.empty_cache()
        return best_poses, min_loss
    
    def loss_func(self, x, events_batch, *args):
        warped_events_batch = self.warp_event(x, events_batch)
        device = warped_events_batch.device

        # # 计算像素相关性惩罚项
        # warped_events_batch_np = warped_events_batch.detach().cpu().numpy()
        # # 不分极性处理
        # neighbors_list = self.find_static_event_neighbors(warped_events_batch_np
        # , k_neighbors=4, radius=None)
        # # --- 预处理邻居索引对到GPU Tensor ---
        # source_indices = []
        # target_indices = []
        # for k, neighbors_of_k in enumerate(neighbors_list):
        #     for j in neighbors_of_k:
        #         if k < j: # 确保每对只处理一次
        #             source_indices.append(k)
        #             target_indices.append(j)

        # if source_indices:
        #     neighbor_indices_tensor = torch.tensor([source_indices, target_indices], dtype=torch.long, device=device)
        # else:
        #     neighbor_indices_tensor = torch.empty((2, 0), dtype=torch.long, device=device)
        # regularization_loss = self.event_distance_smooth_loss(warped_events_batch[:,1:3], neighbor_indices_tensor)

        # # 分极性处理
        # pos_warped_events_batch = warped_events_batch_np[warped_events_batch_np[:, 3] == 1]
        # pos_weight = len(pos_warped_events_batch) / warped_events_batch.shape[0]
        # pos_neighbors_list = self.find_static_event_neighbors(pos_warped_events_batch, k_neighbors=4, radius=None)
        # # --- 预处理邻居索引对到GPU Tensor ---
        # pos_source_indices = []
        # pos_target_indices = []
        # for k, neighbors_of_k in enumerate(pos_neighbors_list):
        #     for j in neighbors_of_k:
        #         if k < j: # 确保每对只处理一次
        #             pos_source_indices.append(k)
        #             pos_target_indices.append(j)

        # if pos_source_indices:
        #     pos_neighbor_indices_tensor = torch.tensor([pos_source_indices, pos_target_indices], dtype=torch.long, device=device)
        # else:
        #     pos_neighbor_indices_tensor = torch.empty((2, 0), dtype=torch.long, device=device)
        
        # pos_regularization_loss = self.event_distance_smooth_loss(torch.from_numpy(pos_warped_events_batch[:,1:3]).to(device), pos_neighbor_indices_tensor)

        # neg_warped_events_batch = warped_events_batch_np[warped_events_batch_np[:, 3] == 0]
        # neg_weight = 1- pos_weight
        # neg_neighbors_list = self.find_static_event_neighbors(neg_warped_events_batch, k_neighbors=4, radius=None)
        # # --- 预处理邻居索引对到GPU Tensor ---
        # neg_source_indices = []
        # neg_target_indices = []
        # for k, neighbors_of_k in enumerate(neg_neighbors_list):
        #     for j in neighbors_of_k:
        #         if k < j: # 确保每对只处理一次
        #             neg_source_indices.append(k)
        #             neg_target_indices.append(j)

        # if neg_source_indices:
        #     neg_neighbor_indices_tensor = torch.tensor([neg_source_indices, neg_target_indices], dtype=torch.long, device=device)
        # else:
        #     neg_neighbor_indices_tensor = torch.empty((2, 0), dtype=torch.long, device=device)
        
        # neg_regularization_loss = self.event_distance_smooth_loss(torch.from_numpy(neg_warped_events_batch[:,1:3]).to(device), neg_neighbor_indices_tensor)
        # regularization_loss = pos_weight * pos_regularization_loss + neg_weight * neg_regularization_loss


        chunck_size = len(warped_events_batch) // 500
        frame = self.events2frame_gaussain(warped_events_batch, chunck_size)
        # frame = self.events2frame(warped_events_batch, fixed_size = self.fixed_size, padding = self.padding)
        # frame = convGaussianFilter(frame)

        # MAP loss
        # loss_pos = -frame * log_lamb + log_lamb.exp() + frame.add(1).lgamma()
        # loss = loss_pos.sum() / frame.sum()
        # zero-inflated NB loss
        # loss = self.zero_NB(frame.abs(), *args)[0]
        # total variation loss
        # loss = self.loss_tv(frame.abs())
        unfolded_0 = torch.nn.functional.unfold(frame[0, None].unsqueeze(0), kernel_size=3, padding=1)
        unfolded_1 = torch.nn.functional.unfold(frame[1, None].unsqueeze(0), kernel_size=3, padding=1)
        loss, _ = self.poisson(frame.abs(), *args)
        # 每个像素与其8邻域其他像素差值之和
        cnt_pixels = unfolded_0.size(1)
        center_pixels = torch.cat([unfolded_0[:, cnt_pixels // 2], unfolded_1[:, cnt_pixels // 2]], dim=0)
        neighbor_pixels = torch.cat((unfolded_0[:, : cnt_pixels // 2], unfolded_0[:, cnt_pixels // 2 + 1:], 
                                     unfolded_1[:, : cnt_pixels // 2], unfolded_1[:, cnt_pixels // 2 + 1:]), 
                                     dim=1).view(2, cnt_pixels - 1, -1)
        
        # self designed loss
        # loss = self.zero_fit(frame.abs(), l=1.5)[0]
        regularization_loss = (neighbor_pixels - center_pixels.unsqueeze(1)).abs().sum(1)[center_pixels.ne(0)].mean()
        total_loss = loss + 0.1 * regularization_loss
        return total_loss
    
    def zero_NB(self, iwe, *args):
        r, beta = torch.tensor(args)
        map = (iwe + r).lgamma() + r * (beta).log() - (iwe + 1.).lgamma() - (r).lgamma() - (iwe + r) * (beta + 1)
        map[iwe == 0] = (map[iwe == 0].exp() * self.p[1] + self.p[0]).log()
        map[iwe != 0] = map[iwe != 0] + self.p[1].log()
        l1 = map[0,:,:].sum()/iwe[0,:,:].sum()
        l2 = map[1,:,:].sum()/iwe[1,:,:].sum()
        loss = -(l1 + l2)
        return loss, -map.sum(0)
    
    def zero_fit(self, iwe, l):
        map = self.fit_loss(iwe, l)
        l1 = map[0,:,:].sum()/iwe[0,:,:].sum()
        l2 = map[1,:,:].sum()/iwe[1,:,:].sum()
        loss = -(l1 + l2)
        return loss, -map.sum(0)
    def loss_tv(self, iwe):
        loss = torch.gradient(iwe, dim=(1, 2))
        l1 = loss[0].abs().mean()
        l2 = loss[1].abs().mean()
        return 1/l1 + 1/l2
    def fit_loss(self, x, l):
        return (l/(2*l**2 - 6*l + 6) *(l*l*x**2 + (2*l-3*l*l)*x + 2*l*l-3*l+2)).log() - l*x
    
    def calResult(self, events_batch, para, *args,  warp = True, cal_loss = True, fixed_size = False, padding = 0):
        device = events_batch.device
        poses = torch.from_numpy(para).float().to(device)
        with torch.no_grad():
            if warp:
                warped_events_batch = self.warp_event(poses, events_batch)
            else:
                point_3d = self.events_form_3d_points(events_batch)
                warped_x, warped_y = self.events_back_project(point_3d)
                warped_events_batch = torch.stack((events_batch[:, 0], warped_x, warped_y, events_batch[:, 3]), dim=1)

            frame = self.events2frame(warped_events_batch, fixed_size = fixed_size, padding = padding)
            frame = convGaussianFilter(frame)
            img = frame.sum(axis=0).cpu().detach().numpy()

            if cal_loss:
                loss, map = self.loss_func(frame.abs(), *args)
                loss = loss.item()
                map = map.cpu().detach().numpy()

            else:
                loss = 0
                map = 0

            torch.cuda.empty_cache()

        return frame, loss, img, map