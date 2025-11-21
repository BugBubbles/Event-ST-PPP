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


class EMVelocityEstimator(Estimator):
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

        self.l = torch.tensor(3).to(device)
        self.pi_beta = self.l.new_tensor(0.7).detach()
        self.pi_poisson = 1 - self.pi_beta
        self.gamma_beta = self.l.new_ones([self.height + 2 * self.padding, self.width + 2 * self.padding]).detach()
        self.gamma_poisson = torch.full_like(self.gamma_beta, 1e-8).detach()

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

    def optimization(self, init_poses, events_tensor, device, r, q):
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
                loss, _ = self.loss_func(poses, events_tensor, (self.pi_beta, self.pi_poisson), (self.gamma_beta, self.gamma_poisson), self.l, r, q)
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
            warped_events_batch = self.warp_event(poses, events_tensor)
            frame = self.events2frame(warped_events_batch, fixed_size = self.fixed_size, padding = self.padding)
            for it in range(iters):
                (self.pi_beta, self.pi_poisson), (self.gamma_beta, self.gamma_poisson), _, _ = self.expection_maximization(frame.abs(), (self.pi_beta, self.pi_poisson), self.l, r, q)
        else:
            print("The optimizer is not supported.")

        best_poses = best_poses.cpu().detach().numpy()
        print('[Final Result]\tloss: {:.12f}\tposes: {} @ {}'.format(min_loss, best_poses, best_it))
        if device == torch.device('cuda:0'):
            torch.cuda.empty_cache()
        return best_poses, min_loss
    
    def loss_func(self, x, events_batch, pi, gamma, l, *args):
        warped_events_batch = self.warp_event(x, events_batch)
        frame = self.events2frame(warped_events_batch, fixed_size = self.fixed_size, padding = self.padding)
        frame = convGaussianFilter(frame)
        return self.loss(frame.abs(), pi, gamma, l, *args)
    
    def loss(self, iwe, pi, gamma, l, *args):
        r, beta = torch.tensor(args)
        beta_map = (iwe + r).lgamma() + r * (beta).log() - (iwe + 1.).lgamma() - (r).lgamma() - (iwe + r) * (beta + 1).log() + pi[0].log()
        poisson_map = iwe * l.log() - l - (iwe + 1.).lgamma() + pi[1].log()
        map = gamma[0] * beta_map + gamma[1] * poisson_map
        l1 = map[0,:,:].sum()/iwe[0,:,:].sum()
        l2 = map[1,:,:].sum()/iwe[1,:,:].sum()
        loss = -(l1 + l2)
        return loss, -map.sum(0)
    
    def expection_maximization(self, iwe, pi, l, *args):
        r, beta = torch.tensor(args)
        I = iwe.detach().clone()
        beta_map = torch.exp((I + r).lgamma() + r * (beta).log() - (I + 1.).lgamma() - (r).lgamma() - (I + r) * (beta + 1).log()) * pi[0]
        poisson_map = torch.exp(I * l.log() - l - (I + 1.).lgamma()) * pi[1]
        gamma_beta = beta_map / (beta_map + poisson_map + 1e-10)
        gamma_poisson = 1 - gamma_beta
        pi_beta = gamma_beta.mean()
        pi_poisson = gamma_poisson.mean()
        l = (I * gamma_poisson).sum() / (gamma_poisson.sum() + 1e-10)
        # # q
        q = r*gamma_beta.sum() / (r*gamma_beta.sum() + (I * gamma_beta).sum() + 1e-10)
        return (pi_beta, pi_poisson), (gamma_beta, gamma_poisson), l, q
    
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