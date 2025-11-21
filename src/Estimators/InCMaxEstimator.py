from math import *
from Estimators.VelocityEstimator import VelocityEstimator
from utils.utils import *
from visualize.visualize import *
from kornia.filters import sobel


class InCMaxVelocityEstimator(VelocityEstimator):
    def __init__(self, dataset, dataset_path, sequence, Ne, overlap=0, fixed_size = False, padding = 0,
                    optimizer = 'Adam', optim_kwargs = None, lr = 0.01, lr_step = 80, lr_decay = 0.1, iters = 80, low_cut_ratio=0.15, image_dim=(240,180)
                ) -> None:
        super().__init__(   dataset, 
                            dataset_path, 
                            sequence, 
                            Ne, 
                            overlap, 
                            fixed_size, 
                            padding, 
                            optimizer, 
                            optim_kwargs, 
                            lr, 
                            lr_step, 
                            lr_decay, 
                            iters)
        self.method = "se-cmax"
        # w, h = image_dim
        # w = int(w + 2 * padding)
        # h = int(h + 2 * padding)
        # # 确定中心点
        # cy, cx = w // 2, h // 2
        # # 确定截止半径
        # shortest_side = min(h, w)
        # cutoff_radius = low_cut_ratio * shortest_side / 2.0

        # # 使用meshgrid生成坐标网格
        # y = torch.arange(w).view(1, -1).expand(h, w).float()
        # x = torch.arange(h).view(-1, 1).expand(h, w).float()
        # # 创建一个以(cy, cx)为中心的距离模板
        # distance_grid = torch.hypot(y - cy, x - cx)
        # ## 理想高通，空间域上产生振铃效应
        # # high_pass_mask = distance_grid.gt(cutoff_radius)
        # ## 高斯滤波器，平滑振铃效应
        # self.high_pass_mask = 1 - torch.exp(-distance_grid.pow(2).div(2 * cutoff_radius**2))

    def loss_func(self, x, events_batch, *args) -> torch.Tensor:     
        warped_events_batch = self.warp_event(x, events_batch)   
        frame = self.events2frame(warped_events_batch, fixed_size = self.fixed_size, padding = self.padding)
        frame = convGaussianFilter(frame)
        # return self.spectral_energy(frame)
        # 获取每个像素8邻域内的其余像素，并按顺序排列，不要使用循环
        unfolded_0 = torch.nn.functional.unfold(frame[0, None].unsqueeze(0), kernel_size=3, padding=1)
        unfolded_1 = torch.nn.functional.unfold(frame[1, None].unsqueeze(0), kernel_size=3, padding=1)
        loss, _ = self.poisson(frame.abs(), *args)
        # 每个像素与其8邻域其他像素差值之和
        cnt_pixels = unfolded_0.size(1)
        center_pixels = torch.cat([unfolded_0[:, cnt_pixels // 2], unfolded_1[:, cnt_pixels // 2]], dim=0)
        neighbor_pixels = torch.cat((unfolded_0[:, : cnt_pixels // 2], unfolded_0[:, cnt_pixels // 2 + 1:], 
                                     unfolded_1[:, : cnt_pixels // 2], unfolded_1[:, cnt_pixels // 2 + 1:]), 
                                     dim=1).view(2, cnt_pixels - 1, -1)
        # 高斯平滑项
        # regular = 0.1 * (neighbor_pixels - center_pixels.unsqueeze(1)).pow(2).sum(1)[center_pixels.ne(0)].mean()
        # 指数分布平滑项
        # center_pixels = center_pixels.detach().clone()
        # regular = 0.01 * (neighbor_pixels - center_pixels.unsqueeze(1)).abs().pow(1.5).sum(1)[center_pixels.ne(0)].mean()
        # 对比度平滑项
        regular = -1.6 * self.variance(frame.abs().sum(0))[0]
        return loss + regular
    
    # def spectral_energy(self, frame, *wargs):
    #     warped_img = sobel(frame[None, None]).squeeze()
    #     fft_result = torch.fft.fft2(warped_img, dim=(-2, -1))
    #     shifted_fft = torch.fft.fftshift(fft_result, dim=(-2, -1))
    #     high_energy = (shifted_fft * self.high_pass_mask.to(frame.device)).abs().pow(2).sum()
    #     return 1/high_energy

    def calResult(self, events_batch, para, *args, warp = True, cal_loss = True, fixed_size = False, padding = 0):
        device = events_batch.device
        poses = torch.from_numpy(para).float().to(device)
        with torch.no_grad():
            if warp:
                warped_events_batch = self.warp_event(poses, events_batch)
            else:
                point_3d = self.events_form_3d_points(events_batch)
                warped_x, warped_y = self.events_back_project(point_3d)
                warped_events_batch = torch.stack((events_batch[:, 0], warped_x, warped_y, events_batch[:, 3]), dim=1)

            frame = self.events2frame(warped_events_batch, fixed_size = fixed_size, padding= padding)
            frame_s = torch.unsqueeze(torch.sum(frame, dim=0), 0)
            frame_gf = convGaussianFilter(frame_s)
            img = frame.sum(0).cpu().detach().numpy()

            if cal_loss:
                loss, map = self.loss_func(frame_gf, *args)
                loss = loss.item()

                print("Loss: ", loss)
            else:
                loss = 0
                map = 0
                
            torch.cuda.empty_cache()

        return frame, loss, img, map