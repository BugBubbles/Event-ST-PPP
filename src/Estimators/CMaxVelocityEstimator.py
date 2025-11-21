from math import *
from Estimators.VelocityEstimator import VelocityEstimator
from utils.utils import *
from visualize.visualize import *
        
class CMaxVelocityEstimator(VelocityEstimator):
    def __init__(self, dataset, dataset_path, sequence, Ne, overlap=0, fixed_size = False, padding = 0,
                    optimizer = 'Adam', optim_kwargs = None, lr = 0.01, lr_step = 80, lr_decay = 0.1, iters = 80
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
        self.method = "cmax"

    def loss_func(self, x, events_batch, *args) -> torch.float32:     
        warped_events_batch = self.warp_event(x, events_batch)   
        frame = self.events2frame(warped_events_batch, fixed_size = self.fixed_size, padding = self.padding)
        f = frame.clone()
        frame = torch.sum(frame, dim=0)
        frame = torch.unsqueeze(frame, 0)
        frame = convGaussianFilter(frame)
        loss, _ = self.variance(frame)
        unfolded_0 = torch.nn.functional.unfold(f[0, None].unsqueeze(0), kernel_size=3, padding=1)
        unfolded_1 = torch.nn.functional.unfold(f[1, None].unsqueeze(0), kernel_size=3, padding=1)
        # 每个像素与其8邻域其他像素差值之和
        cnt_pixels = unfolded_0.size(1)
        center_pixels = torch.cat([unfolded_0[:, cnt_pixels // 2], unfolded_1[:, cnt_pixels // 2]], dim=0)
        neighbor_pixels = torch.cat((unfolded_0[:, : cnt_pixels // 2], unfolded_0[:, cnt_pixels // 2 + 1:], 
                                     unfolded_1[:, : cnt_pixels // 2], unfolded_1[:, cnt_pixels // 2 + 1:]), 
                                     dim=1).view(2, cnt_pixels - 1, -1)
        # 高斯平滑项
        regular = (neighbor_pixels - center_pixels.unsqueeze(1)).pow(2).sum(1)[center_pixels.ne(0)].mean()
        # 指数分布平滑项
        # regular = (neighbor_pixels - center_pixels.unsqueeze(1)).abs().sum(1)[center_pixels.ne(0)].mean()
        return loss + 0.0001 * regular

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
                loss, map = self.variance(frame_gf, *args)
                loss = loss.item()

                print("Loss: ", loss)
            else:
                loss = 0
                map = 0
                
            torch.cuda.empty_cache()

        return frame, loss, img, map