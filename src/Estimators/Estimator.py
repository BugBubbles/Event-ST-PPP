from math import *
import torch
from utils.utils import  *
from visualize.visualize import *
from torch import nn, Tensor
from scipy.spatial import KDTree
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
class Estimator(object):

    eps = torch.finfo(torch.float32).eps

    def __init__(self, height=0, width=0, fx=0, fy=0, px=0, py=0, events_set=[], LUT=[]) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.fx = fx
        self.fy = fy
        self.px = px
        self.py = py
        self.events_set = events_set
        self.LUT = LUT
        self.sigma_2 = 1
        self.pad = 100
        # 创建网格
        x_grid = torch.arange(2*3*self.sigma_2+1)
        y_grid = torch.arange(2*3*self.sigma_2+1)
        X, Y = torch.meshgrid(x_grid, y_grid, indexing='ij')
        self.X = X.unsqueeze(-1)
        self.Y = Y.unsqueeze(-1)
    
    def angular_velocity_matrix(self, poses):
        device = poses.device
        a1, a2, a3 = poses
        ang_vel_matrix = torch.zeros(3, 3, dtype=torch.float, device=device)
        ang_vel_matrix[0, 1] = -a3
        ang_vel_matrix[0, 2] = a2
        ang_vel_matrix[1, 0] = a3
        ang_vel_matrix[1, 2] = -a1
        ang_vel_matrix[2, 0] = -a2
        ang_vel_matrix[2, 1] = a1
        return ang_vel_matrix

    def linear_velocity_vector(self, poses):
        device = poses.device
        a1, a2, a3 = poses
        lin_vel_vector = torch.zeros(3, dtype=torch.float, device=device)
        lin_vel_vector[0] = a1
        lin_vel_vector[1] = a2
        lin_vel_vector[2] = a3
        return lin_vel_vector

    def warp_event(self, poses, events):
        angular_vel_matrix = self.angular_velocity_matrix(poses)
        point_3d = self.events_form_3d_points(events)
        dt = events[:, 0]
        point_3d_rotated = torch.matmul(point_3d, angular_vel_matrix)
        r = torch.mul(torch.t(dt.repeat(3, 1)), point_3d_rotated)
        coordinate_3d = point_3d - r
        
        warped_x, warped_y = self.events_back_project(coordinate_3d)
        warped_events = torch.stack((dt, warped_x, warped_y, events[:, 3]), dim=1)
        return warped_events.squeeze()

    def events_back_project(self, coordinate_3d):
        warped_x = coordinate_3d[:, 0] * self.fx / coordinate_3d[:, 2] + self.px
        warped_y = coordinate_3d[:, 1] * self.fy / coordinate_3d[:, 2] + self.py
        return warped_x, warped_y

    def events_forward_project(self, events):
        x = (events[:, 1] - self.px) / self.fx
        y = (events[:, 2] - self.py) / self.fy
        return x, y

    def events_form_3d_points(self, events):
        device = events.device
        N = events.shape[0]
        X = events[:, 1]
        Y = events[:, 2]
        Z = torch.ones(N, dtype=torch.float, device=device)
        X, Y = self.events_forward_project(events)
        point_3d = torch.stack((X, Y, Z), dim=1)
        return point_3d

    def accumulate_event(self, events, fixed_size = False, **kwargs):
        device = events.device
        min_x = kwargs['min_x'].item()
        min_y = kwargs['min_y'].item()
        height = kwargs['height'].item()
        width = kwargs['width'].item()

        events[:, 1] = events[:, 1] - min_x
        events[:, 2] = events[:, 2] - min_y
        xx = events[:, 1].floor()
        yy = events[:, 2].floor()
        dx = events[:, 1] - xx
        dy = events[:, 2] - yy

        H = height + 1
        W = width + 1
        if not fixed_size:
            xx = xx.long()
            yy = yy.long()
            events[events[:, 3] == 0, 3] = -1
            polarity = events[:, 3]
            iwe = self.accumulate_operation(xx, yy, dx, dy, polarity, H, W, device)
            return iwe
        
        else:
            zero_v = torch.tensor([0.], device=device)
            ones_v = torch.tensor([1.], device=device)
            index = torch.where(xx>=0, ones_v, zero_v)*torch.where(yy>=0, ones_v, zero_v)*torch.where(xx<(W - 1), ones_v, zero_v)*torch.where(yy<(H - 1), ones_v, zero_v)
            index = index.bool()
            xx = xx[index].long()
            yy = yy[index].long()
            dx = dx[index]
            dy = dy[index]
            events[events[:, 3] == 0, 3] = -1
            polarity = events[index, 3]
            iwe = self.accumulate_operation(xx, yy, dx, dy, polarity, H, W, device)
            return iwe[:-1, :-1]

    # 双线性插值得到事件翘曲图像
    def accumulate_operation(self, pxx, pyy, dx, dy, polarity, height, width, device):
        iwe = torch.zeros(size = torch.Size([height, width]), device = device)
        iwe.index_put_((pyy    , pxx    ), polarity*(1.-dx)*(1.-dy), accumulate=True)
        iwe.index_put_((pyy    , pxx + 1), polarity*dx*(1.-dy), accumulate=True)
        iwe.index_put_((pyy + 1, pxx    ), polarity*(1.-dx)*dy, accumulate=True)
        iwe.index_put_((pyy + 1, pxx + 1), polarity*dx*dy, accumulate=True)
        return iwe
    
    def calResult(self, events_batch, para, *args,  warp = True, cal_loss = True, fixed_size = False, padding = 0):
        pass

    def events2frame(self, warped_events_batch, fixed_size = False, padding = 0):
        device = warped_events_batch.device
        pos_batch = warped_events_batch[warped_events_batch[:,3]==1]
        neg_batch = warped_events_batch[warped_events_batch[:,3]==0]
        if not fixed_size:
            min_x = torch.min(warped_events_batch[:, 1]).floor().long()
            max_x = torch.max(warped_events_batch[:, 1]).ceil().long()
            min_y = torch.min(warped_events_batch[:, 2]).floor().long()
            max_y = torch.max(warped_events_batch[:, 2]).ceil().long()
            new_height = torch.max(max_y-min_y+1, self.height-min_y)
            new_width = torch.max(max_x-min_x+1, self.width-min_x)
            
        else:
            min_x = torch.tensor(-padding, device = device)
            min_y = torch.tensor(-padding, device = device)
            new_height = torch.tensor(self.height + 2 * padding)
            new_width = torch.tensor(self.width + 2 * padding)

        frame1 = self.accumulate_event(pos_batch, fixed_size=fixed_size, min_x = min_x, min_y = min_y, height=new_height, width=new_width)
        frame0 = self.accumulate_event(neg_batch, fixed_size=fixed_size, min_x = min_x, min_y = min_y, height=new_height, width=new_width)

        frame = torch.stack((frame1, frame0))
        return frame

    def events2frame_gaussain(self, warped_events_batch: Tensor, chunk_size: int = 1000):

        """
        创建翘曲图像，使用高斯核代替直方图方法。
        
        Args:
            events: 
            visualize:
            vc:
            acc:            
        Returns:
            翘曲图像 (H, W)
        """
        device = warped_events_batch.device
        self.X = self.X.to(device)
        self.Y = self.Y.to(device)
        warped_events_batch[:,1] += self.pad
        warped_events_batch[:,2] += self.pad

        new_height = self.height + 2 * self.pad
        new_width = self.width + 2 * self.pad
        warped_events_batch = warped_events_batch[(warped_events_batch[:,2]<new_height) & (warped_events_batch[:,2]>=0) & (warped_events_batch[:,1]<new_width) & (warped_events_batch[:,1]>=0)]
        
        pos_batch = warped_events_batch[warped_events_batch[:,3]==1]
        neg_batch = warped_events_batch[warped_events_batch[:,3]==0]
        
        # 初始化返回值
        padding = 3 * self.sigma_2
        warped_img_pos = torch.zeros((new_height+2*self.pad+padding*2, new_width+2*self.pad + padding*2), device=device)
        warped_img_neg = warped_img_pos.detach().clone()
    
        # --- 处理正极性事件 ---
        if pos_batch.any():
            for i in range(0, pos_batch.shape[0], chunk_size):
                chunk = pos_batch[i : i + chunk_size]                
                warped_x_pos,  warped_y_pos= chunk[:,1], chunk[:,2]
                # 获取当前chunk的事件数量
                N = warped_x_pos.shape[0]
                # 计算事件坐标的整数部分（中心点）
                center_x = torch.floor(warped_x_pos).long()  # shape: [N]
                center_y = torch.floor(warped_y_pos).long()  # shape: [N]
                
                # 创建相对于中心点的偏移网格 (-3到3)
                offset_range = torch.arange(0, 6*self.sigma_2+1, device=device)  # -3σ到+3σ，共7个点
                offset_y, offset_x = torch.meshgrid(offset_range, offset_range, indexing='ij')
                # offset_x, offset_y shape: [7, 7]
                
                # 扩展为适合批量处理的形状
                # [7, 7] -> [7, 7, 1] -> [7, 7, N]
                offset_x_expanded = offset_x.unsqueeze(-1).expand(-1, -1, N)
                offset_y_expanded = offset_y.unsqueeze(-1).expand(-1, -1, N)
                
                # 计算绝对坐标网格
                # center_x: [N] -> [1, 1, N] -> [7, 7, N]
                center_x_expanded = center_x.unsqueeze(0).unsqueeze(0).expand(6*self.sigma_2+1, 6*self.sigma_2+1, N)
                center_y_expanded = center_y.unsqueeze(0).unsqueeze(0).expand(6*self.sigma_2+1, 6*self.sigma_2+1, N)
                
                # 绝对坐标网格
                abs_x_grid = center_x_expanded + offset_x_expanded  # [7, 7, N]
                abs_y_grid = center_y_expanded + offset_y_expanded  # [7, 7, N]
                
                # 计算距离平方
                # warped_x_pos: [N] -> [1, 1, N]
                warped_x_pos_expanded = warped_x_pos.unsqueeze(0).unsqueeze(0)
                warped_y_pos_expanded = warped_y_pos.unsqueeze(0).unsqueeze(0)
                
                dist_pos = (abs_x_grid - warped_x_pos_expanded).pow(2) + (abs_y_grid - warped_y_pos_expanded).pow(2)
                # dist_pos shape: [7, 7, N]
                
                # 计算高斯权重
                gaussian_weights = torch.exp(-dist_pos / (2 * self.sigma_2))  # [7, 7, N]
                
                # 展平以便使用index_put_
                # 将 [7, 7, N] 展平为 [49*N]
                flat_y_coords = abs_y_grid.reshape(-1).long()
                flat_x_coords = abs_x_grid.reshape(-1).long()
                flat_weights = gaussian_weights.reshape(-1)
                
                # 使用index_put_累加到图像上
                warped_img_pos.index_put_((flat_y_coords, flat_x_coords), flat_weights, accumulate=True)
                torch.cuda.empty_cache() # 每次chunk处理后尝试清空缓存

        warped_img_pos = warped_img_pos[3*self.sigma_2: -3*self.sigma_2, 3*self.sigma_2: -3*self.sigma_2]

        # --- 处理负极性事件 (逻辑同上) ---
        if neg_batch.any():
            for i in range(0, neg_batch.shape[0], chunk_size):
                chunk = neg_batch[i : i + chunk_size]

                warped_x_neg, warped_y_neg= chunk[:,1], chunk[:,2]
            
                # dist_neg = (self.Y - warped_y_neg).pow(2) + (self.X - warped_x_neg).pow(2)

                # mask = dist_neg < 9 * self.sigma_2
                # mask_ind = mask.nonzero()
                # warped_img_neg.index_put_(mask_ind[:, :2].unbind(1), torch.exp(-dist_neg[mask] / (2 * self.sigma_2)), accumulate=True)

                # 获取当前chunk的事件数量
                N = warped_x_neg.shape[0]
                # 计算事件坐标的整数部分（中心点）
                center_x = torch.floor(warped_x_neg).long()  # shape: [N]
                center_y = torch.floor(warped_y_neg).long()  # shape: [N]
                
                # 创建相对于中心点的偏移网格 (-3到3)
                offset_range = torch.arange(0, 6*self.sigma_2+1, device=device)  # -3σ到+3σ，共7个点
                offset_y, offset_x = torch.meshgrid(offset_range, offset_range, indexing='ij')
                # offset_x, offset_y shape: [7, 7]
                
                # 扩展为适合批量处理的形状
                # [7, 7] -> [7, 7, 1] -> [7, 7, N]
                offset_x_expanded = offset_x.unsqueeze(-1).expand(-1, -1, N)
                offset_y_expanded = offset_y.unsqueeze(-1).expand(-1, -1, N)
                
                # 计算绝对坐标网格
                # center_x: [N] -> [1, 1, N] -> [7, 7, N]
                center_x_expanded = center_x.unsqueeze(0).unsqueeze(0).expand(6*self.sigma_2+1, 6*self.sigma_2+1, N)
                center_y_expanded = center_y.unsqueeze(0).unsqueeze(0).expand(6*self.sigma_2+1, 6*self.sigma_2+1, N)
                
                # 绝对坐标网格
                abs_x_grid = center_x_expanded + offset_x_expanded  # [7, 7, N]
                abs_y_grid = center_y_expanded + offset_y_expanded  # [7, 7, N]
                
                # 计算距离平方
                # warped_x_pos: [N] -> [1, 1, N]
                warped_x_neg_expanded = warped_x_neg.unsqueeze(0).unsqueeze(0)
                warped_y_neg_expanded = warped_y_neg.unsqueeze(0).unsqueeze(0)
                
                dist_neg = (abs_x_grid - warped_x_neg_expanded).pow(2) + (abs_y_grid - warped_y_neg_expanded).pow(2)
                # dist_pos shape: [7, 7, N]
                
                # 计算高斯权重
                gaussian_weights = torch.exp(-dist_neg / (2 * self.sigma_2))  # [7, 7, N]
                
                # 展平以便使用index_put_
                # 将 [7, 7, N] 展平为 [49*N]
                flat_y_coords = abs_y_grid.reshape(-1).long()
                flat_x_coords = abs_x_grid.reshape(-1).long()
                flat_weights = gaussian_weights.reshape(-1)
                
                # 使用index_put_累加到图像上
                warped_img_neg.index_put_((flat_y_coords, flat_x_coords), flat_weights, accumulate=True)
                torch.cuda.empty_cache() # 每次chunk处理后尝试清空缓存
                
        warped_img_neg = warped_img_neg[3*self.sigma_2: -3*self.sigma_2, 3*self.sigma_2: -3*self.sigma_2]
        
        frame = torch.stack((warped_img_pos, warped_img_neg))    
        return frame
    
    def loss_func(self, x, events_batch, *args) -> torch.float32:
        pass

    def variance(self, iwe, *args):
        return -iwe.std()**2, 0

    def poisson(self, iwe, *args):
        r, beta = torch.tensor(args)

        map = ((iwe + r).lgamma() + r * (beta).log() - (iwe + 1.).lgamma() - (r).lgamma() - (iwe + r) * (beta + 1).log())
        l1 = map[0,:,:].sum()/iwe[0,:,:].sum()
        l2 = map[1,:,:].sum()/iwe[1,:,:].sum()
        loss = -(l1 + l2)
        return loss, -map.sum(0)
    
    def find_static_event_neighbors(self, events_coords_time_np, k_neighbors=4, radius=None):
        """
        在原始事件的时空坐标中查找K近邻或半径邻居。
        
        events_coords_time_np: numpy array, (N_e, 3) -> (x, y, t)
        k_neighbors: int, 每个事件找多少个最近邻
        radius: float, 如果提供，则查找半径内的邻居
        
        返回: 邻居列表 (list of lists)，每个子列表包含事件k的邻居索引
        """

        coords_for_tree = events_coords_time_np.copy()
        # --- 全维度归一化 ---
        # 计算每个维度的最小值和最大值
        min_vals = coords_for_tree.min(axis=0) # (3,)
        max_vals = coords_for_tree.max(axis=0) # (3,)
        
        # 防止除以零（如果某个维度所有值都相同）
        range_vals = max_vals - min_vals
        range_vals[range_vals == 0] = 1.0 # 保持为1，这样该维度在归一化后仍为0-0
        
        # 归一化到0-1范围
        normalized_coords = (coords_for_tree - min_vals) / range_vals

        tree = KDTree(normalized_coords)
        num_events = events_coords_time_np.shape[0]
        
        neighbors_list = []
        
        if radius is not None:
            # 查询半径邻居
            for i in range(num_events):
                indices = tree.query_ball_point(coords_for_tree[i], r=radius)
                indices = [idx for idx in indices if idx != i] # 排除自身
                neighbors_list.append(indices)
        else:
            # 查询K近邻 (k_neighbors+1 因为会返回自身)
            for i in range(num_events):
                # 返回距离和索引
                _, indices = tree.query(coords_for_tree[i], k=k_neighbors + 1)
                indices = [idx for idx in indices if idx != i] # 排除自身
                neighbors_list.append(indices)
                
        return neighbors_list

    # 3. 基于事件距离的平滑损失函数
    def event_distance_smooth_loss(self, x_prime, neighbor_indices_tensor):
        """
        高效计算基于翘曲事件坐标的平滑损失。
        
        x_prime: torch.Tensor, (N_e, 2) -> 翘曲后的事件坐标 (已在GPU)
        neighbor_indices_tensor: torch.Tensor, (2, Num_Pairs) -> 存储邻居事件对 (k, j) 的索引
                                例如: [[k1, k2, ...], [j1, j2, ...]]
        
        返回: torch.Tensor, 标量损失
        """
        # neighbor_indices_tensor[0] 是所有源事件的索引
        # neighbor_indices_tensor[1] 是所有目标事件的索引
        # x_prime_k: (Num_Pairs, 2)
        # x_prime_j: (Num_Pairs, 2)
        x_prime_k = x_prime[neighbor_indices_tensor[0]]
        x_prime_j = x_prime[neighbor_indices_tensor[1]]
        
        # 计算所有邻居对的距离平方和
        # (x_prime_k - x_prime_j) 得到 (Num_Pairs, 2)
        # (diff**2) 得到 (Num_Pairs, 2)
        # torch.sum(..., dim=1) 得到 (Num_Pairs,)
        # .sum() 得到标量
        diff = x_prime_k - x_prime_j
        # 归一化：除以邻居对的数量
        num_pairs = neighbor_indices_tensor.shape[1]
        loss = torch.sum(diff**2) / num_pairs 
            
        return loss