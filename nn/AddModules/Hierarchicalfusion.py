

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['P3ShallowFusion', 'P4MidFusion', 'P5DeepFusion']



class P3ShallowFusion(nn.Module):
    

    def __init__(self, c1, c2=None, num_heads=8, window_size=8):
        super().__init__()
        self.single_c = c1 // 2
        self.c2 = c2 if c2 is not None else c1
        self.num_heads = num_heads
        self.head_dim = self.single_c // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size

        
        self.vis_edge_extractor = nn.Sequential(
            
            nn.Conv2d(self.single_c, self.single_c // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
          
            nn.Conv2d(self.single_c // 4, self.single_c // 4, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, self.single_c // 4, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, 1, 1),
            nn.Sigmoid()
        )

       
        self.vis_guide_ir = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c),
            nn.ReLU(inplace=True)
        )

       
        self.to_q_ir = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)  
        self.to_k_vis = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)  
        self.to_v_vis = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)  
        self.proj_ir = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)

       
        self.vis_detail_branch = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c, self.single_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c),
        )

      
        self.vis_weight = nn.Parameter(torch.tensor(0.55))
        self.ir_weight = nn.Parameter(torch.tensor(0.45))

        
        self.complement_scale = nn.Parameter(torch.tensor(0.5))

        
        self.final_fusion = nn.Sequential(
            nn.Conv2d(self.single_c * 2, self.c2, 1, bias=False),
            nn.BatchNorm2d(self.c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.c2, self.c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.c2),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """
        Args:
            x: [ir_feat, vis_feat] 或 tensor
        Returns:
            fused: 融合特征
        """
        if isinstance(x, (list, tuple)):
            ir_feat, vis_feat = x[0], x[1]
        else:
            ir_feat = x[:, :self.single_c]
            vis_feat = x[:, self.single_c:]

        B, C, H, W = ir_feat.shape

        
        vis_edge_map = self.vis_edge_extractor(vis_feat)

        
        ir_guided = ir_feat * (vis_edge_map * 0.5 + 0.5)
        ir_guided = self.vis_guide_ir(ir_guided)

        
        ir_complemented = self._resoftmax_complement(
            query_feat=ir_guided,  
            kv_feat=vis_feat,  
            H=H, W=W, B=B
        )

        
        vis_enhanced = vis_feat + self.vis_detail_branch(vis_feat)

      
        vis_w = torch.sigmoid(self.vis_weight)
        ir_w = torch.sigmoid(self.ir_weight)

        ir_final = ir_complemented * ir_w
        vis_final = vis_enhanced * vis_w

        
        fused = self.final_fusion(torch.cat([ir_final, vis_final], dim=1))

        return fused

    def _resoftmax_complement(self, query_feat, kv_feat, H, W, B):
        
        ws = self.window_size

        q = self.to_q_ir(query_feat)
        k = self.to_k_vis(kv_feat)
        v = self.to_v_vis(kv_feat)

        
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            q = F.pad(q, (0, pad_w, 0, pad_h))
            k = F.pad(k, (0, pad_w, 0, pad_h))
            v = F.pad(v, (0, pad_w, 0, pad_h))

        Hp, Wp = H + pad_h, W + pad_w
        nH, nW = Hp // ws, Wp // ws

        q = self._window_partition(q, ws, B, nH, nW)
        k = self._window_partition(k, ws, B, nH, nW)
        v = self._window_partition(v, ws, B, nH, nW)

        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(-attn, dim=-1)  

        out = attn @ v
        out = self._window_reverse(out, ws, Hp, Wp, B, nH, nW)

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W].contiguous()

        out = self.proj_ir(out)

        
        scale = torch.sigmoid(self.complement_scale)
        return query_feat + out * scale

    def _window_partition(self, x, ws, B, nH, nW):
        C = self.single_c
        x = x.view(B, C, nH, ws, nW, ws)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(B * nH * nW, C, ws * ws)
        x = x.view(B * nH * nW, self.num_heads, self.head_dim, ws * ws)
        x = x.permute(0, 1, 3, 2).contiguous()
        return x

    def _window_reverse(self, x, ws, Hp, Wp, B, nH, nW):
        C = self.single_c
        x = x.permute(0, 1, 3, 2).contiguous()
        x = x.view(B * nH * nW, C, ws * ws)
        x = x.view(B * nH * nW, C, ws, ws)
        x = x.view(B, nH, nW, C, ws, ws)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(B, C, Hp, Wp)
        return x



class P4MidFusion(nn.Module):
  

    def __init__(self, c1, c2=None, num_heads=8, window_size=8):
        super().__init__()
        self.single_c = c1 // 2
        self.c2 = c2 if c2 is not None else c1
        self.num_heads = num_heads
        self.head_dim = self.single_c // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size

        
        self.ir_saliency = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, 1, 1),
            nn.Sigmoid()
        )

        self.vis_saliency = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, 1, 1),
            nn.Sigmoid()
        )

        
        self.depth_estimator = nn.Sequential(
            nn.Conv2d(self.single_c * 2, self.single_c // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 2, 1, 1),
            nn.Sigmoid()
        )

        
        self.ir_guide = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c),
            nn.ReLU(inplace=True)
        )

        self.vis_guide = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c),
            nn.ReLU(inplace=True)
        )

       
        self.to_q_ir = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)
        self.to_k_vis = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)
        self.to_v_vis = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)
        self.proj_ir = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)

        
        self.to_q_vis = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)
        self.to_k_ir = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)
        self.to_v_ir = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)
        self.proj_vis = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)

       
        self.complement_scale = nn.Parameter(torch.tensor(0.5))

        
        self.final_fusion = nn.Sequential(
            nn.Conv2d(self.single_c * 2, self.c2, 1, bias=False),
            nn.BatchNorm2d(self.c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.c2, self.c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.c2),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            ir_feat, vis_feat = x[0], x[1]
        else:
            ir_feat = x[:, :self.single_c]
            vis_feat = x[:, self.single_c:]

        B, C, H, W = ir_feat.shape

        
        ir_sal = self.ir_saliency(ir_feat)
        vis_sal = self.vis_saliency(vis_feat)

       
        combined = torch.cat([ir_feat, vis_feat], dim=1)
        depth_map = self.depth_estimator(combined)  # 1=深层, 0=浅层

        
        ir_guided = ir_feat * (vis_sal * (1 - depth_map) + depth_map)
        ir_guided = self.ir_guide(ir_guided)

        
        vis_guided = vis_feat * (ir_sal * depth_map + (1 - depth_map))
        vis_guided = self.vis_guide(vis_guided)

        
        ir_complemented = self._resoftmax_vis_to_ir(ir_guided, vis_feat, H, W, B)

        
        vis_complemented = self._resoftmax_ir_to_vis(vis_guided, ir_feat, H, W, B)

       
        ir_final = ir_complemented
        vis_final = vis_complemented

        
        fused = self.final_fusion(torch.cat([ir_final, vis_final], dim=1))

        return fused

    def _resoftmax_vis_to_ir(self, ir_feat, vis_feat, H, W, B):
        
        ws = self.window_size

        q = self.to_q_ir(ir_feat)
        k = self.to_k_vis(vis_feat)
        v = self.to_v_vis(vis_feat)

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            q = F.pad(q, (0, pad_w, 0, pad_h))
            k = F.pad(k, (0, pad_w, 0, pad_h))
            v = F.pad(v, (0, pad_w, 0, pad_h))

        Hp, Wp = H + pad_h, W + pad_w
        nH, nW = Hp // ws, Wp // ws

        q = self._window_partition(q, ws, B, nH, nW)
        k = self._window_partition(k, ws, B, nH, nW)
        v = self._window_partition(v, ws, B, nH, nW)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(-attn, dim=-1)  # re-softmax

        out = attn @ v
        out = self._window_reverse(out, ws, Hp, Wp, B, nH, nW)

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W].contiguous()

        out = self.proj_ir(out)
        scale = torch.sigmoid(self.complement_scale)
        return ir_feat + out * scale

    def _resoftmax_ir_to_vis(self, vis_feat, ir_feat, H, W, B):
        
        ws = self.window_size

        q = self.to_q_vis(vis_feat)
        k = self.to_k_ir(ir_feat)
        v = self.to_v_ir(ir_feat)

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            q = F.pad(q, (0, pad_w, 0, pad_h))
            k = F.pad(k, (0, pad_w, 0, pad_h))
            v = F.pad(v, (0, pad_w, 0, pad_h))

        Hp, Wp = H + pad_h, W + pad_w
        nH, nW = Hp // ws, Wp // ws

        q = self._window_partition(q, ws, B, nH, nW)
        k = self._window_partition(k, ws, B, nH, nW)
        v = self._window_partition(v, ws, B, nH, nW)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(-attn, dim=-1)  

        out = attn @ v
        out = self._window_reverse(out, ws, Hp, Wp, B, nH, nW)

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W].contiguous()

        out = self.proj_vis(out)
        scale = torch.sigmoid(self.complement_scale)
        return vis_feat + out * scale

    def _window_partition(self, x, ws, B, nH, nW):
        C = self.single_c
        x = x.view(B, C, nH, ws, nW, ws)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(B * nH * nW, C, ws * ws)
        x = x.view(B * nH * nW, self.num_heads, self.head_dim, ws * ws)
        x = x.permute(0, 1, 3, 2).contiguous()
        return x

    def _window_reverse(self, x, ws, Hp, Wp, B, nH, nW):
        C = self.single_c
        x = x.permute(0, 1, 3, 2).contiguous()
        x = x.view(B * nH * nW, C, ws * ws)
        x = x.view(B * nH * nW, C, ws, ws)
        x = x.view(B, nH, nW, C, ws, ws)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(B, C, Hp, Wp)
        return x



class P5DeepFusion(nn.Module):
    

    def __init__(self, c1, c2=None, num_heads=8, window_size=4):
        super().__init__()
        self.single_c = c1 // 2
        self.c2 = c2 if c2 is not None else c1
        self.num_heads = num_heads
        self.head_dim = self.single_c // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size

        
        self.ir_thermal_extractor = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, self.single_c // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, 1, 1),
            nn.Sigmoid()
        )

        
        self.crack_detector = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c // 4, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, self.single_c // 4, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, 1, 1),
            nn.Sigmoid()
        )

        
        self.delam_detector = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c // 4, 5, padding=2, bias=False),
            nn.BatchNorm2d(self.single_c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.single_c // 4, 1, 1),
            nn.Sigmoid()
        )

        
        self.ir_guide_vis = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c),
            nn.ReLU(inplace=True)
        )

        
        self.to_q_vis = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)  
        self.to_k_ir = nn.Conv2d(self.single_c, self.single_c, 1, bias=False) 
        self.to_v_ir = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)  
        self.proj_vis = nn.Conv2d(self.single_c, self.single_c, 1, bias=False)

        
        self.ir_semantic_branch = nn.Sequential(
            nn.Conv2d(self.single_c, self.single_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.single_c),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.single_c, self.single_c, 1),
            nn.Sigmoid()
        )

        
        self.ir_weight = nn.Parameter(torch.tensor(0.55))
        self.vis_weight = nn.Parameter(torch.tensor(0.45))

        
        self.complement_scale = nn.Parameter(torch.tensor(0.5))

        
        self.final_fusion = nn.Sequential(
            nn.Conv2d(self.single_c * 2, self.c2, 1, bias=False),
            nn.BatchNorm2d(self.c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.c2, self.c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.c2),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            ir_feat, vis_feat = x[0], x[1]
        else:
            ir_feat = x[:, :self.single_c]
            vis_feat = x[:, self.single_c:]

        B, C, H, W = ir_feat.shape

        
        ir_thermal_map = self.ir_thermal_extractor(ir_feat)

        
        crack_map = self.crack_detector(ir_feat)
        delam_map = self.delam_detector(ir_feat)

        
        suppress_map = crack_map * 0.5 + 0.5  
        suppress_map = suppress_map * (1 - delam_map * 0.3)  

        vis_suppressed = vis_feat * suppress_map

        
        vis_guided = vis_suppressed * (ir_thermal_map * 0.5 + 0.5)
        vis_guided = self.ir_guide_vis(vis_guided)

       
        vis_complemented = self._resoftmax_complement(
            query_feat=vis_guided,  
            kv_feat=ir_feat,  
            H=H, W=W, B=B
        )

        
        semantic_weight = self.ir_semantic_branch(ir_feat)
        ir_enhanced = ir_feat * semantic_weight

        
        ir_w = torch.sigmoid(self.ir_weight)
        vis_w = torch.sigmoid(self.vis_weight)

        ir_final = ir_enhanced * ir_w
        vis_final = vis_complemented * vis_w

        
        fused = self.final_fusion(torch.cat([ir_final, vis_final], dim=1))

        return fused

    def _resoftmax_complement(self, query_feat, kv_feat, H, W, B):
        
        ws = self.window_size

        q = self.to_q_vis(query_feat)
        k = self.to_k_ir(kv_feat)
        v = self.to_v_ir(kv_feat)

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            q = F.pad(q, (0, pad_w, 0, pad_h))
            k = F.pad(k, (0, pad_w, 0, pad_h))
            v = F.pad(v, (0, pad_w, 0, pad_h))

        Hp, Wp = H + pad_h, W + pad_w
        nH, nW = Hp // ws, Wp // ws

        q = self._window_partition(q, ws, B, nH, nW)
        k = self._window_partition(k, ws, B, nH, nW)
        v = self._window_partition(v, ws, B, nH, nW)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(-attn, dim=-1)  

        out = attn @ v
        out = self._window_reverse(out, ws, Hp, Wp, B, nH, nW)

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W].contiguous()

        out = self.proj_vis(out)
        scale = torch.sigmoid(self.complement_scale)
        return query_feat + out * scale

    def _window_partition(self, x, ws, B, nH, nW):
        C = self.single_c
        x = x.view(B, C, nH, ws, nW, ws)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(B * nH * nW, C, ws * ws)
        x = x.view(B * nH * nW, self.num_heads, self.head_dim, ws * ws)
        x = x.permute(0, 1, 3, 2).contiguous()
        return x

    def _window_reverse(self, x, ws, Hp, Wp, B, nH, nW):
        C = self.single_c
        x = x.permute(0, 1, 3, 2).contiguous()
        x = x.view(B * nH * nW, C, ws * ws)
        x = x.view(B * nH * nW, C, ws, ws)
        x = x.view(B, nH, nW, C, ws, ws)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(B, C, Hp, Wp)
        return x
