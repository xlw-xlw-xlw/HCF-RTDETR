

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

__all__ = [
    'CrackCFT',
    'CrackCFT_P2',
    'CrackCFT_P3',
    'CrackCFT_P4',
    'Add2'
]



class CrackTransformerBlock(nn.Module):
    """Transformer Block with parameter validation"""

    def __init__(self, d_model, n_head=8, mlp_ratio=4, attn_pdrop=0.1, resid_pdrop=0.1):
        super().__init__()

        
        if n_head > d_model:
            n_head = d_model
        while d_model % n_head != 0 and n_head > 1:
            n_head -= 1
        if n_head == 0:
            n_head = 1

        self.n_head = n_head
        self.d_k = d_model // n_head

        
        if self.d_k == 0:
            self.d_k = 1
            self.n_head = d_model

        self.scale = self.d_k ** -0.5

        
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)

        
        hidden_dim = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(resid_pdrop),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(resid_pdrop)
        )

        self._init_weights()

    def _init_weights(self):
        for m in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Args:
            x: [B, N, C] - token序列
        Returns:
            out: [B, N, C]
        """
        bs, n, c = x.shape

        
        x_ln = self.ln1(x)

        
        q = self.q_proj(x_ln).view(bs, n, self.n_head, self.d_k).permute(0, 2, 1, 3)  # [B, h, N, d_k]
        k = self.k_proj(x_ln).view(bs, n, self.n_head, self.d_k).permute(0, 2, 1, 3)  # [B, h, N, d_k]
        v = self.v_proj(x_ln).view(bs, n, self.n_head, self.d_k).permute(0, 2, 1, 3)  # [B, h, N, d_k]

        
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, h, N, N]
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        
        out = (attn @ v).permute(0, 2, 1, 3).contiguous().view(bs, n, c)  # [B, N, C]
        out = self.resid_drop(self.out_proj(out))

        x = x + out  

      
        x = x + self.mlp(self.ln2(x))

        return x



class CrackCFT(nn.Module):
    

    def __init__(self, c1, n_head=8, n_layer=2,
                 pool_h=8, pool_w=8,
                 use_strip_pool=True,
                 use_saliency_guide=True,
                 use_modality_weight=True,
                 mlp_ratio=4,
                 attn_pdrop=0.1, resid_pdrop=0.1):
        super().__init__()

       
        assert c1 > 0, f"c1 must be positive, got {c1}"

        
        if n_head > c1:
            n_head = c1
        while c1 % n_head != 0 and n_head > 1:
            n_head -= 1
        if n_head == 0:
            n_head = 1

       
        self.d_model = c1
        self.n_head = n_head
        self.pool_h = pool_h
        self.pool_w = pool_w
        self.use_strip_pool = use_strip_pool
        self.use_saliency_guide = use_saliency_guide
        self.use_modality_weight = use_modality_weight

        
        if use_strip_pool:
            
            self.pool_h_strip = nn.AdaptiveAvgPool2d((pool_h, 1))  #  [B,C,H,1]
            self.pool_w_strip = nn.AdaptiveAvgPool2d((1, pool_w))  #  [B,C,1,W]

            
            pool_h_half = max(pool_h // 2, 1)
            pool_w_half = max(pool_w // 2, 1)
            self.pool_square = nn.AdaptiveAvgPool2d((pool_h_half, pool_w_half))  
            self.pool_h_half = pool_h_half
            self.pool_w_half = pool_w_half

            
            self.pool_fusion = nn.Sequential(
                nn.Conv2d(c1 * 3, c1, 1, bias=False),
                nn.BatchNorm2d(c1),
                nn.ReLU(inplace=True)
            )

            
            self.n_tokens = pool_h + pool_w + pool_h_half * pool_w_half
        else:
            self.avgpool = nn.AdaptiveAvgPool2d((pool_h, pool_w))
            self.n_tokens = pool_h * pool_w

        
        if use_saliency_guide:
            
            hidden_ch = max(c1 // 4, 1)

            
            self.vis_saliency = nn.Sequential(
                nn.Conv2d(c1, hidden_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_ch, 1, 1),
                nn.Sigmoid()
            )
            
            self.ir_saliency = nn.Sequential(
                nn.Conv2d(c1, hidden_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_ch, 1, 1),
                nn.Sigmoid()
            )

        
        if use_modality_weight:
            
            gate_hidden = max(c1 // 2, 1)

            self.modality_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(c1 * 2, gate_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden, 2),
                nn.Softmax(dim=1)
            )

        
        self.pos_emb = nn.Parameter(torch.zeros(1, 2 * self.n_tokens, c1))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        
        self.trans_blocks = nn.ModuleList([
            CrackTransformerBlock(c1, n_head, mlp_ratio, attn_pdrop, resid_pdrop)
            for _ in range(n_layer)
        ])

        
        self.ln_out = nn.LayerNorm(c1)
        self.drop = nn.Dropout(resid_pdrop)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _strip_pool(self, x):
        
        bs, c, h, w = x.shape

        
        x_h = self.pool_h_strip(x).squeeze(-1)

        
        x_w = self.pool_w_strip(x).squeeze(-2)

        
        x_s = self.pool_square(x)
        x_s = x_s.view(bs, c, -1)

        
        x_pool = torch.cat([x_h, x_w, x_s], dim=2)

        return x_pool

    def _strip_unpool(self, tokens, h, w):
        bs = tokens.shape[0]
        c = self.d_model

        n_h = self.pool_h
        n_w = self.pool_w
        n_s = self.pool_h_half * self.pool_w_half

        
        t_h = tokens[:, :n_h, :]  # [B, pool_h, C]
        t_w = tokens[:, n_h:n_h + n_w, :]  # [B, pool_w, C]
        t_s = tokens[:, n_h + n_w:, :]  # [B, n_s, C]

        
        f_h = t_h.permute(0, 2, 1).unsqueeze(-1)
        f_h = F.interpolate(f_h, size=(h, w), mode='bilinear', align_corners=False)

        
        f_w = t_w.permute(0, 2, 1).unsqueeze(-2)
        f_w = F.interpolate(f_w, size=(h, w), mode='bilinear', align_corners=False)

        
        f_s = t_s.permute(0, 2, 1).view(bs, c, self.pool_h_half, self.pool_w_half)
        f_s = F.interpolate(f_s, size=(h, w), mode='bilinear', align_corners=False)

        
        f_cat = torch.cat([f_h, f_w, f_s], dim=1)
        f_out = self.pool_fusion(f_cat)

        return f_out

    def forward(self, x):
        
        if isinstance(x, (list, tuple)):
            vis_feat, ir_feat = x[0], x[1]
        else:
            c = x.shape[1] // 2
            vis_feat = x[:, :c]
            ir_feat = x[:, c:]

        bs, c, h, w = vis_feat.shape

        
        if self.use_saliency_guide:
            vis_sal = self.vis_saliency(vis_feat)  # [B, 1, H, W]
            ir_sal = self.ir_saliency(ir_feat)  # [B, 1, H, W]

            
            vis_enhanced = vis_feat * (vis_sal * 0.5 + 0.5)
            ir_enhanced = ir_feat * (ir_sal * 0.5 + 0.5)
        else:
            vis_enhanced = vis_feat
            ir_enhanced = ir_feat

        
        if self.use_strip_pool:
            vis_pool = self._strip_pool(vis_enhanced)  # [B, C, n_tokens]
            ir_pool = self._strip_pool(ir_enhanced)  # [B, C, n_tokens]
        else:
            vis_pool = self.avgpool(vis_enhanced).view(bs, c, -1)  # [B, C, pool_h*pool_w]
            ir_pool = self.avgpool(ir_enhanced).view(bs, c, -1)

        
        tokens = torch.cat([vis_pool, ir_pool], dim=2).permute(0, 2, 1)
        tokens = self.drop(tokens + self.pos_emb)

        
        for block in self.trans_blocks:
            tokens = block(tokens)

        tokens = self.ln_out(tokens)

       
        vis_tokens = tokens[:, :self.n_tokens, :]  # [B, n_tokens, C]
        ir_tokens = tokens[:, self.n_tokens:, :]  # [B, n_tokens, C]

       
        if self.use_strip_pool:
            vis_out = self._strip_unpool(vis_tokens, h, w)
            ir_out = self._strip_unpool(ir_tokens, h, w)
        else:
            vis_out = vis_tokens.permute(0, 2, 1).view(bs, c, self.pool_h, self.pool_w)
            vis_out = F.interpolate(vis_out, size=(h, w), mode='bilinear', align_corners=False)
            ir_out = ir_tokens.permute(0, 2, 1).view(bs, c, self.pool_h, self.pool_w)
            ir_out = F.interpolate(ir_out, size=(h, w), mode='bilinear', align_corners=False)

        
        if self.use_modality_weight:
            
            vis_global = F.adaptive_avg_pool2d(vis_feat, 1)  # [B, C, 1, 1]
            ir_global = F.adaptive_avg_pool2d(ir_feat, 1)  # [B, C, 1, 1]
            combined = torch.cat([vis_global, ir_global], dim=1)  # [B, 2C, 1, 1]

            
            weights = self.modality_gate(combined)  # [B, 2]
            w_vis = weights[:, 0:1].unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]
            w_ir = weights[:, 1:2].unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]

            
            vis_out = vis_out * (w_vis + 0.5)
            ir_out = ir_out * (w_ir + 0.5)

        return vis_out, ir_out




class CrackCFT_P2(CrackCFT):
  

    def __init__(self, c1):
        
        n_head = 4
        while c1 % n_head != 0 and n_head > 1:
            n_head -= 1
        if n_head == 0:
            n_head = 1

        super().__init__(
            c1=c1,
            n_head=n_head,
            n_layer=1,
            pool_h=16, pool_w=16,
            use_strip_pool=True,
            use_saliency_guide=True,
            use_modality_weight=False,
            mlp_ratio=4,
            attn_pdrop=0.1,
            resid_pdrop=0.1
        )


class CrackCFT_P3(CrackCFT):
   

    def __init__(self, c1):
        
        n_head = 8
        while c1 % n_head != 0 and n_head > 1:
            n_head -= 1
        if n_head == 0:
            n_head = 1

        super().__init__(
            c1=c1,
            n_head=n_head,
            n_layer=2,
            pool_h=12, pool_w=12,
            use_strip_pool=True,
            use_saliency_guide=True,
            use_modality_weight=True,
            mlp_ratio=4,
            attn_pdrop=0.1,
            resid_pdrop=0.1
        )


class CrackCFT_P4(CrackCFT):
    

    def __init__(self, c1):
       
        n_head = 8
        while c1 % n_head != 0 and n_head > 1:
            n_head -= 1
        if n_head == 0:
            n_head = 1

        super().__init__(
            c1=c1,
            n_head=n_head,
            n_layer=2,
            pool_h=8, pool_w=8,
            use_strip_pool=True,
            use_saliency_guide=True,
            use_modality_weight=True,
            mlp_ratio=4,
            attn_pdrop=0.1,
            resid_pdrop=0.1
        )


class CrackCFT_P5(CrackCFT):
   

    def __init__(self, c1):
        
        n_head = 8
        while c1 % n_head != 0 and n_head > 1:
            n_head -= 1
        if n_head == 0:
            n_head = 1

        super().__init__(
            c1=c1,
            n_head=n_head,
            n_layer=2,
            pool_h=4, pool_w=4,
            use_strip_pool=False,
            use_saliency_guide=False,
            use_modality_weight=True,
            mlp_ratio=4,
            attn_pdrop=0.1,
            resid_pdrop=0.1
        )




class Add2(nn.Module):
   

    def __init__(self, c1, index):
        super().__init__()
        self.index = index  # 0 for VIS, 1 for IR

    def forward(self, x):
        
        src, cft_out = x[0], x[1]

        
        if isinstance(cft_out, (list, tuple)):
            trans_part = cft_out[self.index]
        else:
            
            c = cft_out.shape[1] // 2
            trans_part = cft_out[:, :c] if self.index == 0 else cft_out[:, c:]

        
        if src.shape[2:] != trans_part.shape[2:]:
            trans_part = F.interpolate(
                trans_part,
                size=src.shape[2:],
                mode='bilinear',
                align_corners=False
            )

        return src + trans_part




if __name__ == '__main__':
   
    print("Testing CrackCFT modules...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    
    print("\n[P2] Testing CrackCFT_P2 with c1=64...")
    model_p2 = CrackCFT_P2(c1=64).to(device)
    vis_p2 = torch.randn(2, 64, 160, 160).to(device)
    ir_p2 = torch.randn(2, 64, 160, 160).to(device)
    vis_out, ir_out = model_p2([vis_p2, ir_p2])
    print(f"  Input:  VIS {vis_p2.shape}, IR {ir_p2.shape}")
    print(f"  Output: VIS {vis_out.shape}, IR {ir_out.shape}")

    
    print("\n[P3] Testing CrackCFT_P3 with c1=128...")
    model_p3 = CrackCFT_P3(c1=128).to(device)
    vis_p3 = torch.randn(2, 128, 80, 80).to(device)
    ir_p3 = torch.randn(2, 128, 80, 80).to(device)
    vis_out, ir_out = model_p3([vis_p3, ir_p3])
    print(f"  Input:  VIS {vis_p3.shape}, IR {ir_p3.shape}")
    print(f"  Output: VIS {vis_out.shape}, IR {ir_out.shape}")

    
    print("\n[P4] Testing CrackCFT_P4 with c1=256...")
    model_p4 = CrackCFT_P4(c1=256).to(device)
    vis_p4 = torch.randn(2, 256, 40, 40).to(device)
    ir_p4 = torch.randn(2, 256, 40, 40).to(device)
    vis_out, ir_out = model_p4([vis_p4, ir_p4])
    print(f"  Input:  VIS {vis_p4.shape}, IR {ir_p4.shape}")
    print(f"  Output: VIS {vis_out.shape}, IR {ir_out.shape}")

    
    print("\n[P5] Testing CrackCFT_P5 with c1=512...")
    model_p5 = CrackCFT_P5(c1=512).to(device)
    vis_p5 = torch.randn(2, 512, 20, 20).to(device)
    ir_p5 = torch.randn(2, 512, 20, 20).to(device)
    vis_out, ir_out = model_p5([vis_p5, ir_p5])
    print(f"  Input:  VIS {vis_p5.shape}, IR {ir_p5.shape}")
    print(f"  Output: VIS {vis_out.shape}, IR {ir_out.shape}")

    
    print("\n[Edge Case] Testing with small channel count c1=32...")
    model_small = CrackCFT_P2(c1=32).to(device)
    vis_small = torch.randn(2, 32, 80, 80).to(device)
    ir_small = torch.randn(2, 32, 80, 80).to(device)
    vis_out, ir_out = model_small([vis_small, ir_small])
    print(f"  Input:  VIS {vis_small.shape}, IR {ir_small.shape}")
    print(f"  Output: VIS {vis_out.shape}, IR {ir_out.shape}")

   
    print("\n[Add2] Testing Add2...")
    add2_vis = Add2(c1=128, index=0)
    add2_ir = Add2(c1=128, index=1)

    src = torch.randn(2, 128, 80, 80).to(device)
    cft_output = (torch.randn(2, 128, 80, 80).to(device),
                  torch.randn(2, 128, 80, 80).to(device))

    out_vis = add2_vis([src, cft_output])
    out_ir = add2_ir([src, cft_output])
    print(f"  Add2 VIS output: {out_vis.shape}")
    print(f"  Add2 IR output: {out_ir.shape}")

    
    print("\n" + "=" * 50)
    print("Parameter Count:")
    print("=" * 50)
    for name, model in [('CrackCFT_P2(64)', CrackCFT_P2(64)),
                        ('CrackCFT_P3(128)', CrackCFT_P3(128)),
                        ('CrackCFT_P4(256)', CrackCFT_P4(256)),
                        ('CrackCFT_P5(512)', CrackCFT_P5(512))]:
        params = sum(p.numel() for p in model.parameters())
        print(f"  {name}: {params:,} ({params / 1e6:.2f}M)")

    print("\n✓ All tests passed!")
