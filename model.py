# model.py - COMPLETE FIXED VERSION
import torch
import torch.nn as nn
import timm

class PatchEmbedding(nn.Module):
    """Convert CNN feature map (B, C, H, W) -> (B, N, D) patch tokens"""
    def __init__(self, in_channels, patch_size=(1,1), embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x

class SimpleTransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=6, num_heads=8, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=drop, 
            activation='gelu', 
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x, mask=None):
        return self.encoder(x, src_key_padding_mask=mask)

class MacroModel(nn.Module):
    def __init__(self, num_classes=7, cnn_backbone='resnet50', embed_dim=768, 
                 transformer_depth=6, pretrained=True, max_patches=49):
        super().__init__()
        self.backbone = timm.create_model(cnn_backbone, pretrained=pretrained, features_only=True)
        feat_channels = self.backbone.feature_info[-1]['num_chs']
        
        self.patch_embed = PatchEmbedding(in_channels=feat_channels, patch_size=(1,1), embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Initialize position embedding with max expected patches
        self.max_patches = max_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, max_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.transformer = SimpleTransformerEncoder(embed_dim=embed_dim, depth=transformer_depth)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        feats = self.backbone(x)[-1]  # (B, C, H, W)
        tokens = self.patch_embed(feats)  # (B, N, D)
        B, N, D = tokens.shape
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (B, N+1, D)
        
        # Interpolate positional embedding if patch count doesn't match
        if N + 1 != self.pos_embed.shape[1]:
            pos_embed = self._interpolate_pos_embed(self.pos_embed, N)
        else:
            pos_embed = self.pos_embed
            
        tokens = tokens + pos_embed
        
        encoded = self.transformer(tokens)
        cls = encoded[:, 0]
        out = self.head(cls)
        return out
    
    def _interpolate_pos_embed(self, pos_embed, num_patches):
        """Interpolate positional embeddings for different input sizes"""
        cls_pos = pos_embed[:, :1, :]  # CLS token position
        patch_pos = pos_embed[:, 1:, :]  # Patch positions
        
        # Interpolate patch positions
        dim = patch_pos.shape[-1]
        patch_pos = patch_pos.reshape(1, int(self.max_patches**0.5), int(self.max_patches**0.5), dim)
        patch_pos = patch_pos.permute(0, 3, 1, 2)  # (1, D, H, W)
        
        new_size = int(num_patches**0.5)
        patch_pos = nn.functional.interpolate(
            patch_pos, size=(new_size, new_size), mode='bicubic', align_corners=False
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, num_patches, dim)
        
        return torch.cat([cls_pos, patch_pos], dim=1)

class MicroModel(nn.Module):
    def __init__(self, num_classes=6, cnn_backbone='resnet18', embed_dim=512, 
                 transformer_depth=4, pretrained=True, T=16, max_T=32):
        super().__init__()
        self.T = T
        self.max_T = max_T
        
        self.frame_backbone = timm.create_model(cnn_backbone, pretrained=pretrained, features_only=True)
        feat_channels = self.frame_backbone.feature_info[-1]['num_chs']
        
        self.frame_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feat_channels, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )
        
        # Initialize position embedding with max expected temporal length
        self.pos_emb = nn.Parameter(torch.zeros(1, max_T, embed_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        
        self.temporal_transformer = SimpleTransformerEncoder(
            embed_dim=embed_dim, depth=transformer_depth, num_heads=8
        )
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        # x: (B, T, 3, H, W)
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        
        feats = self.frame_backbone(x)[-1]
        proj = self.frame_proj(feats)  # (B*T, D)
        proj = proj.view(B, T, -1)     # (B, T, D)
        
        # Use only the required positional embeddings
        pos_emb = self.pos_emb[:, :T, :]
        proj = proj + pos_emb
        
        encoded = self.temporal_transformer(proj)
        pooled = encoded.mean(dim=1)
        out = self.head(pooled)
        return out