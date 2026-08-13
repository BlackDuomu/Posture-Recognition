import torch
import torch.nn as nn


class CrossModalFusion(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, num_layers=1, dim_feedforward=256, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        # 门控：学习每个模态的可信度权重，替代固定均值池化
        self.gate = nn.Linear(embed_dim, 1)

    def forward(self, tokens, active_mask=None):
        # active_mask: (B, M), True=模态存在, False=缺失
        if active_mask is not None:
            padding_mask = ~active_mask.bool()
            fused = self.encoder(tokens, src_key_padding_mask=padding_mask)
        else:
            fused = self.encoder(tokens)

        # 门控注意力池化：学习每个模态的贡献权重
        gate_logits = self.gate(fused)  # (B, M, 1)

        if active_mask is not None:
            # 缺失模态的 gate logit 设为 -inf，softmax 后权重为 0
            gate_logits = gate_logits.masked_fill(
                ~active_mask.bool().unsqueeze(-1), float('-inf')
            )

        gate_weights = torch.softmax(gate_logits, dim=1)  # (B, M, 1)
        fused = (fused * gate_weights).sum(dim=1)  # (B, D)
        return self.norm(fused)


CrossModalAttention = CrossModalFusion
