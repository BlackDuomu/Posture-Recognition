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
        self.gate = nn.Linear(embed_dim, 1)

    def forward(self, tokens, active_mask=None):
        if active_mask is not None:
            active_mask = active_mask.bool()
            if not torch.all(active_mask.any(dim=1)):
                raise ValueError("At least one fusion token must be active for every sample")
            fused = self.encoder(tokens, src_key_padding_mask=~active_mask)
        else:
            fused = self.encoder(tokens)

        gate_logits = self.gate(fused)
        if active_mask is not None:
            gate_logits = gate_logits.masked_fill(
                ~active_mask.unsqueeze(-1), torch.finfo(gate_logits.dtype).min
            )
        gate_weights = torch.softmax(gate_logits, dim=1)
        return self.norm((fused * gate_weights).sum(dim=1))


CrossModalAttention = CrossModalFusion
