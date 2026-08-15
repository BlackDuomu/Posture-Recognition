import torch
import torch.nn as nn


class PoseTransformerEncoder(nn.Module):
    def __init__(self, input_dim=99, seq_len=50, embed_dim=128, num_heads=4,
                 num_layers=2, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.num_joints = 33
        self.bone_pairs = (
            (11, 12),
            (11, 13), (13, 15),
            (12, 14), (14, 16),
            (11, 23), (12, 24),
            (23, 24),
            (23, 25), (25, 27),
            (24, 26), (26, 28),
        )
        self.proj = nn.Linear(len(self.bone_pairs) * 3, embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        if x.dim() == 3:
            batch_size, sequence_length, _ = x.shape
            x = x.reshape(batch_size, sequence_length, self.num_joints, 3)
        if x.dim() != 4 or x.size(2) != self.num_joints or x.size(3) != 3:
            raise ValueError(
                "pose input must have shape (B,T,33,3) or flattened shape (B,T,99)"
            )

        bone_vectors = []
        for parent, child in self.bone_pairs:
            vector = x[:, :, child, :] - x[:, :, parent, :]
            norm = torch.linalg.norm(vector, dim=-1, keepdim=True).clamp_min(1e-6)
            bone_vectors.append(vector / norm)
        bones = torch.cat(bone_vectors, dim=-1)

        embedded = self.proj(bones)
        embedded = embedded + self.pos_embedding[:, :embedded.size(1), :]
        encoded = self.encoder(embedded)
        return self.norm(encoded.mean(dim=1))


class PoseTransformer(nn.Module):
    def __init__(self, num_classes=2, classify=False, **kwargs):
        super().__init__()
        self.encoder = PoseTransformerEncoder(**kwargs)
        self.classify = classify
        embed_dim = kwargs.get('embed_dim', 128)
        self.fc = nn.Linear(embed_dim, num_classes) if classify else nn.Identity()

    def forward(self, x):
        emb = self.encoder(x)
        return self.fc(emb)
