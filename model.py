import torch
from torch import nn


class OneLayerTransformer(nn.Module):
    def __init__(self, modulus, d_model=128, n_heads=4, dropout=0.0):
        super().__init__()

        self.modulus = modulus
        self.token_embedding = nn.Embedding(modulus, d_model)

        # Distinguishes the first and second operands.
        self.position_embedding = nn.Embedding(2, d_model)

        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(d_model)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.mlp_norm = nn.LayerNorm(d_model)

        self.output = nn.Linear(d_model, modulus)

    def forward(self, pairs):
        # pairs: tensor with shape [batch_size, 2]
        batch_size = pairs.shape[0]

        positions = torch.arange(
            2,
            device=pairs.device,
        ).unsqueeze(0).expand(batch_size, -1)

        x = (
            self.token_embedding(pairs)
            + self.position_embedding(positions)
        )

        # One full self-attention layer.
        attended, _ = self.attention(x, x, x)
        x = self.attention_norm(x + attended)

        # One MLP layer applied to every token.
        transformed = self.mlp(x)
        x = self.mlp_norm(x + transformed)

        # Combine the two operand representations.
        pooled = x.mean(dim=1)

        # One logit for every possible result from 0 to modulus - 1.
        logits = self.output(pooled)
        return logits