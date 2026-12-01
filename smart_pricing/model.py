import torch
import torch.nn as nn


class AttentionBiLSTM(nn.Module):
    """Attention BiLSTM multimodal price regressor."""

    def __init__(
        self,
        vocab_size,
        embed_dim,
        lstm_hidden,
        numeric_size,
        numeric_hidden,
        dense_post_concat,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=0
        )

        with torch.no_grad():
            self.embedding.weight[0].fill_(0.0)

        self.numeric_branch = nn.Sequential(
            nn.Linear(numeric_size, numeric_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.lstm = nn.LSTM(
            embed_dim,
            lstm_hidden,
            batch_first=True,
            bidirectional=True,
        )

        self.attn = nn.Linear(lstm_hidden * 2, 1)
        self.attn_dropout = nn.Dropout(0.3)

        self.post_concat_dense = nn.Sequential(
            nn.Linear(
                lstm_hidden * 2 + numeric_hidden,
                dense_post_concat,
            ),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.fc = nn.Sequential(
            nn.Linear(dense_post_concat, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x_text, x_num):
        emb = self.embedding(x_text)

        lstm_out, _ = self.lstm(emb)

        attn_scores = self.attn(lstm_out)
        attn_weights = torch.softmax(
            attn_scores + 1e-8,
            dim=1,
        )
        attn_weights = self.attn_dropout(attn_weights)

        context = torch.sum(
            attn_weights * lstm_out,
            dim=1,
        )

        num_feat = self.numeric_branch(x_num)

        combined = torch.cat(
            [context, num_feat],
            dim=1,
        )

        combined = self.post_concat_dense(combined)
        out = self.fc(combined).squeeze(1)

        return torch.where(
            torch.isfinite(out),
            out,
            torch.zeros_like(out),
        )