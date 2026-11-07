import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from data import PAD

EMBED_DIM = 128
FILTERS = 100
KERNEL_SIZES = [3, 4, 5]
LSTM_DIM = 128
BRANCH_DIM = 128
HIDDEN_DIM = 128
IMAGE_DIM = 512
DROPOUT = 0.5


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(EMBED_DIM, FILTERS, k) for k in KERNEL_SIZES)
        self.out_dim = FILTERS * len(KERNEL_SIZES)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens).transpose(1, 2)
        return torch.cat([conv(x).relu().amax(dim=2) for conv in self.convs], dim=1)


class BiLSTM(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD)
        self.lstm = nn.LSTM(EMBED_DIM, LSTM_DIM, batch_first=True, bidirectional=True)
        self.out_dim = LSTM_DIM * 2

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # packed so the backward pass doesn't start on padding
        packed = pack_padded_sequence(
            self.embedding(tokens), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return torch.cat([hidden[0], hidden[1]], dim=1)


class Model(nn.Module):
    def __init__(
        self, inputs: str, encoder: str, vocab_size: int, num_classes: int, indicators: bool
    ) -> None:
        super().__init__()
        self.inputs = inputs
        self.indicators = indicators
        width = 2 if indicators else 0
        if inputs != "image":
            self.encoder = TextCNN(vocab_size) if encoder == "textcnn" else BiLSTM(vocab_size)
            self.text_branch = nn.Sequential(
                nn.Linear(self.encoder.out_dim, BRANCH_DIM), nn.ReLU(), nn.Dropout(DROPOUT)
            )
            width += BRANCH_DIM
        if inputs != "text":
            self.image_branch = nn.Sequential(
                nn.Linear(IMAGE_DIM, BRANCH_DIM), nn.ReLU(), nn.Dropout(DROPOUT)
            )
            width += BRANCH_DIM
        self.classifier = nn.Sequential(
            nn.Linear(width, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, num_classes),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        image: torch.Tensor,
        available: torch.Tensor,
    ) -> torch.Tensor:
        # available columns are image, text; 0 zeroes that representation
        parts = []
        if self.inputs != "image":
            parts.append(self.text_branch(self.encoder(tokens, lengths)) * available[:, 1:2])
        if self.inputs != "text":
            parts.append(self.image_branch(image) * available[:, 0:1])
        if self.indicators:
            parts.append(available)
        return self.classifier(torch.cat(parts, dim=1))
