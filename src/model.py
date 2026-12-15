import torch
import torch.nn as nn
import torch.nn.functional as F
from llms_from_scratch.ch04 import GPTModel, LayerNorm, MultiHeadAttention

class SwiGLUFeedForward(nn.Module):
    """Camada Feed-Forward com ativação SwiGLU igual à usada no treino do Kaggle."""

    def __init__(self, cfg: dict):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        hidden_dim = cfg.get("swiglu_hidden_dim")
        if hidden_dim is None:
            raw_hidden = int(round((8 / 3) * emb_dim))
            hidden_dim = max(8, ((raw_hidden + 7) // 8) * 8)

        self.fc_gate = nn.Linear(emb_dim, hidden_dim, bias=cfg["qkv_bias"])
        self.fc_up = nn.Linear(emb_dim, hidden_dim, bias=cfg["qkv_bias"])
        self.fc_down = nn.Linear(hidden_dim, emb_dim, bias=cfg["qkv_bias"])
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.fc_gate(x))
        up = self.fc_up(x)
        return self.drop(self.fc_down(gate * up))

class TransformerBlockSwiGLU(nn.Module):
    """Bloco Transformer Pré-LayerNorm substituindo GELU FFN por SwiGLU."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        hidden_dim = cfg.get("swiglu_hidden_dim", int(8 * cfg["emb_dim"] / 3))
        self.ff = SwiGLUFeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModelSwiGLU(nn.Module):
    """Arquitetura GPT-2 modificada com blocos SwiGLU."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlockSwiGLU(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(tok_embeds + pos_embeds)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)


def build_model(model_cfg: dict) -> nn.Module:
    """Instancia GPTModel (Vanilla) ou GPTModelSwiGLU a partir do dicionário de configuração."""
    arch = model_cfg.get("architecture", "GPTModel")
    if arch == "GPTModel":
        return GPTModel(model_cfg)
    if arch == "GPTModelSwiGLU":
        return GPTModelSwiGLU(model_cfg)
    raise ValueError(f"Arquitetura desconhecida: {arch}")