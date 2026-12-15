import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from src.model import build_model
from src.tokenizer import TokenizadorUFCG


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(n) for n in cs]))


def construir_tabela_token_bytes(tokenizer, special_ids=(0,)) -> torch.Tensor:
    """Retorna tensor 1D (vocab_size,) com o total de bytes UTF-8 de cada token."""
    tok = tokenizer.tok if hasattr(tokenizer, "tok") else tokenizer
    special_set = set(special_ids)
    unicode_to_byte = {v: k for k, v in _bytes_to_unicode().items()}

    vocab_size = tok.get_vocab_size()
    bytes_list = []
    for tid in range(vocab_size):
        if tid in special_set:
            bytes_list.append(0)
        else:
            tok_str = tok.id_to_token(tid)
            raw_bytes = bytes([unicode_to_byte[ch] for ch in tok_str])
            bytes_list.append(len(raw_bytes))
    return torch.tensor(bytes_list, dtype=torch.int64)


@torch.no_grad()
def avaliar_bpb_exato(
    model: torch.nn.Module,
    val_ids: np.ndarray,
    token_bytes: torch.Tensor,
    context_length: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    token_bytes = token_bytes.to(device)

    n_seqs = (len(val_ids) - 1) // context_length
    total_tokens = n_seqs * context_length
    x_all = torch.tensor(val_ids[:total_tokens].reshape(n_seqs, context_length), dtype=torch.long)
    y_all = torch.tensor(
        val_ids[1 : total_tokens + 1].reshape(n_seqs, context_length), dtype=torch.long
    )

    total_nll_nats = 0.0
    total_valid_tokens = 0
    total_valid_bytes = 0

    for start in range(0, n_seqs, batch_size):
        xb = x_all[start : start + batch_size].to(device)
        yb = y_all[start : start + batch_size].to(device)

        logits = model(xb).float()
        loss_per_token = F.cross_entropy(
            logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none"
        )
        bytes_per_token = token_bytes[yb.view(-1)]
        mask = bytes_per_token > 0

        total_nll_nats += loss_per_token[mask].double().sum().item()
        total_valid_tokens += int(mask.sum().item())
        total_valid_bytes += int(bytes_per_token[mask].sum().item())

    val_loss = total_nll_nats / total_valid_tokens
    ppl = math.exp(val_loss)
    bpb = (total_nll_nats / math.log(2.0)) / total_valid_bytes

    return {
        "val_loss": val_loss,
        "perplexity": ppl,
        "bpb": bpb,
        "valid_tokens": total_valid_tokens,
        "valid_bytes": total_valid_bytes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avaliação exata de Loss, PPL e BPB")
    parser.add_argument("--config", type=str, required=True, help="Caminho para configs/*.json")
    parser.add_argument("--checkpoint", type=str, required=True, help="Caminho para checkpoints/*.pt")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TokenizadorUFCG(
        tokenizer_path=cfg["tokenizer"]["path"],
        eot_id=cfg["tokenizer"]["eot_id"],
    )
    token_bytes = construir_tabela_token_bytes(tokenizer, special_ids=(cfg["tokenizer"]["eot_id"],))

    model = build_model(cfg["model"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt.get("model") or ckpt.get("model_state_dict") or ckpt
    model.load_state_dict(state_dict)

    val_ids = np.load(cfg["data"]["val_tokens_file"])
    metrics = avaliar_bpb_exato(
        model=model,
        val_ids=val_ids,
        token_bytes=token_bytes,
        context_length=cfg["model"]["context_length"],
        batch_size=cfg["training"]["batch_size"],
        device=device,
    )
    print(json.dumps(metrics, indent=2))