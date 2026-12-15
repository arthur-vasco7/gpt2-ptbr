from pathlib import Path
from tokenizers import Tokenizer


class TokenizadorUFCG:
    """Wrapper para o tokenizador ByteLevel BPE de 16k treinado no corpus da UFCG."""

    def __init__(self, tokenizer_path: str = "my_tokenizer_16k/tokenizer.json", eot_id: int = 0):
        path = Path(tokenizer_path)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizador não encontrado em: {path}")
        self.tok = Tokenizer.from_file(str(path))
        self.eot_id = eot_id

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str, add_eot: bool = False) -> list[int]:
        ids = self.tok.encode(text).ids
        if add_eot:
            ids.append(self.eot_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def calcular_fertilidade(self, textos: list[str]) -> float:
        """Retorna a média de tokens gerados por palavra (separada por espaços)."""
        total_tokens = 0
        total_palavras = 0
        for texto in textos:
            palavras = texto.split()
            if not palavras:
                continue
            total_palavras += len(palavras)
            total_tokens += len(self.encode(texto, add_eot=False))
        return total_tokens / max(total_palavras, 1)