"""Carrega/salva um tokenizer BPE JSON local usando o adaptador opcional."""
import tempfile
from pathlib import Path


def main() -> None:
    try:
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    except ImportError:
        print('Instale a integração opcional: pip install "minitorch[tokenizers]"')
        return

    from minitorch.tokenizers import HuggingFaceTokenizer

    backend = Tokenizer(models.BPE(unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.train_from_iterator(
        ["MiniTorch aprende deep learning", "deep learning com NumPy"],
        trainers.BpeTrainer(vocab_size=64, special_tokens=["[UNK]"]),
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "tokenizer.json"
        backend.save(str(path))
        tokenizer = HuggingFaceTokenizer.from_file(path)
        ids = tokenizer.encode("MiniTorch")
        print("IDs:", ids.tolist())
        print("Texto:", tokenizer.decode(ids))
        print("Vocabulário:", tokenizer.vocab_size)


if __name__ == "__main__":
    main()
