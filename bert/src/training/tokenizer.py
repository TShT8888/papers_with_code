import json
import re
from collections import Counter
from pathlib import Path


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


class SimpleBertTokenizer:
    def __init__(self, token_to_id: dict[str, int]) -> None:
        self.token_to_id = token_to_id
        self.id_to_token = {idx: token for token, idx in token_to_id.items()}

        self.pad_token_id = self.token_to_id["[PAD]"]
        self.unk_token_id = self.token_to_id["[UNK]"]
        self.cls_token_id = self.token_to_id["[CLS]"]
        self.sep_token_id = self.token_to_id["[SEP]"]
        self.mask_token_id = self.token_to_id["[MASK]"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def build(
        cls,
        texts: list[str],
        max_vocab_size: int = 8000,
        min_freq: int = 2,
    ) -> "SimpleBertTokenizer":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(cls.tokenize(text))

        token_to_id = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
        for token, count in counter.most_common(max_vocab_size - len(SPECIAL_TOKENS)):
            if count < min_freq:
                break
            token_to_id[token] = len(token_to_id)

        return cls(token_to_id)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+|[^\w\s]", text.lower())

    def encode(self, text: str) -> list[int]:
        return [self.token_to_id.get(token, self.unk_token_id) for token in self.tokenize(text)]

    def encode_pair(
        self,
        first_text: str,
        second_text: str,
        max_length: int,
    ) -> tuple[list[int], list[int], list[int]]:
        first_ids = self.encode(first_text)
        second_ids = self.encode(second_text)

        max_tokens = max_length - 3
        while len(first_ids) + len(second_ids) > max_tokens:
            if len(first_ids) > len(second_ids):
                first_ids.pop()
            else:
                second_ids.pop()

        input_ids = [self.cls_token_id] + first_ids + [self.sep_token_id] + second_ids + [
            self.sep_token_id
        ]
        token_type_ids = [0] * (len(first_ids) + 2) + [1] * (len(second_ids) + 1)
        attention_mask = [1] * len(input_ids)

        padding_length = max_length - len(input_ids)
        input_ids += [self.pad_token_id] * padding_length
        token_type_ids += [0] * padding_length
        attention_mask += [0] * padding_length

        return input_ids, token_type_ids, attention_mask

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.token_to_id, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "SimpleBertTokenizer":
        token_to_id = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(token_to_id)
