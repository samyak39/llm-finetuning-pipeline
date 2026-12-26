import unittest
from finetune import encode


class Tokenizer:
    eos_token_id = 0

    def encode(self, string, add_special_tokens):
        return list(map(ord, string))


class Encoding(unittest.TestCase):
    def test_mask(self):
        ids, labels = encode(Tokenizer(), {"prompt": "a", "completion": "b"})
        self.assertEqual(ids, [97, 10, 98, 0])
        self.assertEqual(labels, [-100, -100, 98, 0])

    def test_overflow(self):
        with self.assertRaises(ValueError):
            encode(Tokenizer(), {"prompt": "a", "completion": "b"}, 3)
