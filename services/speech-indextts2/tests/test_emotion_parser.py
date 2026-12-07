"""Offline parser boundary tests; these do not simulate Qwen semantic accuracy."""
import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from speech_runtime.domain import Failure
from speech_runtime.worker import EMOTION_LABELS, IndexEngine, _ordered_emotion_scores


class EmotionParsing(unittest.TestCase):
    def test_label_order_independent_of_dictionary_order(self):
        scores = {label: i / 10 for i, label in reversed(list(enumerate(EMOTION_LABELS)))}
        self.assertEqual(_ordered_emotion_scores(scores), [i / 10 for i in range(8)])

    def test_each_dimension_is_preserved(self):
        for label in EMOTION_LABELS:
            with self.subTest(label=label):
                raw = dict.fromkeys(reversed(EMOTION_LABELS), 0.0)
                raw[label] = 1.2
                values = _ordered_emotion_scores(raw)
                self.assertEqual(values[EMOTION_LABELS.index(label)], 1.2)
                self.assertEqual(sum(values), 1.2)

    def test_invalid_labels_fail_closed(self):
        valid = dict.fromkeys(EMOTION_LABELS, 0.0)
        for raw in [None, [], {}, {**valid, "private": 1}, {k: v for k, v in valid.items() if k != "calm"}]:
            with self.subTest(raw=raw), self.assertRaises(Failure) as caught:
                _ordered_emotion_scores(raw)
            self.assertEqual(caught.exception.code, "emotion_parser_invalid")

    def test_invalid_scores_fail_closed(self):
        for value in [True, None, "0.3", float("nan"), float("inf"), -0.1, 1.21]:
            with self.subTest(value=value), self.assertRaises(Failure):
                _ordered_emotion_scores({**dict.fromkeys(EMOTION_LABELS, 0.0), "calm": value})

    def engine(self, raw):
        engine = IndexEngine("unused")
        engine.model = Mock()
        engine.model.qwen_emo.inference.return_value = raw
        engine.model.normalize_emo_vec.side_effect = lambda values, apply_bias: values
        return engine

    def torch(self):
        return types.SimpleNamespace(inference_mode=contextlib.nullcontext, cuda=Mock(), __version__="stub", version=types.SimpleNamespace(cuda="stub"))

    def test_generate_uses_labels_and_preserves_negation_input(self):
        # Fixtures verify routing and preservation, NOT desired model scores.
        for text in ["父亲教女儿核货，轻声、熟悉而认真。", "尚未意识到袭击，不故作惊悚。", "感到恐惧，惊慌地说话。"]:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                raw = dict.fromkeys(reversed(EMOTION_LABELS), 0.0)
                raw["calm"] = 0.3
                engine = self.engine(raw)
                output = Path(tmp) / "test.wav"
                engine.model.infer.side_effect = lambda **kwargs: output.write_bytes(b"test")
                with patch.dict(sys.modules, {"torch": self.torch()}):
                    engine.generate(Path("reference"), {"text": "记住这道缺口。", "emotion_text": text}, output)
                engine.model.qwen_emo.inference.assert_called_once_with(text)
                self.assertEqual(engine.model.infer.call_args.kwargs["emo_vector"], [0.0] * 7 + [0.3])

    def test_bad_parser_never_starts_audio_generation(self):
        engine = self.engine({"afraid": 0.7})
        with patch.dict(sys.modules, {"torch": self.torch()}), self.assertRaises(Failure):
            engine.generate(Path("reference"), {"text": "test", "emotion_text": "test"}, Path("unused.wav"))
        engine.model.infer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
