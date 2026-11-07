"""the gguf writer lays a file out as ggml does."""

import unittest

from common import TIED, Reader, capture, tmpdir
from gguf_lite import KV_STRING, KV_U32, TYPE_F16, TYPE_F32, f32_bytes, write

N_LAYER = 30  # the tiny dense model's


class Writer(unittest.TestCase):
    """the writer lays a gguf out as ggml does."""

    def test_a_directions_file_is_written_back_byte_for_byte(self):
        d = tmpdir(self.addCleanup)
        dirs = capture(TIED, d / "dirs.gguf", "--keep-rows", "--positions", 2)
        r = Reader(dirs)
        write(d / "again.gguf", [(k, r.types[k], v) for k, v in r.kv.items()],
              [(name, info["ne"], info["type"], r.raw(name)) for name, info in r.tensors.items()])
        self.assertEqual((d / "again.gguf").read_bytes(), dirs.read_bytes())

    def test_trailing_unit_dimensions_are_dropped_as_ggml_drops_them(self):
        d = tmpdir(self.addCleanup)
        write(d / "t.gguf", [("k", KV_U32, 7), ("s", KV_STRING, "x")],
              [("v", [3, 1], TYPE_F32, f32_bytes([1, 2, 3])), ("m", [2, 1, 2], TYPE_F16, bytes(8))])
        r = Reader(d / "t.gguf")
        self.assertEqual(r.kv, {"k": 7, "s": "x"})
        self.assertEqual(r.tensors["v"]["ne"], [3])
        self.assertEqual(r.tensors["m"]["ne"], [2, 1, 2])
        self.assertEqual(r.tensor("v"), [1, 2, 3])
        self.assertEqual(r.tensor("m"), [0.0] * 4)
        # each tensor's data starts on the alignment
        self.assertEqual(r.tensors["m"]["offset"], 32)

    def test_data_of_the_wrong_size_is_refused(self):
        d = tmpdir(self.addCleanup)
        with self.assertRaises(ValueError):
            write(d / "t.gguf", [], [("v", [3], TYPE_F32, bytes(8))])

    def test_a_header_is_read_without_the_data(self):
        r = Reader(TIED, data=False)
        self.assertEqual(r.kv["general.architecture"], "llama")
        self.assertEqual(r.kv["llama.block_count"], N_LAYER)



if __name__ == "__main__":
    unittest.main()
