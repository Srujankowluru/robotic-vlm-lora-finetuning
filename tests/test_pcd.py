import numpy as np
import pytest

from vlg.data.pcd import _lzf_decompress, read_pcd, unpack_rgb


def _header(kind: str, w: int, h: int) -> bytes:
    return (f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb label\nSIZE 4 4 4 4 4\nTYPE F F F F U\n"
            f"COUNT 1 1 1 1 1\nWIDTH {w}\nHEIGHT {h}\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {w * h}\nDATA {kind}\n").encode()


def _cloud(w=4, h=3):
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(h * w, 3)).astype(np.float32)
    xyz[1] = np.nan
    rgb = (np.array([(10 << 16) | (20 << 8) | 30] * (h * w), np.uint32)).view(np.float32)
    lab = np.arange(h * w, dtype=np.uint32)
    return xyz, rgb, lab


def _lzf_literal(data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 32):
        chunk = data[i:i + 32]
        out.append(len(chunk) - 1)
        out += chunk
    return bytes(out)


@pytest.mark.parametrize("kind", ["binary", "binary_compressed", "ascii"])
def test_read_pcd_formats(tmp_path, kind):
    w, h = 4, 3
    xyz, rgb, lab = _cloud(w, h)
    if kind == "binary":
        rec = np.zeros(w * h, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4"), ("label", "<u4")])
        rec["x"], rec["y"], rec["z"], rec["rgb"], rec["label"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], rgb, lab
        body = rec.tobytes()
    elif kind == "binary_compressed":
        raw = b"".join(a.tobytes() for a in (xyz[:, 0].copy(), xyz[:, 1].copy(), xyz[:, 2].copy(), rgb, lab))
        comp = _lzf_literal(raw)
        body = np.array([len(comp), len(raw)], np.uint32).tobytes() + comp
    else:
        lines = [f"{x} {y} {z} {r} {l}" for (x, y, z), r, l in zip(xyz.tolist(), rgb.tolist(), lab.tolist())]
        body = ("\n".join(lines) + "\n").encode()
    p = tmp_path / "c.pcd"
    p.write_bytes(_header(kind, w, h) + body)
    pc = read_pcd(p)
    assert pc.organized and pc.fields["x"].shape == (h, w)
    assert np.allclose(pc.fields["z"].ravel(), xyz[:, 2], equal_nan=True)
    assert (pc.fields["label"].ravel() == lab).all()
    assert (unpack_rgb(pc.fields["rgb"])[0, 0] == [10, 20, 30]).all()


def test_lzf_backreference():
    # literal "ab", then back-reference length 4 at distance 2 -> "ababab"
    data = bytes([1]) + b"ab" + bytes([(2 << 5) | 0, 1])
    assert _lzf_decompress(data, 6) == b"ababab"
