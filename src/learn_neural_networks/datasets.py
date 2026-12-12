"""Dataset loading, caching and down-sampling.

Two datasets are supported:

* ``mnist``     – handwritten digits 0..9 (28x28 grey, ~11 MB download)
* ``cats_dogs`` – the cat and dog classes of CIFAR-10 (32x32, converted to grey,
                  ~163 MB one-time download, cached afterwards as a small .npz)

Images are down-sampled to a tiny ``res x res`` grid so that the input layer only
has a handful of neurons that can actually be drawn on screen.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import pickle
import tarfile
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(
    os.environ.get("LNN_DATA_DIR", Path(__file__).resolve().parents[2] / "data")
)


@dataclass
class DatasetInfo:
    key: str
    name: str
    classes: list[str]
    description: str
    download_size: str
    raw_size: int  # side length of the raw images handed to `preprocess` (0 for text)
    cache_file: str
    kind: str = "image"  # image | text


DATASETS: dict[str, DatasetInfo] = {
    "mnist": DatasetInfo(
        key="mnist",
        name="MNIST digits (0–9)",
        classes=[str(i) for i in range(10)],
        description="Handwritten digits. Easy enough that even an 6×6 input "
        "reaches >85% accuracy.",
        download_size="11 MB",
        raw_size=28,
        cache_file="mnist.npz",
    ),
    "cats_dogs": DatasetInfo(
        key="cats_dogs",
        name="Cats vs. dogs (CIFAR-10)",
        classes=["cat", "dog"],
        description="Tiny photos of cats and dogs. A fully-connected network gets "
        "stuck at ~60% no matter how many pixels it sees. Switch the network type to "
        "Convolutional to reach ~70–75%.",
        download_size="163 MB (once)",
        raw_size=32,
        cache_file="cats_dogs.npz",
    ),
    "names": DatasetInfo(
        key="names",
        name="Baby names (32k)",
        classes=[],
        description="32,033 first names from US birth records (Karpathy's makemore). "
        "The transformer learns to invent new, name-like words one character at a time.",
        download_size="0.2 MB",
        raw_size=0,
        cache_file="names.txt",
        kind="text",
    ),
}
NAMES_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"

MNIST_URLS = {
    "x_train": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "y_train": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "x_test": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "y_test": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
# SHA-256 of the archive (its published MD5 c58f30108f718f92721af3b95e74349a was verified too)
CIFAR_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


class _CifarUnpickler(pickle.Unpickler):
    """CIFAR-10 is only distributed as pickles. Besides verifying the archive
    checksum we only allow the handful of numpy globals needed to rebuild arrays."""

    _ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"forbidden global {module}.{name}")
        return super().find_class(module, name)


# --------------------------------------------------------------------------- status


@dataclass
class DownloadStatus:
    state: str = "missing"  # missing | downloading | ready | error
    progress: float = 0.0
    message: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> dict:
        return {"state": self.state, "progress": self.progress, "message": self.message}


_status: dict[str, DownloadStatus] = {k: DownloadStatus() for k in DATASETS}
_raw_cache: dict[str, dict[str, np.ndarray]] = {}


def status(key: str) -> dict:
    st = _status[key]
    if st.state in ("missing", "ready") and (DATA_DIR / DATASETS[key].cache_file).exists():
        st.state, st.progress = "ready", 1.0
    return st.as_dict()


def ensure_download(key: str) -> dict:
    """Start a background download if the dataset is not cached yet."""
    st = _status[key]
    with st.lock:
        if status(key)["state"] in ("ready", "downloading"):
            return st.as_dict()
        st.state, st.progress, st.message = "downloading", 0.0, "starting…"
    threading.Thread(target=_download_worker, args=(key,), daemon=True).start()
    return st.as_dict()


def _download_worker(key: str) -> None:
    st = _status[key]
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if key == "mnist":
            _download_mnist(st)
        elif key == "cats_dogs":
            _download_cifar_cats_dogs(st)
        elif key == "names":
            text = _fetch(NAMES_URL, st, 0.0, 1.0).decode("utf-8")
            (DATA_DIR / DATASETS["names"].cache_file).write_text(text, encoding="utf-8")
        st.state, st.progress, st.message = "ready", 1.0, "done"
    except Exception as exc:  # noqa: BLE001 - report anything to the UI
        st.state, st.message = "error", f"{type(exc).__name__}: {exc}"


def _fetch(url: str, st: DownloadStatus, lo: float, hi: float) -> bytes:
    """Download `url` into memory, reporting progress in the range [lo, hi]."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "learn-neural-networks"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 # nosec B310
        total = int(resp.headers.get("Content-Length") or 0)
        buf = io.BytesIO()
        done = 0
        while chunk := resp.read(1 << 16):
            buf.write(chunk)
            done += len(chunk)
            if total:
                st.progress = lo + (hi - lo) * done / total
                st.message = f"{done / 1e6:.1f} / {total / 1e6:.1f} MB"
    return buf.getvalue()


def _download_mnist(st: DownloadStatus) -> None:
    arrays = {}
    for i, (name, url) in enumerate(MNIST_URLS.items()):
        data = gzip.decompress(_fetch(url, st, i / 4, (i + 1) / 4))
        offset = 16 if name.startswith("x") else 8
        arr = np.frombuffer(data, dtype=np.uint8, offset=offset)
        arrays[name] = arr.reshape(-1, 28, 28) if name.startswith("x") else arr
    np.savez_compressed(DATA_DIR / DATASETS["mnist"].cache_file, **arrays)


def _download_cifar_cats_dogs(st: DownloadStatus) -> None:
    blob = _fetch(CIFAR_URL, st, 0.0, 0.95)
    if hashlib.sha256(blob).hexdigest() != CIFAR_SHA256:
        raise ValueError("CIFAR-10 archive checksum mismatch")
    st.message = "extracting cats and dogs…"
    xs = {"train": [], "test": []}
    ys = {"train": [], "test": []}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar.getmembers():
            base = os.path.basename(member.name)
            if not (base.startswith("data_batch") or base == "test_batch"):
                continue
            split = "test" if base == "test_batch" else "train"
            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            d = _CifarUnpickler(fobj, encoding="bytes").load()  # nosec B301 - checksum + allowlist
            labels = np.array(d[b"labels"])
            keep = (labels == 3) | (labels == 5)  # 3 = cat, 5 = dog
            rgb = d[b"data"][keep].reshape(-1, 3, 32, 32).astype(np.float32)
            grey = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
            xs[split].append(grey.round().astype(np.uint8))
            ys[split].append((labels[keep] == 5).astype(np.uint8))
    np.savez_compressed(
        DATA_DIR / DATASETS["cats_dogs"].cache_file,
        x_train=np.concatenate(xs["train"]),
        y_train=np.concatenate(ys["train"]),
        x_test=np.concatenate(xs["test"]),
        y_test=np.concatenate(ys["test"]),
    )


# --------------------------------------------------------------------------- preprocessing


def area_matrix(src: int, dst: int) -> np.ndarray:
    """Matrix M (dst x src) so that M @ img @ M.T is an area-averaging resize."""
    m = np.zeros((dst, src))
    scale = src / dst
    for i in range(dst):
        a, b = i * scale, (i + 1) * scale
        for j in range(int(a), int(np.ceil(b))):
            overlap = min(b, j + 1) - max(a, j)
            if overlap > 0:
                m[i, j] = overlap
        m[i] /= m[i].sum()
    return m


def preprocess(key: str, images: np.ndarray, res: int) -> np.ndarray:
    """Raw uint8 images (n, raw, raw) -> float32 network inputs (n, res*res) in [0, 1]."""
    x = np.asarray(images, dtype=np.float32) / 255.0
    if key == "mnist":
        x = x[:, 4:24, 4:24]  # digits live in the central 20x20 box
    m = area_matrix(x.shape[1], res)
    small = (m @ x @ m.T).astype(np.float32)  # batched matmul: M · img · Mᵀ
    if key == "mnist":
        # thin strokes get very faint when down-sampled - re-stretch to full range
        small /= np.maximum(small.max(axis=(1, 2), keepdims=True), 1e-6)
    else:
        # per-image contrast stretch for photos
        lo = small.min(axis=(1, 2), keepdims=True)
        hi = small.max(axis=(1, 2), keepdims=True)
        small = (small - lo) / np.maximum(hi - lo, 1e-6)
    return small.reshape(len(small), res * res).astype(np.float32)


def load_raw(key: str) -> dict[str, np.ndarray]:
    if key not in _raw_cache:
        path = DATA_DIR / DATASETS[key].cache_file
        if not path.exists():
            raise FileNotFoundError(f"dataset '{key}' has not been downloaded yet")
        with np.load(path) as f:
            _raw_cache[key] = {k: f[k] for k in f.files}
    return _raw_cache[key]


@dataclass
class PreparedData:
    key: str
    res: int
    classes: list[str]
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def prepare(key: str, res: int) -> PreparedData:
    raw = load_raw(key)
    return PreparedData(
        key=key,
        res=res,
        classes=DATASETS[key].classes,
        x_train=preprocess(key, raw["x_train"], res),
        y_train=raw["y_train"].astype(np.int64),
        x_test=preprocess(key, raw["x_test"], res),
        y_test=raw["y_test"].astype(np.int64),
    )


# --------------------------------------------------------------------------- text

CHARS = ".abcdefghijklmnopqrstuvwxyz"  # '.' marks both the start and the end of a name


@dataclass
class TextData:
    words_train: list[str]
    words_val: list[str]
    known: set[str]  # every name of the dataset (to tell memorised from invented names)
    x_train: np.ndarray  # (n, T) input tokens
    y_train: np.ndarray  # (n, T) next tokens, -1 = padding
    x_val: np.ndarray
    y_val: np.ndarray


def encode_word(word: str, context: int) -> tuple[np.ndarray, np.ndarray]:
    """'emma' → x = [. e m m a], y = [e m m a .] (padded with -1 targets)."""
    seq = [0] + [CHARS.index(c) for c in word[: context - 1]] + [0]
    x = np.zeros(context, dtype=np.int64)
    y = np.full(context, -1, dtype=np.int64)
    x[: len(seq) - 1] = seq[:-1]
    y[: len(seq) - 1] = seq[1:]
    return x, y


def prepare_text(context: int = 16) -> TextData:
    path = DATA_DIR / DATASETS["names"].cache_file
    if not path.exists():
        raise FileNotFoundError("dataset 'names' has not been downloaded yet")
    words = [w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines()]
    words = [w for w in words if w and all(c in CHARS[1:] for c in w)]
    order = np.random.default_rng(42).permutation(len(words))
    n_val = len(words) // 10
    val = [words[i] for i in order[:n_val]]
    train = [words[i] for i in order[n_val:]]
    enc = lambda ws: tuple(np.stack(a) for a in zip(*(encode_word(w, context) for w in ws), strict=True))  # noqa: E731
    x_train, y_train = enc(train)
    x_val, y_val = enc(val)
    return TextData(train, val, set(words), x_train, y_train, x_val, y_val)
