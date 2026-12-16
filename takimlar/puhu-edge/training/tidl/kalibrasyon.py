#!/usr/bin/env python3
"""Eğitim karelerinden iki ağ için kalibrasyon girdisi üret.

Kartta çalışan ön işlem ve kazanç uygulama kodu aynen kullanılır. Algılayıcının
girdisi ham kare değil, FP32 kazanç ağıyla iyileştirilmiş karedir.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ortak import goruntuler, kazanc_uygula, kucult, letterbox, oku, tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goruntuler", type=Path, required=True)
    p.add_argument("--kazanc", type=Path, required=True, help="gain_net.onnx")
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--adet", type=int, default=64)
    a = p.parse_args()
    ag = ort.InferenceSession(str(a.kazanc), providers=["CPUExecutionProvider"])
    for ad in ("gain_net", "detector"):
        (a.cikti / ad).mkdir(parents=True)
    for i, yol in enumerate(goruntuler(a.goruntuler)[:a.adet]):
        rgb, boyut = letterbox(oku(yol))
        ham = tensor(rgb)
        kucuk = kucult(ham)
        g, = ag.run(["gain"], {"lowres": kucuk})
        np.save(a.cikti / f"gain_net/{i:03}.npy", kucuk)
        np.save(a.cikti / f"detector/{i:03}.npy", kazanc_uygula(ham, g, boyut))
    print(f"{i+1} kare yazıldı")


if __name__ == "__main__":
    main()
