"""Geçici CPU ortamında python -m unittest discover -s tests ile çalıştırılır.
Test için ayrıca onnx==1.14.1 gerekir. Tüm örnekler geçici dizinde üretilir.
"""
import json
import os
from pathlib import Path
import shutil
import struct
import socket
import threading
from time import monotonic, sleep
from zipfile import ZipFile
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from urllib.request import urlopen

import cv2
import numpy as np
import onnx
from onnx import helper as h, numpy_helper

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
import kamera
import demo_live
from boru import akis
from paketle import paketle, dogrula
import ortak
from ortak import iou, kucult, ASAMALAR
from degerlendir import ap50, degerlendir
from ortak import ADIMLAR, Uygulama, decode, kazanc_uygula, letterbox, nms, tensor


class Hesap(unittest.TestCase):
    def test_cozum(self):
        p = [np.full((1, 7, 640//s, 640//s), -40, np.float32) for s in ADIMLAR]
        p[1][0, :, 3, 2] = [.5, .25, np.log(2), 0, 0, -40, 0]
        p[2][0, :, 15, 4] = [0, 0, 0, 0, 5, 5, 5]  # Dolguda kalır.
        sonuc = decode(p, (640, 320))
        self.assertEqual(sonuc.dtype, np.float32)
        self.assertEqual(len(decode(p, (640, 320), .25)), 0)
        np.testing.assert_allclose(sonuc, [[24/640, 44/320, 56/640, 60/320, .25, 1]])

    def test_nms(self):
        a = np.array([[0, 0, 4, 4, .6, 1], [0, 0, 4, 4, .7, 0],
                      [1, 0, 5, 4, .9, 0], [6, 6, 8, 8, .5, 0]])
        np.testing.assert_equal(nms(a, .65), a[[2, 1, 3, 0]])
        np.testing.assert_equal(nms(a, .45), a[[2, 3, 0]])

    def test_eski_nms_ile_ayni(self):
        rng = np.random.default_rng(42)
        for n, esik in [(0, .65), (100, .45), (16800, .65)]:
            a = rng.random((n, 6)).astype(np.float32)
            a[:, 2:4] += a[:, :2]
            a[:, 4:] = np.round(a[:, 4:]*[10, 1])
            eski = []
            for c in (0, 1):
                i = np.flatnonzero(a[:, 5] == c)
                i = i[np.argsort(-a[i, 4], kind="stable")]
                for _ in range(100):
                    if not len(i):
                        break
                    eski.append(i[0])
                    i = i[1:][iou(a[i[0]], a[i[1:]]) <= esik]
            np.testing.assert_array_equal(nms(a, esik), a[eski])

    def test_bastirilan_gruptan_sonra_devam(self):
        a = np.tile(np.array([0, 0, 1, 1, .5, 0], np.float32), (400, 1))
        a[300:, 0] = np.arange(1, 101)
        a[300:, 2] = a[300:, 0] + 1
        np.testing.assert_array_equal(nms(a), a[[0, *range(300, 399)]])

    def test_yuvarlama_ve_ortalama(self):
        rgb, boyut = letterbox(np.zeros((541, 960, 3), np.uint8))
        self.assertEqual(boyut, (640, 361))
        rgb[0, 0] = 7
        k = kucult(tensor(rgb))
        self.assertEqual(k.dtype, np.float32)
        np.testing.assert_allclose(k[0, :, 0, 0], 7/255/16)

    def test_ap(self):
        g = [np.array([[0, 0, 2, 2, 0]]), np.array([[0, 0, 2, 2, 0]])]
        t = [np.array([[0, 0, 1, 2, .9, 0], [0, 0, 2, 2, .8, 0]]),
             np.array([[0, 0, 2, 2, .7, 0]])]
        self.assertAlmostEqual(ap50(g, t, 0), (51 + 50*2/3) / 101)
        self.assertIsNone(ap50(g, t, 1))
        self.assertEqual(ap50(g, [[], []], 0), 0)

    def test_renk_dolgu(self):
        rgb, boyut = letterbox(np.full((4, 2, 3), [255, 0, 100], np.uint8))
        ham = tensor(rgb)
        iyi = kazanc_uygula(ham, 2, boyut)
        self.assertEqual(iyi.dtype, np.float32)
        np.testing.assert_allclose(iyi[0, :, 0, 0], [200/255, 0, 1])
        np.testing.assert_allclose(iyi[0, :, 0, 320], 114/255)

    def test_yetenek(self):
        for kip, beklenen in [(1, True), (0x4000, False), (3, False), (0x8000, False)]:
            veri = struct.pack("16s32s32sIIIIII", b"uvcvideo", b"", b"usb", 0,
                               kamera.DEVICE_CAPS | 1, kip | kamera.STREAMING, 0, 0, 0)
            with patch("kamera.fcntl.ioctl", return_value=veri):
                self.assertEqual(kamera.uygun(1), beklenen)

    def test_kopma_ve_bicim(self):
        dur = MagicMock()
        dur.is_set.return_value = False
        yol = MagicMock()
        ayar = MagicMock(low_light_lock=False, kamera=yol, genislik=160, yukseklik=120, fps=2)
        aygit = MagicMock()
        alanlar = {}
        aygit.set.side_effect = alanlar.__setitem__
        aygit.get.side_effect = alanlar.get
        kare = np.zeros((120, 160, 3), np.uint8)
        aygit.read.side_effect = [(True, kare), (False, None), (True, kare)]
        with patch("kamera.denetim", return_value=0), patch("kamera.uygun", return_value=True), patch("kamera.cv2.VideoCapture",
                                                           return_value=aygit) as ac:
            akis = kamera.kameradan(dur, ayar, kamera.Kontroller())
            self.assertIs(next(akis), kare)
            self.assertIsNone(next(akis))
            self.assertIs(next(akis), kare)
            akis.close()
            ac.assert_called_with(str(yol), cv2.CAP_V4L2)
            self.assertEqual(aygit.release.call_count, 2)
            aygit.set.side_effect = None
            ayar.fps = 10
            with self.assertRaises(ValueError):
                kamera.ayarla(aygit, "YUYV", ayar)

    def test_istemci_siniri(self):
        dur = threading.Event()
        http = demo_live.sunucu("127.0.0.1:0", demo_live.SonKare(), dur)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        self.addCleanup(dur.set)
        soketler = []
        for _ in range(5):
            s = socket.create_connection(http.server_address, timeout=3)
            self.addCleanup(s.close)
            soketler.append(s)
        self.assertEqual(soketler[-1].recv(1), b"")
        self.assertEqual(soketler[0].recv(1), b"")

    def test_geri_yukleme(self):
        eski = {kamera.POZ_OTOMATIK: 3, kamera.POZ: 80, kamera.KAZANC: 10}
        durum = eski.copy()

        def ayarla(fd, kod, deger=None):
            if kod not in durum:
                raise OSError
            if deger is not None:
                durum[kod] = deger
            return durum[kod]

        with patch("kamera.denetim", ayarla):
            with kamera.kilitle(1, True, 50, 16):
                self.assertEqual(durum[kamera.POZ], 50)
                self.assertEqual(durum[kamera.KAZANC], 16)
            self.assertEqual(durum, eski)


def modeller(dizin):
    def bilgi(ad, kanal, boy):
        return h.make_tensor_value_info(ad, onnx.TensorProto.FLOAT, [1, kanal, boy, boy])

    def kaydet(ad, girdi, cikti, dugum, agirlik):
        grafik = h.make_graph(dugum, ad, [girdi], cikti,
                              [numpy_helper.from_array(np.array(d, np.float32), k)
                               for k, d in agirlik.items()])
        m = h.make_model(grafik, ir_version=8, opset_imports=[h.make_opsetid("", 13)])
        onnx.checker.check_model(m)
        onnx.save(m, dizin / (ad + ".onnx"))

    kaydet("gain_net", bilgi("lowres", 3, 160), [bilgi("gain", 3, 640)],
           [h.make_node("Conv", ["lowres", "w", "b"], ["y"]),
            h.make_node("Resize", ["y", "", "s"], ["gain"], mode="nearest")],
           {"w": np.zeros((3, 3, 1, 1)), "b": [2]*3, "s": [1, 1, 4, 4]})
    w = np.zeros((7, 3, 1, 1))
    w[4, 0] = 40
    kaydet("detector", bilgi("image", 3, 640), [bilgi(f"p{s}", 7, 640//s) for s in ADIMLAR],
           [h.make_node("Conv", ["image", "w", "b"], [f"p{s}"], strides=[s, s])
            for s in ADIMLAR], {"w": w, "b": [0, 0, 0, 0, -30, 10, 10]})


class TidlHazir(unittest.TestCase):
    """Uzak çekirdek kanalları kurulmadıysa TIDL'e girmeden açık hatayla durulur."""

    def sahte(self, kanal, calisan, uptime):
        kok = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(kok))
        (kok / "rpmsg").mkdir()
        for i in range(kanal):
            (kok / "rpmsg" / f"virtio{i}.ti.ipc4.ping-pong.-1.14").mkdir()
            (kok / "rpmsg" / f"virtio{i}.rpmsg_ctrl.0.0").mkdir()
        for i, durum in enumerate(["running"] * calisan + ["offline"]):
            (kok / "rproc" / f"remoteproc{i}").mkdir(parents=True)
            (kok / "rproc" / f"remoteproc{i}" / "state").write_text(durum + "\n")
        (kok / "uptime").write_text(f"{uptime} 1.0\n")
        return patch.multiple("ortak", RPMSG=kok / "rpmsg", RPROC=kok / "rproc",
                              UPTIME=kok / "uptime")

    def test_hazir(self):
        with self.sahte(3, 3, 500):
            ortak.tidl_hazir()

    def test_kanal_yok(self):
        with self.sahte(0, 3, 500), self.assertRaisesRegex(RuntimeError, r"\(0/3\).*yeniden başlat"):
            ortak.tidl_hazir()

    def test_sysfs_yok(self):
        with patch.multiple("ortak", RPMSG=Path("/yok/rpmsg"), RPROC=Path("/yok/rproc")):
            ortak.tidl_hazir()


class Akis(unittest.TestCase):
    def setUp(self):
        gecici = tempfile.TemporaryDirectory()
        self.addCleanup(gecici.cleanup)
        self.d = Path(gecici.name)
        modeller(self.d)
        self.g = self.d / "goruntuler"
        self.g.mkdir()
        (self.d / "etiketler").mkdir()
        (self.d / "siniflar.txt").write_text("Insan\nArac\n")
        self.kare = np.zeros((320, 640, 3), np.uint8)
        self.kare[24, 24, 2] = 128
        cv2.imwrite(str(self.g / "a.png"), self.kare)
        (self.d / "etiketler/a.txt").write_text("0 0.0375 0.075 0.0125 0.025\n"
                                               "1 0.0375 0.075 0.0125 0.025\n")
        self.demo = [sys.executable, str(KOK / "src/demo_live.py"), "--cpu", "--model",
                     str(self.d), "--source"]

    def test_degerlendirme(self):
        ortam = dict(os.environ, TEST_SETI=str(self.d), CIKTI_DIZINI=str(self.d),
                     TAKIM_DIZINI=str(KOK))
        subprocess.run([KOK / "degerlendir.sh", "--cpu", "--model", self.d],
                       check=True, env=ortam, timeout=20)
        sonuc = json.loads((self.d / "sonuc.json").read_text())
        self.assertEqual(sonuc["metrik_degeri"], 1)
        self.assertEqual(sonuc["ornek_sayisi"], 1)
        self.assertGreater(sonuc["ek_metrikler"]["fps_boru_hatti"], 0)
        for ad in ("Insan", "Arac"):
            self.assertEqual(sonuc["ek_metrikler"]["GT_" + ad], 1)
        self.assertAlmostEqual(sonuc["fps"] * sonuc["gecikme_ort_ms"], 1000)

    def test_boru_olcumu(self):
        uygulama = Uygulama(self.d, True)
        with patch("degerlendir.oku", wraps=demo_live.oku) as oku:
            sonuc = degerlendir(uygulama, self.d, boru_hatti=True)
            self.assertEqual(oku.call_count, 2)
        self.assertGreater(sonuc["ek_metrikler"]["fps_boru_hatti"], 0)
        self.assertAlmostEqual(sonuc["fps"] * sonuc["gecikme_ort_ms"], 1000)

    def test_boru_sonucu(self):
        uygulama = Uygulama(self.d, True)
        kutu, iyi, boyut, _ = uygulama.calistir(self.kare, .3)
        with uygulama.boru_olcumu():
            (tampon, _, gelen, sonuc), = akis(uygulama, [(self.kare, 0)], .3)
        self.assertEqual(boyut, gelen)
        np.testing.assert_array_equal(tampon.ham, iyi)
        np.testing.assert_array_equal(sonuc, kutu)

    def test_baslik_sigiyor(self):
        bilgi = "TIDL oturumu | 30 FPS (son 1 sn) | onceki gecikme 123.4 ms"
        iyi = np.zeros((1, 3, 320, 640), np.float32)
        for w in (320, 640):
            pano = demo_live.goster(self.kare, iyi, (w, 320), [], bilgi)
            self.assertTrue(pano[:40, w:].any())
            self.assertFalse(pano[:40, -4:].any())

    def test_boru_hatasinda_ayar(self):
        uygulama = Uygulama(self.d, True)
        self.assertEqual(cv2.getNumThreads(), 4)
        with self.assertRaisesRegex(ValueError, "okuma"):
            with uygulama.boru_olcumu():
                self.assertEqual(cv2.getNumThreads(), 1)
                with patch.object(uygulama, "hazirla", side_effect=ValueError("okuma")):
                    list(akis(uygulama, [(self.kare, 0)], .3))
        self.assertEqual(cv2.getNumThreads(), 4)
        uygulama.calistir(self.kare)

    def test_algilayici_hatasi_kilitlemez(self):
        # Bir algılayıcı hata verince hat durmalı ve hata tüketiciye ulaşmalı.
        for canli, cift in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(canli=canli, cift=cift):
                uygulama = Uygulama(self.d, True, is_parcacigi=1, cift=cift)
                asil, sayac = uygulama.tespit_et, iter(range(10**6))

                def tespit(*a, **k):
                    if next(sayac) == 4:
                        raise RuntimeError("c7x")
                    sleep(.01)
                    return asil(*a, **k)

                kaynak = ((np.full_like(self.kare, i % 200), i) for i in range(10**6))
                sonuc = []

                def kos():
                    try:
                        for _ in akis(uygulama, kaynak, .3, threading.Event() if canli else None):
                            pass
                    except RuntimeError as hata:
                        sonuc.append(hata)

                with patch.object(uygulama, "tespit_et", side_effect=tespit):
                    isci = threading.Thread(target=kos, daemon=True)
                    isci.start()
                    isci.join(10)
                self.assertFalse(isci.is_alive(), "boru hattı kilitlendi")
                self.assertEqual([str(h) for h in sonuc], ["c7x"])

    def test_canli_bitis_isareti_atilmaz(self):
        # Ortak çıkış doluyken bitiş işareti yeni kare yüzünden atılmamalı.
        uygulama = Uygulama(self.d, True, is_parcacigi=1, cift=True)
        asil = uygulama.tespit_et

        def tespit(tampon, ot=None):
            if ot is uygulama.tespitler[1]:
                sleep(.2)
            return asil(tampon, ot=ot)

        with patch.object(uygulama, "tespit_et", side_effect=tespit):
            for _ in range(3):
                kaynak = ((np.full_like(self.kare, i), i) for i in range(9))
                gelen = []
                for _, i, _, _ in akis(uygulama, kaynak, .3, threading.Event()):
                    gelen.append(i)
                    sleep(.15)  # Yavaş tüketici: ortak çıkış dolar, eski girdiler atılır.
                self.assertEqual(gelen, sorted(gelen))
                self.assertEqual(gelen[-1], 8)

    def test_canli_opencv_ayari(self):
        baslat = threading.Thread.start
        for ek, sayi in [([], 1), (["--ardisik"], 4)]:
            komut = ["demo_live", "--cpu", "--model", str(self.d), "--web", "localhost:0", *ek]
            ayarlar = []
            with patch.object(sys, "argv", komut), patch("demo_live.signal"), \
                    patch("demo_live.sunucu"), patch("demo_live.kameradan", return_value=[self.kare]), \
                    patch.object(threading.Thread, "start", autospec=True, side_effect=baslat) as basla, \
                    patch.object(cv2, "setNumThreads", side_effect=lambda n: ayarlar.append((n, basla.called))):
                demo_live.main()
            self.assertTrue(basla.called)
            self.assertEqual(ayarlar, [(sayi, False)])

    def test_duzlemler(self):
        uygulama = Uygulama(self.d, True)
        rng = np.random.default_rng(7)
        for h, w in [(576, 1024), (960, 541), (541, 960), (640, 640)]:
            kare = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            rgb, boyut = letterbox(kare)
            ham = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255
            kucuk = ham.reshape(1, 3, 160, 4, 160, 4).mean(axis=(3, 5))
            _, iyi, gelen, _ = uygulama.calistir(kare)
            self.assertEqual(boyut, gelen)
            np.testing.assert_array_equal(uygulama.rgb, rgb)
            np.testing.assert_allclose(uygulama.tampon.kucuk, kucuk, atol=1e-6, rtol=0)
            beklenen = kazanc_uygula(ham, 2, boyut)
            np.testing.assert_allclose(iyi, beklenen, atol=1e-6, rtol=0)

    def test_tampon_devri(self):
        for ardisik, cift in ((True, False), (False, False), (False, True)):
            uygulama = Uygulama(self.d, True, is_parcacigi=4 if ardisik else 1, cift=cift)
            self.assertEqual(len(uygulama.tespitler), 1 + cift)
            kaynak = ((np.full_like(self.kare, i), i) for i in range(16 + cift))
            gelen = []
            for tampon, i, boyut, kutu in akis(uygulama, kaynak, .3, ardisik=ardisik):
                gelen.append(i)
                self.assertEqual(boyut, (640, 320))
                self.assertEqual(len(kutu), 0)
                self.assertTrue((tampon.bgr[:320] == i).all())
                self.assertTrue((tampon.ham[:, :, :320] == np.float32(2*i/255)).all())
            self.assertEqual(gelen, list(range(16 + cift)))

    def test_canli_son_kare(self):
        for cift in (False, True):
            with self.subTest(cift=cift):
                self.canli_son_kare(Uygulama(self.d, True, is_parcacigi=1, cift=cift))

    def canli_son_kare(self, uygulama):
        bitti = threading.Event()

        def kaynak():
            for i in range(20):
                yield np.full_like(self.kare, i), i
            bitti.set()

        gelen = []
        for tampon, i, _, _ in akis(uygulama, kaynak(), .3, threading.Event()):
            self.assertTrue(bitti.wait(5))
            self.assertTrue((tampon.bgr[:320] == i).all())
            gelen.append(i)
        self.assertEqual(gelen, sorted(gelen))
        self.assertEqual(gelen[-1], 19)
        self.assertLess(len(gelen), 20)

    def test_map_ve_isinma(self):
        # İnsan bulundu, araç kaçırıldı. İlk üç çağrının süresi ölçüme girmemeli.
        uygulama = MagicMock()
        insan = np.array([[20/640, 20/320, 28/640, 28/320, .9, 0]])
        uygulama.calistir.side_effect = [(insan, None, None, [99]*5)] * 3 + [
            (insan, None, None, [1, 2, 3, 2, 2])]
        sonuc = degerlendir(uygulama, self.d)
        self.assertEqual(sonuc["metrik_degeri"], .5)
        self.assertEqual(sonuc["fps"], 100)
        self.assertEqual(sonuc["gecikme_p95_ms"], 10)

    def test_sessiz_gecis_yok(self):
        with patch("ortak.ort.get_available_providers", return_value=["CPUExecutionProvider"]):
            with self.assertRaises(RuntimeError):
                Uygulama(self.d, False)

    def test_kusurlu_set(self):
        (self.d / "etiketler/a.txt").write_text("0 .5 .5 .1 .1")
        with self.assertRaisesRegex(ValueError, "Arac"):
            degerlendir(None, self.d)
        (self.g / "a.jpg").touch()
        with self.assertRaisesRegex(ValueError, "kök"):
            degerlendir(None, self.d)

    def test_olc(self):
        yol = self.d / "olcum.json"
        subprocess.run([sys.executable, KOK / "src/olc.py", "--cpu", "--model", self.d,
                        "--goruntu", self.g / "a.png", "--saniye", "1", "--sonuc", yol],
                       check=True, timeout=10)
        rapor = json.loads(yol.read_text())["cpu"]
        self.assertGreater(rapor["kare"], 0)
        self.assertNotIn("kare_boru_hatti", rapor)  # CPU'da yalnız aşama süreleri ölçülür
        self.assertEqual(rapor["nms_oncesi_aday"], 2)
        for ad in ASAMALAR:
            self.assertEqual(set(rapor[ad]), {"ort_ms", "p95_ms"})

    def derleme(self):
        kok = self.d / "artifacts"
        for ad in ("gain_net", "detector"):
            klasor = kok / ad
            klasor.mkdir(parents=True)
            (klasor / "onnxrtMetaData.txt").write_text("0:subGraphName=a")
            for dosya in ("allowedNode.txt", "a_tidl_net.bin", "a_tidl_io_1.bin"):
                (klasor / dosya).write_text("1 1 0")
        paketle(self.d)
        return kok

    def test_paket(self):
        kok = self.derleme()
        with ZipFile(self.d / "artifacts.zip") as z:
            bilgi = json.loads(z.read("ozet.json"))["detector"]
            self.assertEqual((bilgi["c7x"], bilgi["cpu"]), (1, 2))
        dogrula(self.d, kok, "detector")
        (self.d / "detector.onnx").write_bytes(b"")
        with self.assertRaises(ValueError):
            dogrula(self.d, kok, "detector")
        for s in ("1 999 0", "1 1 0 1", "1 2 0 0", "1 1 2", "1 1 -1"):
            (kok / "gain_net/allowedNode.txt").write_text(s)
            with self.assertRaises(ValueError):
                dogrula(self.d, kok, "gain_net")
        (kok / "gain_net/allowedNode.txt").write_text("1 1 0")
        (kok / "gain_net/a_tidl_io_1.bin").rename(kok / "gain_net/b_tidl_io_1.bin")
        with self.assertRaises(ValueError):
            dogrula(self.d, kok, "gain_net")

    def test_cikti_kontrolu(self):
        uygulama = Uygulama(self.d, True)
        uygulama.calistir(self.kare, denetle=True)
        uygulama.kazanc = MagicMock()
        for g in (np.zeros(1, np.float32), np.full_like(uygulama.ham, np.inf)):
            uygulama.kazanc.run.return_value = [g]
            with self.assertRaisesRegex(ValueError, "gain"):
                uygulama.calistir(self.kare, denetle=True)

    def test_oturum_cpuya_donerse(self):
        self.derleme()
        with patch("ortak.ort.get_available_providers", return_value=["TIDLExecutionProvider"]), \
                patch("ortak.tidl_hazir"), patch("ortak.ort.InferenceSession") as oturum:
            oturum.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaises(RuntimeError):
                Uygulama(self.d, False)
            oturum.return_value.disable_fallback.assert_called_once()

    def test_yayin_hatasi(self):
        panolar, dur, hatalar = demo_live.SonKare(), threading.Event(), []
        panolar.koy(np.zeros((8, 8, 3), np.uint8))
        with patch.object(demo_live.cv2, "imencode", return_value=(False, None)):
            demo_live.sikistir(panolar, demo_live.SonKare(), dur, hatalar)
        self.assertTrue(dur.is_set() and hatalar)

    def test_kurulum(self):
        # Sağlayıcı kaydını taklit et, iki ağı gerçek CPU oturumlarıyla çalıştır.
        kok = self.derleme()
        eski = kok / "eski.bin"
        eski.touch()
        takim = self.d / "takim"
        takim.mkdir()
        (takim / "model").symlink_to(self.d)
        (takim / "src").symlink_to(KOK / "src")
        (self.d / "sitecustomize.py").write_text("""
import onnxruntime as ort
oturum = ort.InferenceSession
ort.get_available_providers = lambda: ["TIDLExecutionProvider"]
def ac(yol, sess_options, providers):
    ot = oturum(yol, sess_options, providers=["CPUExecutionProvider"])
    ot.get_providers = lambda: ["TIDLExecutionProvider", "CPUExecutionProvider"]
    return ot
ort.InferenceSession = ac
import ortak  # Kartın gerçek uzak çekirdek durumundan bağımsız kalsın.
ortak.tidl_hazir = lambda *a, **k: None
""")
        ortam = dict(os.environ, TAKIM_DIZINI=str(takim), PYTHONPATH=str(self.d))
        subprocess.run([KOK / "kurulum.sh"], env=ortam, timeout=10, check=True)
        self.assertFalse(eski.exists())
        eski.touch()
        (self.d / "gain_net.onnx").write_bytes(b"")
        sonuc = subprocess.run([KOK / "kurulum.sh"], env=ortam, timeout=10, capture_output=True)
        self.assertNotEqual(sonuc.returncode, 0)
        self.assertTrue(eski.exists())

    def test_takilan_okuma(self):
        kod = """
import threading
from unittest.mock import MagicMock
import demo_live, kamera
def bekle():
    print("Okuma başladı", flush=True)
    threading.Event().wait()
def ayarla(fd, kod, deger=None):
    if deger == 99:
        print("Geri alındı", flush=True)
    return 99
kamera.denetim = ayarla
kamera.uygun = lambda fd: True
kamera.ayarla = lambda *args: None
kamera.Path.open = MagicMock()
kamera.cv2.VideoCapture = MagicMock()
kamera.cv2.VideoCapture.return_value.read.side_effect = bekle
demo_live.main()
"""
        komut = [sys.executable, "-c", kod, "--cpu", "--model", self.d, "--low-light-lock",
                 "--kamera", "/dev/v4l/by-id/deneme"]
        ortam = dict(os.environ, DISPLAY="", PYTHONPATH=str(KOK / "src"))
        with subprocess.Popen(komut, env=ortam, stdout=subprocess.PIPE, text=True) as islem:
            try:
                self.assertTrue(any("Okuma başladı" in s for s in islem.stdout))
                bas = monotonic()
                islem.terminate()
                self.assertEqual(islem.wait(timeout=3), 1)
                self.assertLess(monotonic() - bas, 3)
                self.assertEqual(islem.stdout.read().count("Geri alındı"), 5)
            finally:
                if islem.poll() is None:
                    islem.kill()

    def test_video(self):
        yol = str(self.d / "ornek.avi")
        yaz = cv2.VideoWriter(yol, cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 320))
        yaz.write(self.kare)
        yaz.release()
        subprocess.run(self.demo + [yol], check=True, env=dict(os.environ, DISPLAY=""), timeout=15)

    def test_yayin(self):
        komut = self.demo + [str(self.g), "--web", "127.0.0.1:0"]
        with subprocess.Popen(komut, stdout=subprocess.PIPE, text=True) as islem:
            try:
                adres = next(s.split()[-1] for s in islem.stdout if s.startswith("Yayın "))
                with urlopen(adres, timeout=8) as akis:
                    self.assertIn("multipart", akis.headers["Content-Type"])
                    for _ in range(2):
                        self.assertEqual(akis.readline(), b"--kare\r\n")
                        self.assertIn(b"image/jpeg", akis.readline())
                        boy = int(akis.readline().split()[-1])
                        akis.readline()
                        pano = cv2.imdecode(np.frombuffer(akis.read(boy), np.uint8), 1)
                        self.assertEqual(pano.shape, (360, 1280, 3))
                        akis.readline()
            finally:
                islem.terminate()
                self.assertEqual(islem.wait(timeout=8), 0)
