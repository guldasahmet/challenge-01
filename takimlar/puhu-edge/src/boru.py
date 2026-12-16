"""Canlı yayında bekleyen kareyi yenile, ölçümde tüm kareleri sırayla işle."""
from queue import Empty, Full, Queue, SimpleQueue
from threading import Event, Thread

from ortak import Tampon


def akis(uygulama, kaynak, esik, dur=None, ardisik=False):
    """Kaynak (kare, zaman) verir. Tampon bir sonraki adıma kadar tüketicinindir."""
    if ardisik:
        for kare, zaman in kaynak:
            if kare is None:
                yield None, zaman, None, None
            else:
                kutu, _, boyut, _ = uygulama.calistir(kare, esik)
                yield uygulama.tampon, zaman, boyut, kutu
        return

    canli = dur is not None
    dur = dur or Event()
    ilk, son = Queue(1), Queue(1)
    bos = SimpleQueue()
    # Üç aşamada ve iki kuyrukta en fazla birer tampon bulunur.
    for _ in range(5):
        bos.put(Tampon())

    def koy(kuyruk, veri):
        yenile = canli and isinstance(veri, tuple)
        while not dur.is_set():
            try:
                kuyruk.put(veri, timeout=0 if yenile else .1)
                return
            except Full:
                if yenile:
                    try:
                        eski = kuyruk.get_nowait()
                    except Empty:
                        continue
                    if eski[0] is not None:
                        bos.put(eski[0])

    def al(kuyruk):
        while not dur.is_set():
            try:
                veri = kuyruk.get(timeout=.1)
            except Empty:
                continue
            if veri is None:
                return
            if isinstance(veri, Exception):
                raise veri
            yield veri

    def hazirla():
        for kare, zaman in kaynak:
            if dur.is_set():
                break
            if kare is None:
                koy(ilk, (None, zaman, None, None))
            else:
                tampon = bos.get()
                boyut, g = uygulama.hazirla(kare, tampon, [])
                koy(ilk, (tampon, zaman, boyut, g))

    def tespit():
        for tampon, zaman, boyut, g in al(ilk):
            p = None if tampon is None else uygulama.tespit_et(tampon, boyut, g, [])
            koy(son, (tampon, zaman, boyut, p))

    def calistir(gorev, cikis):
        try:
            gorev()
        except Exception as hata:
            koy(cikis, hata)
        else:
            koy(cikis, None)

    a = Thread(target=calistir, args=(hazirla, ilk))
    b = Thread(target=calistir, args=(tespit, son))
    a.start()
    b.start()
    try:
        for tampon, zaman, boyut, p in al(son):
            kutu = None if tampon is None else uygulama.coz(p, boyut, esik)
            yield tampon, zaman, boyut, kutu
            if tampon is not None:
                bos.put(tampon)
    finally:
        dur.set()
        a.join()
        b.join()
