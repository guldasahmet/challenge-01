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
    ilk, orta, son = Queue(1), Queue(1), Queue(1)
    bos = SimpleQueue()
    # Dört aşamada ve üç kuyrukta en fazla birer tampon bulunur.
    for _ in range(7):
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
                koy(ilk, (None, zaman, None))
            else:
                tampon = bos.get()
                koy(ilk, (tampon, zaman, uygulama.hazirla(kare, tampon)))

    def iyilestir():
        for tampon, zaman, boyut in al(ilk):
            if tampon is not None:
                uygulama.iyilestir(tampon, boyut)
            koy(orta, (tampon, zaman, boyut))

    def tespit():
        for tampon, zaman, boyut in al(orta):
            p = None if tampon is None else uygulama.tespit_et(tampon)
            koy(son, (tampon, zaman, boyut, p))

    def calistir(gorev, cikis):
        try:
            gorev()
        except Exception as hata:
            koy(cikis, hata)
        else:
            koy(cikis, None)

    isciler = [Thread(target=calistir, args=a)
               for a in ((hazirla, ilk), (iyilestir, orta), (tespit, son))]
    baslayan = []
    try:
        for isci in isciler:
            isci.start()
            baslayan.append(isci)
        for tampon, zaman, boyut, p in al(son):
            kutu = None if tampon is None else uygulama.coz(p, boyut, esik)
            yield tampon, zaman, boyut, kutu
            if tampon is not None:
                bos.put(tampon)
    finally:
        dur.set()
        for isci in baslayan:
            isci.join()
