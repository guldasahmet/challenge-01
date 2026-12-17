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
    # Algılayıcı oturumu iki ise kareler sırayla dağıtılır ve aynı sırayla toplanır.
    n = len(getattr(uygulama, "tespitler", [None]))
    ilk, orta = Queue(1), [Queue(1) for _ in range(n)]
    # Ölçümde her algılayıcının kendi çıkışı vardır ve sıra korunur. Canlıda tek ortak
    # çıkış en yeni kareleri tutar, eskiler zaman damgasıyla elenir.
    son = [Queue(n)]*n if canli and n > 1 else [Queue(1) for _ in range(n)]
    hatalar = []
    bos = SimpleQueue()
    # Her aşamada ve her kuyrukta en fazla birer tampon bulunur.
    for _ in range(5 + 3*n):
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
                    if not isinstance(eski, tuple) or eski[1] > veri[1]:
                        # Bitiş işareti ve daha yeni kare atılmaz: geri koy, gelen kareden vazgeç.
                        koy(kuyruk, eski)
                        if veri[0] is not None:
                            bos.put(veri[0])
                        return
                    if eski[0] is not None:
                        bos.put(eski[0])

    def al_bir(kuyruk):
        while not dur.is_set():
            try:
                veri = kuyruk.get(timeout=.1)
            except Empty:
                continue
            if isinstance(veri, Exception):
                raise veri
            return veri
        return None

    def al(kuyruk):
        while (veri := al_bir(kuyruk)) is not None:
            yield veri

    def hazirla():
        for kare, zaman in kaynak:
            if dur.is_set():
                break
            if kare is None:
                koy(ilk, (None, zaman, None))
            else:
                tampon = None
                while tampon is None and not dur.is_set():
                    try:
                        tampon = bos.get(timeout=.1)
                    except Empty:
                        pass
                if tampon is None:
                    break
                koy(ilk, (tampon, zaman, uygulama.hazirla(kare, tampon)))

    def iyilestir():
        for no, (tampon, zaman, boyut) in enumerate(al(ilk)):
            if tampon is not None:
                uygulama.iyilestir(tampon, boyut)
            koy(orta[no % n], (tampon, zaman, boyut))

    def tespit(i):
        ot = uygulama.tespitler[i] if n > 1 else None

        def gorev():
            for tampon, zaman, boyut in al(orta[i]):
                p = None if tampon is None else (
                    uygulama.tespit_et(tampon, ot=ot) if ot else uygulama.tespit_et(tampon))
                koy(son[i], (tampon, zaman, boyut, p))
        return gorev

    def calistir(gorev, cikislar):
        try:
            gorev()
        except Exception as hata:
            # Kuyruk dolu kalsa bile hata kaybolmasın: hattı durdur, tüketici yeniden yükseltir.
            hatalar.append(hata)
            dur.set()
        else:
            for cikis in cikislar:
                koy(cikis, None)

    isciler = [Thread(target=calistir, args=(hazirla, [ilk])),
               Thread(target=calistir, args=(iyilestir, orta))]
    isciler += [Thread(target=calistir, args=(tespit(i), [son[i]])) for i in range(n)]
    baslayan = []
    try:
        for isci in isciler:
            isci.start()
            baslayan.append(isci)
        no, biten, en_son = 0, 0, None
        while not dur.is_set():
            veri = al_bir(son[no % n])
            if veri is None:
                biten += 1
                # Ölçümde ilk bitiş işareti sıradaki son karedir. Canlıda tüm algılayıcılar beklenir.
                if not (canli and n > 1) or biten == n:
                    break
                continue
            no += 1
            tampon, zaman, boyut, p = veri
            if canli and n > 1:
                if en_son is not None and zaman < en_son:
                    if tampon is not None:
                        bos.put(tampon)
                    continue
                en_son = zaman
            kutu = None if tampon is None else uygulama.coz(p, boyut, esik)
            yield tampon, zaman, boyut, kutu
            if tampon is not None:
                bos.put(tampon)
        if hatalar:
            raise hatalar[0]
    finally:
        dur.set()
        for isci in baslayan:
            isci.join()
