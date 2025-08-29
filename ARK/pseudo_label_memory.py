# ark_lmdb_memory.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any
import io
import lmdb
import msgpack
import numpy as np
import torch

@dataclass
class MemItem:
    ema_prob: np.ndarray   # shape [C], float32
    count: int
    last_conf: float
    last_epoch: int
    votes: np.ndarray      # shape [C], int64
    last_label: int
    streak: int

def _to_numpy_1d(t: torch.Tensor) -> np.ndarray:
    if t.is_cuda:
        t = t.detach().cpu()
    return t.detach().float().view(-1).numpy().astype(np.float32, copy=False)

def _pack(item: MemItem) -> bytes:
    # msgpack ile sık ve hızlı; ndarray'leri bytes olarak saklıyoruz
    payload = {
        "ema_prob": item.ema_prob.tobytes(),
        "count": item.count,
        "last_conf": item.last_conf,
        "last_epoch": item.last_epoch,
        "votes": item.votes.tobytes(),
        "last_label": item.last_label,
        "streak": item.streak,
        # şekil bilgisi
        "_ema_shape": item.ema_prob.shape,
        "_votes_shape": item.votes.shape,
        "_ema_dtype": str(item.ema_prob.dtype),
        "_votes_dtype": str(item.votes.dtype),
    }
    return msgpack.packb(payload, use_bin_type=True)

def _unpack(blob: bytes) -> MemItem:
    p = msgpack.unpackb(blob, raw=False)
    ema = np.frombuffer(p["ema_prob"], dtype=np.dtype(p["_ema_dtype"])).reshape(p["_ema_shape"])
    votes = np.frombuffer(p["votes"], dtype=np.dtype(p["_votes_dtype"])).reshape(p["_votes_shape"])
    return MemItem(
        ema_prob=ema.copy(),  # copy: LMDB buffer'ı yaşam döngüsünden bağımsız
        count=int(p["count"]),
        last_conf=float(p["last_conf"]),
        last_epoch=int(p["last_epoch"]),
        votes=votes.copy(),
        last_label=int(p["last_label"]),
        streak=int(p["streak"]),
    )

class LMDBArkMemory:
    """
    ARK mantığı:
      - update: EMA + oy sayacı + streak
      - get_hard: önce EMA eşiği; değilse vote/streak bazlı reuse
    LMDB:
      - her key: sample_id (bytes); her value: MemItem msgpack
    """
    def __init__(self,
                 db_path: str,
                 num_classes: int,
                 ema_decay: float = 0.9,
                 min_count: int = 1,
                 map_size: int = 4 * 1024**3,   # 4 GB başlangıç tavan
                 readonly: bool = False,
                 sync: bool = True):
        self.num_classes = num_classes
        self.ema_decay = float(ema_decay)
        self.min_count = int(min_count)
        self.env = lmdb.open(
            db_path,
            map_size=map_size,
            subdir=True,
            readonly=readonly,
            lock=not readonly,
            max_dbs=1,
            readahead=not readonly,
            writemap=not readonly,  # genelde hızlı
            sync=sync,              # güvenli ama yavaş olabilir; istersen False
        )
        self.db = self.env.open_db(b"ark")

    def close(self):
        self.env.close()

    def _key(self, sample_id: str) -> bytes:
        # sample_id dizge ise UTF-8’e çevir
        return sample_id.encode("utf-8") if isinstance(sample_id, str) else sample_id

    def _get_raw(self, key: bytes) -> Optional[MemItem]:
        with self.env.begin(db=self.db, write=False) as txn:
            val = txn.get(key)
        if val is None:
            return None
        return _unpack(val)

    def _put_raw(self, key: bytes, item: MemItem, txn=None):
        payload = _pack(item)
        if txn is not None:
            txn.put(key, payload)
            return
        # fallback: kendi txn'ini aç
        try:
            with self.env.begin(db=self.db, write=True) as itxn:
                itxn.put(key, payload)
        except lmdb.MapFullError:
            curr = self.env.info()["map_size"]
            self.env.set_mapsize(curr * 2)
            with self.env.begin(db=self.db, write=True) as itxn:
                itxn.put(key, payload)

    @torch.no_grad()
    def update(self, sample_id: str, probs: torch.Tensor, epoch: int, txn=None):
        key = self._key(sample_id)
        probs_np = _to_numpy_1d(probs)
        y_hat = int(np.argmax(probs_np))
        conf = float(probs_np[y_hat])

        item = self._get_raw(key)
        if item is not None and item.last_epoch == epoch:
            return

        if item is None:
            votes = np.zeros((self.num_classes,), dtype=np.int64)
            votes[y_hat] += 1
            item = MemItem(
                ema_prob=probs_np.copy(),
                count=1,
                last_conf=conf,
                last_epoch=epoch,
                votes=votes,
                last_label=y_hat,
                streak=1
            )
        else:
            item.ema_prob = self.ema_decay * item.ema_prob + (1.0 - self.ema_decay) * probs_np
            item.count += 1
            item.last_conf = conf
            item.last_epoch = epoch
            item.votes[y_hat] += 1
            if y_hat == item.last_label:
                item.streak += 1
            else:
                item.last_label = y_hat
                item.streak = 1

        # tek noktadan yaz
        try:
            self._put_raw(key, item, txn=txn)
        except lmdb.MapFullError:
            # Dış txn ise burada raise et → üst katmanda mapsize büyütüp batch’i tekrar dene
            raise

    
    @torch.no_grad()
    def get_hard(self,
                 sample_id: str,
                 ema_threshold: float = 0.95,
                 vote_min: int = 3,
                 streak_min: int = 2,
                 reuse_mode: str = "or"  # "and" = her ikisi; "or" = biri yeter
                 ) -> Optional[Tuple[int, float]]:
        """
        Karar sırası:
          1) EMA normalize et → max_conf >= ema_threshold ise (y, conf)
          2) Değilse, vote/streak istikrarı yeterliyse reuse: (last_label, last_conf)
        """
        item = self._get_raw(self._key(sample_id))
        if item is None or item.count < self.min_count:
            return None

        # 1) EMA güveni
        p = item.ema_prob.astype(np.float32)
        s = float(p.sum())
        if s > 0:
            p /= s
            y = int(np.argmax(p))
            conf = float(p[y])
            if conf >= ema_threshold:
                return y, conf

        # 2) Reuse/histerezis (oy ve/veya streak)
        votes_ok = int(item.votes.max()) >= vote_min
        streak_ok = item.streak >= streak_min
        ok = (votes_ok and streak_ok) if reuse_mode == "and" else (votes_ok or streak_ok)
        if ok:
            # last_label'i döndür; conf olarak istersen EMA top-1 ver (daha konservatif)
            # veya son conf'u ver. Burada EMA top-1 tercih ettim (daha güvenli).
            if s > 0:
                conf_est = float(np.max(p))
            else:
                conf_est = float(item.last_conf)
            return int(item.last_label), conf_est

        return None

    def prune(self, max_age_epoch: Optional[int] = None, current_epoch: Optional[int] = None) -> int:
        """
        max_age_epoch ve current_epoch verilirse last_epoch'tan bu kadar eski olanları sil.
        Dönüş: silinen kayıt sayısı.
        """
        if max_age_epoch is None or current_epoch is None:
            return 0
        removed = 0
        with self.env.begin(db=self.db, write=True) as txn:
            with txn.cursor() as cur:
                keys_to_del = []
                for k, v in cur:
                    item = _unpack(bytes(v))
                    if (current_epoch - item.last_epoch) > max_age_epoch:
                        keys_to_del.append(bytes(k))
                for k in keys_to_del:
                    txn.delete(k)
                    removed += 1
        return removed

    def stats(self) -> Dict[str, Any]:
        info = self.env.info()
        stat = self.env.stat(self.db)
        return {
            "entries": stat.get("entries", 0),
            "map_size": info.get("map_size", 0),
            "last_page_size": info.get("last_pgno", 0),
        }
