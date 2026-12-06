"""画面のボタンごとに「どのページを取りに行くか」を決め、取ったデータを持っておく（指示書 7章）。

- 出走表（当日変わらない）：最初の1回だけ取り、以降はキャッシュを使う。
- 「買い目を検索」：展示が未確定 → 展示とオッズを取る / 確定済み → オッズだけ最新にする。そのあと計算する。
- 「展示を更新」：展示系だけ取る（確定済みなら取らない）。
- 「確定」：展示を固定し、Firebase に保存する（学習用）。以降は展示を取りに行かない。
- 「確定を解除」：固定を外す。
- 「オッズを更新」：オッズだけ取る。買い目は計算し直さない（計算は「買い目を検索」の時だけ）。
- 点数・ライン切り替え：サイトには行かない（手元のデータで計算し直す。画面側の責任）。
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

from . import fetch
from .storage import FirebaseStore, exhibition_path


@dataclass
class RaceData:
    date: str
    stadium: int
    race_number: int
    program: fetch.Program | None = None
    exhibition: fetch.Exhibition | None = None
    confirmed: bool = False
    odds: dict = field(default_factory=dict)
    odds_at: float | None = None
    log: list[str] = field(default_factory=list)

    @property
    def key(self):
        return (self.date, self.stadium, self.race_number)


class RaceState:
    """1つの画面（セッション）で持つ状態。program_cache はセッションをまたいで共有してよい。"""

    def __init__(self, program_cache: dict | None = None, store: FirebaseStore | None = None):
        self.races: dict[tuple, RaceData] = {}
        self.program_cache = program_cache if program_cache is not None else {}
        self.store = store

    def get(self, date: str, stadium: int, race_number: int) -> RaceData:
        k = (date, stadium, race_number)
        if k not in self.races:
            rd = RaceData(date, stadium, race_number)
            self._load_confirmed(rd)
            self.races[k] = rd
        return self.races[k]

    # ---------------------------------------------------------------- 内部
    def _note(self, rd: RaceData, msg: str):
        rd.log.append(f"{time.strftime('%H:%M:%S')} {msg}")

    def _ensure_program(self, rd: RaceData):
        if rd.program is None:
            k = rd.key
            if k not in self.program_cache:
                self.program_cache[k] = fetch.fetch_program(*k)
                self._note(rd, "出走表を取得")
            rd.program = self.program_cache[k]

    def _fetch_exhibition(self, rd: RaceData):
        rd.exhibition = fetch.fetch_exhibition(*rd.key)
        self._note(rd, "展示を取得")

    def _fetch_odds(self, rd: RaceData):
        rd.odds, rd.odds_at = fetch.fetch_odds(*rd.key)
        self._note(rd, f"オッズを取得（{len(rd.odds)}通り）")

    def _load_confirmed(self, rd: RaceData):
        if not self.store:
            return
        try:
            v = self.store.get(exhibition_path(*rd.key))
        except Exception:  # noqa: BLE001  保存先に届かなくても画面は動かす
            return
        if v and v.get("exhibition") and v.get("confirmed", True):
            rd.exhibition = fetch.Exhibition(**v["exhibition"])
            rd.confirmed = True

    # ---------------------------------------------------------------- ボタン
    def search(self, date, stadium, race_number) -> RaceData:
        """「買い目を検索」：必要なページを取ってから返す（計算は呼び出し側）。"""
        rd = self.get(date, stadium, race_number)
        self._ensure_program(rd)
        if not rd.confirmed:
            self._fetch_exhibition(rd)
        self._fetch_odds(rd)
        return rd

    def update_exhibition(self, date, stadium, race_number) -> RaceData:
        rd = self.get(date, stadium, race_number)
        self._ensure_program(rd)
        if rd.confirmed:
            self._note(rd, "展示は確定済みのため取りに行きません")
        else:
            self._fetch_exhibition(rd)
        return rd

    def update_odds(self, date, stadium, race_number) -> RaceData:
        rd = self.get(date, stadium, race_number)
        self._fetch_odds(rd)
        return rd

    def confirm(self, date, stadium, race_number) -> RaceData:
        rd = self.get(date, stadium, race_number)
        if rd.exhibition is None:
            raise ValueError("展示がまだ取得されていません")
        rd.confirmed = True
        self._note(rd, "展示を確定")
        if self.store:
            payload = {"confirmed": True, "exhibition": dataclasses.asdict(rd.exhibition),
                       "program": dataclasses.asdict(rd.program) if rd.program else None,
                       "confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            self.store.put(exhibition_path(*rd.key), payload)
            self._note(rd, "Firebase に保存")
        return rd

    def unconfirm(self, date, stadium, race_number) -> RaceData:
        rd = self.get(date, stadium, race_number)
        rd.confirmed = False
        self._note(rd, "確定を解除")
        if self.store:
            # 学習用のデータは消さず、「確定中」の印だけ外す（次に確定した時に上書きされる）
            self.store.put(exhibition_path(*rd.key) + "/confirmed", False)
        return rd
