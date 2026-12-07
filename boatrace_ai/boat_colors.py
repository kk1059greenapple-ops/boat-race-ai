"""艇番を、ボートレースの艇の色の丸数字で表示する（画面用）。

1号艇 白・2号艇 黒・3号艇 赤・4号艇 青・5号艇 黄・6号艇 緑。
"""
COLORS = {1: ("#ffffff", "#111111"), 2: ("#111111", "#ffffff"), 3: ("#e60012", "#ffffff"),
          4: ("#0068b7", "#ffffff"), 5: ("#ffd900", "#111111"), 6: ("#009944", "#ffffff")}


def badge(n) -> str:
    bg, fg = COLORS.get(int(n), ("#9ca3af", "#ffffff"))
    return (f"<span style='display:inline-block;width:1.55em;height:1.55em;line-height:1.55em;border-radius:50%;"
            f"background:{bg};color:{fg};border:1px solid #888;text-align:center;font-weight:700;"
            f"font-size:0.9em;vertical-align:middle'>{int(n)}</span>")


def combo_html(combo: str) -> str:
    """'1-2-3' → 丸数字を「-」でつないだもの。"""
    return "<span style='white-space:nowrap'>" + "<span style='margin:0 0.1em'>-</span>".join(
        badge(x) for x in str(combo).split("-")) + "</span>"
