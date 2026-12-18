# boat-race-ai

ボートレース予想アプリ（新版）。既存の `boat-race-app` とは別のアプリです。

## 構成

| 場所 | 中身 |
|---|---|
| `boatrace_ai/` | 予想ロジック（画面なしで単体実行・テストできる） |
| `scripts/` | 過去データの取り込み・夜間ジョブなど |
| `data/processed/` | 過去2年分を整えたデータ（Parquet。git には入れない。`scripts/fetch_history.sh` と `python -m boatrace_ai.ingest` で作り直せる） |
| `data/nightly/` | 毎晩の処理が保存するデータ（日付ごと。出走表・展示・展示進入・オリジナル展示・確定オッズ・結果・予想・買い目） |
| `config/` | 5段階の区切りなどの設定 |
| `reports/` | 分析レポート |
| `app.py` | Streamlit の画面 |
| `models/` | 予想モデル・過去成績のスナップショット（画面と毎晩の処理で使う） |

## 毎晩・毎月の自動処理

boaters は GitHub Actions（クラウドのサーバー）からのアクセスを断る（403）ため、
クラウドでは GitHub 上の公開データ（Boatrace Open API・turnmark）だけを使い、
オリジナル展示も GitHub Actions（`original`）で、毎晩 23:00〜翌 7:00 に取ります（2026-12-08 から。それまでは持ち主の Mac で取っていました）。パソコンが起動していなくても全部動きます。
ただし 2026-12-08 に確かめた時は、GitHub Actions から boaters を読めた（200）。`notify` はそれを使っている。また断られるようになったら、`notify` は一度だけ知らせて止まる。

| どこで | いつ（日本時間） | やること |
|---|---|---|
| Mac の `runner`（launchd） | 1日中（Mac が起きている時。止まっても起こし直す） | 7:00〜21:40 の20分ごとに通知の見回り（GitHub の `discord` に Discord へ送ってもらう。URL は Secrets の `DISCORD_WEBHOOK_URL`。2026-12-18）／23:00〜7:00 にその日のオリジナル展示・結果・確定オッズを取って成績を出す／残りの時間は過去1年分のオリジナル展示。boaters へは1本ずつ、過去分は5秒・その日の分は3秒あける（2026-12-08 から。boaters が GitHub Actions を断るため Mac で動かす。GitHub 用の `runner.yml` は止めてある） |
| GitHub Actions `nightly` | 手で動かす時だけ（毎晩の成績は `original` の中で 23 時台に出す） | まだの日の全レースに予想をかけ（展示の進入・確定オッズ）、6パターンの買い目を記録し、結果で答え合わせ。過去成績のスナップショットを1日進める |
| GitHub Actions `monthly-retrain` | 毎月2日 9:00 | 再学習・補正のやり直し・5段階の区切りの確認。結果は `reports/monthly/` |
| GitHub Actions `notify` | 手で動かす時だけ（20分ごと 7:00〜21:40 の見回りは `runner` がやる） | 締切まで40分以内で展示・オリジナル展示が出たレースを予想し（締切前の最後の見回りでもまだ出ていなければ、無いまま予想し）、AIのおすすめ 6点か10点で「的中確率60%以上・合成オッズ1.5倍以上」なら Discord で知らせる。万舟確率と万舟確率特化が両方20%以上のレースも、場名・何レース目か・万舟確率だけを別に知らせる（買い目なし）。手動で test を選ぶとテストを1通送る。送るのは `discord`（URL は Secrets の `DISCORD_WEBHOOK_URL`） |
| GitHub Actions `original` | 手で動かす時だけ（普段は `runner` が動かす） | ① その日のオリジナル展示・直前情報と、結果・払戻・3連単の確定オッズを boaters から取る → ② 成績（予想と答え合わせ）を出す → ③ 残りの時間で過去1年分のオリジナル展示（1本ずつ・2秒以上あける。通知と同時には動かない） |

- 成績は毎晩 23 時台に出ます（2026-12-08 から。boaters の結果・確定オッズを使う）。そろわなかった日は 3:00 の回でやり直し、それでもだめなら Open API の結果・turnmark のオッズで答え合わせします（3日たったら、そろっていなくても進めます。オリジナル展示が無い日は反映しないで予想します）。
- `original` は、新しい日の分を先に取り、その後で過去1年分を取ります（その日のレースは 23:00 以降。1日取るごとに順番を見直す）。boaters がまた Actions を断るようになったら、Mac の係に戻せます（下）。
- Mac の係：`bash scripts/setup_mac_collector.sh` で動かします（止める時は `bash scripts/setup_mac_collector.sh uninstall`）。ログは `~/Library/Logs/boat-race-ai/original.log`。Mac と Actions を同時に動かすと boaters への接続が2本になるので、どちらか一方だけにします。

## オリジナル展示の反映（フェーズ8・途中経過版）

- AIの120通りの確率を、オリジナル展示（1周・半周・回り足・直線）で少し直します（`boatrace_ai/original_adjust.py`、係数は `models/original_adjust.json`）。オッズは使いません。
- 係数の決め直し（Mac で。1年分そろった時など）：

```bash
BOATRACE_NIGHTLY_DIR="$HOME/Library/Application Support/boat-race-ai-collector/repo/data/nightly" .venv/bin/python scripts/fit_original_adjust.py --save
```

- 結果：`reports/phase8_original_prelim.md`（分析）、`reports/phase8_original_adjust.md`（反映と前後の比較）

手元で動かす時：

```bash
.venv/bin/python -m boatrace_ai.nightly run
.venv/bin/python -m boatrace_ai.original --force --no-push --date 2026-12-06 --limit 3
```

## 収支ページ

艇番を選んで買い目を一覧に足し、目ごとの金額を入れて記録すると、結果と払戻を Boatrace Open API から取って、的中率（レース単位）・回収率・収支を出します（`ledger_page.py`・`boatrace_ai/ledger.py`）。記録は Firebase の `v2/ledger/bets/` に1件ずつ、ユーザーの名前は `v2/ledger/users/` に保存します（名前を選ぶだけで、パスワードはありません）。アプリを開ける人は誰でも見て消せるので、下の「閲覧できる人を本人だけにする」を設定してください。

## Mac が止まっている時の通知（試し）

Mac は見回りのたびに、合図と今日の記録を `heartbeat` ブランチに置きます。15分以上合図が無いと、アプリ（Streamlit）が代わりに10分ごとに見回って Discord に送ります（`boatrace_ai/notify_backup.py`）。

- 使うには、Streamlit の Secrets に `[discord]` の `webhook_url` を入れます。無い時は見回りません。
- boaters に一度でも断られたら、その日はやめて Discord に1回知らせます。
- アプリが起きている間だけ動きます。今の様子は「成績」ページの一番上に出ます。

## シミュレーション

「予想」の買い目の下の「シミュレーション」ボタンで、予算と配分のしかたを決めて保存できます（実際には買いません）。保存したものは「シミュレーション」ページで、確定した払戻を使って回収率・的中率を出します（`sim_page.py`・`boatrace_ai/simulation.py`。保存先は Firebase の `v2/ledger/sims/`。ユーザーは収支ページと共通）。記録の中の「この買い目を買った」で、金額をそのまま、または目ごとに直して、同じ人の収支に追加できます。

収支・シミュレーションとも、当日の結果は、ページを開いている間、締切の8分後から boaters でも確かめます（1レース2分に1回まで・1時間たったら30分に1回まで・1本ずつ2秒以上あける）。払戻だけ出た段階は「速報」、着順がそろったら確定です。boaters で取れなかった分は、夜に Open API の結果で付きます。

## 秘密情報

Firebase の URL・シークレットは `.streamlit/secrets.toml`（git に入れない）と Streamlit Cloud の Secrets、GitHub Actions の Secrets で扱います。形は `.streamlit/secrets.toml.example` を参照。

## 閲覧できる人を本人だけにする（Streamlit Community Cloud）

このアプリにはログイン機能がありません。代わりに Streamlit Community Cloud の共有設定で制限します。

1. https://share.streamlit.io を開き、このアプリの右の「⋮」→「Settings」→「Sharing」を開く。
2. 「Who can view this app」を **「Only specific people can view this app」** にする。
3. 招待欄に自分のメールアドレス（Google または GitHub でログインできるもの）だけを入れて保存する。
4. ログアウトした状態や別のブラウザでアプリの URL を開き、ログインを求められることを確かめる。

※ リポジトリが public の場合、Community Cloud はアプリを公開にするよう求めることがあります。その場合は設定画面の表示に従ってください（制限できない時は相談）。

## Streamlit Community Cloud への公開（既存アプリとは別のアプリとして）

1. https://share.streamlit.io で「Create app」→「Deploy a public app from GitHub」。
2. Repository：`kk1059greenapple-ops/boat-race-ai`、Branch：`main`、Main file path：`app.py`。
3. 「Advanced settings」で Python 3.11 を選ぶ。Secrets に次の形で書く（新アプリは Firebase の `v2/` の下だけに保存する）：

```toml
[firebase]
url = "https://<project>.firebaseio.com"
secret = "<database secret>"
```

4. 公開したら、上の「閲覧できる人を本人だけにする」の手順で共有を制限する。

Secrets が無くても画面は動く（その時は「確定」した展示は画面の中だけで保持し、Firebase には保存しない）。

## 手元で動かす

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```
