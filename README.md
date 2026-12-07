# boat-race-ai

ボートレース予想アプリ（新版）。既存の `boat-race-app` とは別のアプリです。

## 構成（予定）

| 場所 | 中身 |
|---|---|
| `boatrace_ai/` | 予想ロジック（画面なしで単体実行・テストできる） |
| `scripts/` | 過去データの取り込み・夜間ジョブなど |
| `data/processed/` | 整えたデータ（Parquet、日付ごと） |
| `config/` | 5段階の区切りなどの設定 |
| `reports/` | 分析レポート |
| `app.py` | Streamlit の画面 |
| `models/` | 予想モデル・過去成績のスナップショット（画面と毎晩の処理で使う） |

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
