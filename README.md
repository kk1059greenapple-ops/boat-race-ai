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

## 秘密情報

Firebase の URL・シークレットは `.streamlit/secrets.toml`（git に入れない）と Streamlit Cloud の Secrets、GitHub Actions の Secrets で扱います。形は `.streamlit/secrets.toml.example` を参照。

## 閲覧できる人を本人だけにする（Streamlit Community Cloud）

このアプリにはログイン機能がありません。代わりに Streamlit Community Cloud の共有設定で制限します。

1. https://share.streamlit.io を開き、このアプリの右の「⋮」→「Settings」→「Sharing」を開く。
2. 「Who can view this app」を **「Only specific people can view this app」** にする。
3. 招待欄に自分のメールアドレス（Google または GitHub でログインできるもの）だけを入れて保存する。
4. ログアウトした状態や別のブラウザでアプリの URL を開き、ログインを求められることを確かめる。

※ リポジトリが public の場合、Community Cloud はアプリを公開にするよう求めることがあります。その場合は設定画面の表示に従ってください（制限できない時は相談）。
