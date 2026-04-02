# EDM Converter

YouTube の音楽を EDM スタイルに変換するローカル Web アプリです。

## 機能

- YouTube URL から音声をダウンロード
- BPM 自動検出 → ターゲット BPM へテンポ調整
- ジャンル別エフェクト適用（ベースブースト・リバーブ・ディストーション・ステレオ拡張）
- 変換進捗をリアルタイム表示（SSE）
- 320kbps MP3 でダウンロード

## 対応ジャンル

| ジャンル | BPM | 特徴 |
|---|---|---|
| House | 125 | ウォームベース・4/4 ビート |
| Techno | 140 | インダストリアル・ハードキック |
| Drum & Bass | 174 | 高速ブレイクビート・ヘビーベース |
| Trance | 138 | ユーフォリック・長めリバーブ |
| Dubstep | 140 | ウォブルベース・歪み強め |
| Electro | 128 | シンセリード・エレクトロベース |
| Progressive | 128 | ディープ・広いステレオ |
| おまかせ | - | ランダム自動選択 |

## 必要なもの

- Python 3.10 以上
- **FFmpeg**（pydub・yt-dlp が使用）

### FFmpeg のインストール

```bash
# Ubuntu / Debian
sudo apt install ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Windows
# https://ffmpeg.org/download.html からダウンロードして PATH に追加
```

## セットアップ

```bash
# 1. 依存パッケージのインストール
pip install -r requirements.txt

# 2. サーバー起動
python app.py
# または
uvicorn app:app --reload
```

ブラウザで **http://localhost:8000** を開く。

## 使い方

1. YouTube URL を入力欄に貼り付ける
2. EDM ジャンルをカードから選択（「おまかせ」も可）
3. **▶ 変換スタート** をクリック
4. 進捗バーで変換状況を確認
5. 完了後に **MP3 をダウンロード** ボタンが出現

## ファイル構成

```
.
├── app.py              # FastAPI バックエンド
├── static/
│   └── index.html      # フロントエンド（単一ファイル）
├── requirements.txt
└── README.md
```

## API エンドポイント

| Method | Path | 説明 |
|---|---|---|
| GET | `/` | フロントエンド HTML |
| GET | `/genres` | ジャンル一覧 |
| POST | `/convert` | 変換ジョブ作成 → `job_id` を返す |
| GET | `/progress/{job_id}` | SSE で進捗ストリーム |
| GET | `/download/{job_id}` | 変換済み MP3 をダウンロード |

## 注意事項

- 著作権のある音楽を無断で変換・配布しないでください。
- 変換ファイルは `/tmp/edm_converter/` に一時保存されます。
