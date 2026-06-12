# -*- coding: utf-8 -*-
"""Shared benchmark corpus: bilingual (ja/en), varied length."""

BASE_TEXTS = [
    # --- Japanese ---
    "今日はとても良い天気ですね。",
    "機械学習モデルの推論速度を改善する方法を調べています。",
    "東京駅から新宿駅までの行き方を教えてください。",
    "このレストランの評判はどうですか?",
    "静的埋め込みモデルは、注意機構を使わずに文章をベクトル化できるため、非常に高速です。",
    "週末に友達と映画を見に行く予定です。",
    "請求書の支払い期限は今月末までとなっておりますので、ご注意ください。",
    "自然言語処理における日本語の形態素解析は、単語の境界が明示されていないため難しい問題です。",
    "おすすめのプログラミング言語は何ですか?",
    "新幹線の予約をキャンセルしたいのですが、手数料はかかりますか?",
    "彼は毎朝6時に起きてジョギングをしています。",
    "量子コンピュータの実用化にはまだ時間がかかると言われています。",
    "この商品の在庫はありますか?",
    "会議の資料を事前に共有していただけると助かります。",
    "桜の花が咲く季節になると、多くの観光客が日本を訪れます。",
    "検索エンジンのランキングアルゴリズムは、ユーザーの検索意図を理解するために、クエリと文書の意味的な類似度を計算しています。",
    "すみません、駅はどこですか?",
    "昨日の夜、地震がありましたが、被害はありませんでした。",
    "リモートワークの普及により、働き方が大きく変わりました。",
    "お問い合わせいただきありがとうございます。担当者より2営業日以内にご連絡いたします。",
    "深層学習フレームワークの依存関係が大きすぎるので、軽量な代替手段を探しています。",
    "犬と猫、どちらが好きですか?",
    "気候変動対策として、再生可能エネルギーへの転換が世界中で進められています。",
    "このコードのバグを見つけて修正してください。",
    # --- English ---
    "The weather is really nice today.",
    "I'm looking into ways to improve the inference speed of machine learning models.",
    "How do I get from Tokyo Station to Shinjuku Station?",
    "What is the reputation of this restaurant?",
    "Static embedding models can vectorize sentences without attention mechanisms, making them extremely fast.",
    "I'm planning to see a movie with friends this weekend.",
    "Please note that the invoice payment is due by the end of this month.",
    "Japanese morphological analysis in natural language processing is a hard problem because word boundaries are not explicit.",
    "What programming language do you recommend?",
    "I'd like to cancel my Shinkansen reservation. Is there a cancellation fee?",
    "He wakes up at six every morning and goes jogging.",
    "It is said that practical quantum computers are still years away.",
    "Is this item in stock?",
    "It would be helpful if you could share the meeting materials in advance.",
    "When cherry blossom season arrives, many tourists visit Japan.",
    "Search engine ranking algorithms compute semantic similarity between queries and documents to understand user intent.",
    "Excuse me, where is the station?",
    "There was an earthquake last night, but no damage was reported.",
    "The spread of remote work has dramatically changed how people work.",
    "Thank you for contacting us. A representative will get back to you within two business days.",
    "The dependency footprint of deep learning frameworks is too large, so I'm looking for lightweight alternatives.",
    "Which do you like better, dogs or cats?",
    "As a climate change measure, the transition to renewable energy is advancing worldwide.",
    "Find and fix the bug in this code.",
    # --- Mixed / edge cases ---
    "RAG (Retrieval-Augmented Generation) では、埋め込みモデルの品質が回答精度に直結します。",
    "TAT(ターンアラウンドタイム)を50%削減できました🎉",
    "C:\\Users\\example\\Documents\\report_2026.pdf を開いてください。",
    "価格は¥1,980(税込)です。",
    "",
    "a",
    "    ",
    "1234567890" * 5,
]

# Tile to a realistic workload size with light variation so the tokenizer
# cache (if any) cannot trivially win.
TEXTS = []
for rep in range(4):
    for i, t in enumerate(BASE_TEXTS):
        TEXTS.append(t if rep == 0 else f"{t} ({rep})")

QUERY_TEXTS = TEXTS[:64]  # used for single-text latency
