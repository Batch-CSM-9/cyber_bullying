
from model import predict_comment

comments = [
    "You are killing it!",
    "I hate this movie.",
    "I hate you.",
    "You are killing me with laughter!",
    "You are stupid and worthless.",
    "I will kill you."
]

for comment in comments:

    print("\n" + "=" * 65)
    print("COMMENT:", comment)

    results = predict_comment(comment)

    for result in results:
        print(
            f"{result['label']:15} "
            f"{result['percentage']:7.2f}% "
            f"Detected: {result['detected']}"
        )
