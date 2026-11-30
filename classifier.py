import math
import re
from collections import defaultdict


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# ட்ரெய்னிங் டேட்டா (Spam மற்றும் Ham / Not Spam)
training_data = [
    ("Win a free iPhone now! Click here to claim your prize", "spam"),
    ("Hey, are we meeting for lunch at 1 PM today?", "ham"),
    ("Urgent! Your bank account is suspended. Verify details now", "spam"),
    ("Can you send me the notes from today's class?", "ham"),
    ("Congratulations! You won a lottery cash reward", "spam"),
    ("Let's catch up tomorrow evening near the station", "ham"),
    ("Limited offer! Get 90% discount on luxury watches today", "spam"),
    ("Don't forget to bring your ID card for tomorrow's exam", "ham"),
    ("Claim your free gift voucher worth Rs 10000 right now", "spam"),
    ("Amma asked what time you will come home tonight", "ham"),
    ("Earn money from home daily with zero investment! Join now", "spam"),
    ("Please share the syllabus PDF when you get time", "ham"),
]

# Multinomial Naive Bayes பயிற்சி (Laplace smoothing alpha=1)
class_counts = defaultdict(int)
word_counts = {"spam": defaultdict(int), "ham": defaultdict(int)}
total_words_in_class = {"spam": 0, "ham": 0}
vocab = set()

for msg, label in training_data:
    class_counts[label] += 1
    for token in tokenize(msg):
        word_counts[label][token] += 1
        total_words_in_class[label] += 1
        vocab.add(token)

total_docs = len(training_data)
vocab_size = len(vocab)
alpha = 1.0


def predict_message(msg):
    tokens = tokenize(msg)
    scores = {}

    for label in ("spam", "ham"):
        log_prob = math.log(class_counts[label] / total_docs)
        denom = total_words_in_class[label] + alpha * vocab_size
        for token in tokens:
            num = word_counts[label][token] + alpha
            log_prob += math.log(num / denom)
        scores[label] = log_prob

    # Log probabilities-ஐ சதவீதமாக மாற்றுதல்
    max_log = max(scores.values())
    exp_spam = math.exp(scores["spam"] - max_log)
    exp_ham = math.exp(scores["ham"] - max_log)
    total_exp = exp_spam + exp_ham

    spam_prob = (exp_spam / total_exp) * 100
    ham_prob = (exp_ham / total_exp) * 100

    if spam_prob >= ham_prob:
        return "spam", spam_prob
    return "ham", ham_prob


# டெஸ்ட் செட் மூலம் Accuracy சரிபார்த்தல்
test_samples = [
    ("Free entry in a weekly contest! Win cash now", "spam"),
    ("Please share the project file before evening", "ham"),
    ("Urgent claim your free cash reward today", "spam"),
    ("Meeting is at 4 PM in the lab", "ham"),
]

correct = sum(1 for msg, actual in test_samples if predict_message(msg)[0] == actual)
accuracy = (correct / len(test_samples)) * 100
print(f"Model Accuracy: {accuracy:.2f}%\n")

print("Spam Email Classifier ready! Type a message to test (type 'exit' to quit):\n")

while True:
    user_msg = input("Enter message: ").strip()
    if user_msg.lower() == "exit":
        print("Exiting Spam Classifier. Good job!")
        break
    if not user_msg:
        print("Please enter a valid message.\n")
        continue

    pred, confidence = predict_message(user_msg)
    result_text = "SPAM (கவனம்: இது ஸ்பாம் மெசேஜ்)" if pred == "spam" else "NOT SPAM / HAM (சாதாரண மெசேஜ்)"
    print(f"Prediction: {result_text} | Confidence: {confidence:.1f}%\n")