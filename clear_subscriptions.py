import json

SUBSCRIPTIONS_FILE = "subscriptions.json"

def clear_subscriptions():
    with open(SUBSCRIPTIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f, indent=2)
    print("Subscriptions list cleared successfully.")

if __name__ == "__main__":
    clear_subscriptions()
