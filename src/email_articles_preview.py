import json
import os
import re

# Mapping topic_id to keywords for filtering articles
TOPIC_KEYWORDS = {
    "1": ["rice", "paddy", "grain"],
    "2": ["maize", "corn"],
    "3": ["jute", "fiber"],
    "4": ["cotton", "textile"],
    "5": ["coconut", "palm"],
    "6": ["papaya", "fruit"],
    "7": ["orange", "citrus"],
    "8": ["apple", "fruit"],
    "9": ["muskmelon", "melon"],
    "10": ["watermelon", "melon"],
    "11": ["grapes", "vineyard"],
    "12": ["mango", "fruit"],
    "13": ["banana", "fruit"],
    "14": ["pomegranate", "fruit"],
    "15": ["lentil", "pulse"],
    "16": ["blackgram", "pulse"],
    "17": ["mungbean", "pulse"],
    "18": ["mothbeans", "pulse"],
    "19": ["pigeonpeas", "pulse"],
    "20": ["kidneybeans", "pulse"],
    "21": ["chickpea", "pulse"],
    "22": ["coffee", "bean"]
}

def load_cached_articles():
    cache_file = os.path.join(os.path.dirname(__file__), 'agriculture_news.json')
    if not os.path.exists(cache_file):
        print(f"Cache file not found: {cache_file}")
        return []
    with open(cache_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def fetch_related_articles(topic_id, articles):
    keywords = TOPIC_KEYWORDS.get(str(topic_id), [])
    if not keywords:
        return []
    pattern = re.compile('|'.join(keywords), re.IGNORECASE)
    filtered_articles = []
    seen_titles = set()
    for article in articles:
        title = article.get('title', '')
        summary = article.get('summary', '')
        if (title and pattern.search(title)) or (summary and pattern.search(summary)):
            if title not in seen_titles:
                filtered_articles.append(article)
                seen_titles.add(title)
    return filtered_articles[:5]

def generate_email_body(topic_id):
    articles = load_cached_articles()
    related_articles = fetch_related_articles(topic_id, articles)
    if not related_articles:
        return "Aucun article trouvé pour ce sujet."
    body = "Voici les articles liés à votre sujet d'abonnement:\n\n"
    for article in related_articles:
        title = article.get('title', 'Sans titre')
        summary = article.get('summary', 'Pas de contenu disponible.')
        body += f"- {title}\n{summary}\n\n"
    return body

if __name__ == "__main__":
    topic_id = "1"  # Example topic_id for rice, paddy, grain
    email_body = generate_email_body(topic_id)
    print(email_body)
