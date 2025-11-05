
import json
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

SUBSCRIPTIONS_FILE = 'subscriptions.json'
SENT_ARTICLES_FILE = 'sent_articles.json'
NEWS_CACHE_FILE = 'agriculture_news.json'  # Le même que dans news_scraper
sender_email = "aziz.msekni1@gmail.com"
sender_password = "ajda ukxy nhks yksz"
SENDER_EMAIL = os.getenv('SENDER_EMAIL', sender_email)
SENDER_PASSWORD = os.getenv('SENDER_PASSWORD', sender_password)

def load_subscriptions():
    try:
        with open(SUBSCRIPTIONS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return []

def load_sent_articles():
    if os.path.exists(SENT_ARTICLES_FILE):
        with open(SENT_ARTICLES_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_sent_articles(sent_articles):
    with open(SENT_ARTICLES_FILE, 'w', encoding='utf-8') as f:
        json.dump(sent_articles, f, indent=2)

def load_articles():
    try:
        with open(NEWS_CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return []

def send_email(recipient, subject, body):
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)

        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = recipient
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        server.send_message(msg)
        server.quit()
        print(f"Email envoyé à {recipient}.")
    except Exception as e:
        print(f"Erreur lors de l'envoi de l'email à {recipient}: {e}")

def dispatch_articles():
    subscriptions = load_subscriptions()
    sent_articles = load_sent_articles()
    all_articles = load_articles()

    for sub in subscriptions:
        email = sub['email']
        keywords = sub['keywords']
        sent_links = sent_articles.get(email, [])

        new_articles = []
        for article in all_articles:
            link = article.get('link')
            summary = article.get('summary', '').lower()
            if link and link not in sent_links and any(kw.lower() in summary for kw in keywords):
                new_articles.append(article)

        if new_articles:
            body = "Voici de nouveaux articles correspondant à vos intérêts :\n\n"
            for art in new_articles:
                body += f"- {art['title']} ({art['link']})\n"

            send_email(email, "Nouveaux articles pour vous!", body)
            sent_links.extend([art['link'] for art in new_articles])
            sent_articles[email] = sent_links

    save_sent_articles(sent_articles)

if __name__ == '__main__':
    dispatch_articles()
