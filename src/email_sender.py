import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import json
import threading
import logging
import socket
import re

from src.utils.news_scraper import AgricultureNewsScraper

EMAIL_ADDRESS = 'aziz.msekni1@gmail.com'  # Replace with your email
EMAIL_PASSWORD = 'ajda ukxy nhks yksz'  # Replace with your email password

logging.basicConfig(level=logging.INFO)

def send_email(subject, body, recipient):
    logging.info(f"Preparing to send email to {recipient} with subject '{subject}'")
    if not recipient:
        logging.error("No email address provided.")
        return
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.set_debuglevel(1)
        server.starttls()
        logging.info("Starting TLS connection")
        server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
        logging.info("SMTP login successful")

        msg = MIMEMultipart()
        msg['From'] = EMAIL_ADDRESS
        msg['To'] = recipient
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        server.send_message(msg)
        server.quit()
        logging.info(f"Email sent successfully to {recipient}")
    except socket.gaierror as e:
        logging.error(f"Network error: Unable to resolve SMTP server address. Details: {e}")
        raise e
    except Exception as e:
        logging.error(f"Failed to send email to {recipient}: {e}")
        raise e

news_scraper = AgricultureNewsScraper()

def fetch_related_articles(topic_id, news_scraper=None):
    try:
        if news_scraper is None:
            raise ValueError("news_scraper argument is required")
        with open(news_scraper.cache_file, 'r', encoding='utf-8') as f:
            all_articles = json.load(f)

        # If topic_id is None, return all articles
        if topic_id is None:
            return all_articles

        # Otherwise, filter articles by keywords of the topic
        from src.utils.news_trends import generate_news_trends as generate_news_trends_util
        trends_data = generate_news_trends_util(news_scraper)

        topic = next((t for t in trends_data["topics"] if str(t["topic"]) == str(topic_id)), None)
        if not topic:
            logging.warning(f"No topic found for topic_id={topic_id}")
            return []

        keywords = topic.get("keywords", [])
        logging.info(f"Filtering articles for topic_id={topic_id} with keywords: {keywords}")
        filtered_articles = []
        for article in all_articles:
            summary = article.get("summary", "").lower()
            for kw in keywords:
                pattern = r'\b' + re.escape(kw.lower()) + r'\b'
                if re.search(pattern, summary):
                    filtered_articles.append(article)
                    break

        logging.info(f"Found {len(filtered_articles)} articles matching keywords for topic_id={topic_id}")
        return filtered_articles[:5]

    except Exception as e:
        logging.error(f"Error filtering articles: {e}")
        return []
def send_confirmation_email(email, topic_id=None, news_scraper=None):
    subject = "Confirmation d'abonnement"
    if topic_id:
        articles = fetch_related_articles(topic_id, news_scraper)
        if articles:
            related_titles = "\\n".join(f"- {article['title']}" for article in articles)
            body = f"Merci pour votre abonnement. Voici quelques articles liés à votre sujet d'abonnement:\\n\\n{related_titles}"
        else:
            body = "Merci pour votre abonnement. Vous recevrez bientôt des articles liés à votre sujet."
    else:
        body = "Merci pour votre abonnement. Vous recevrez bientôt toutes les actualités agricoles."
    send_email(subject, body, email)

def send_articles_email(email, topic_id, news_scraper=None):
    articles = fetch_related_articles(topic_id, news_scraper)
    logging.info(f"Sending {len(articles)} articles to {email}")
    if articles:
        subject = "AgriSense Newsletter"
        body = ""
        for article in articles:
            title = article.get('title', 'Sans titre')
            summary = article.get('summary', 'Pas de contenu disponible.')
            body += f"- {title}\n{summary}\n\n"
        send_email(subject, body, email)
    else:
        subject = "Aucun article trouvé"
        body = "Nous n'avons trouvé aucun article correspondant à votre sujet."
        send_email(subject, body, email)

def send_all_news_email(email):
    try:
        all_articles = fetch_related_articles(None)
        if not all_articles:
            subject = "Aucune actualité disponible"
            body = "Il n'y a actuellement aucune actualité à vous envoyer."
            send_email(subject, body, email)
            return

        subject = "Toutes les actualités agricoles"
        body = "Voici toutes les actualités disponibles :\\n\\n"
        for article in all_articles:
            title = article.get('title', 'Sans titre')
            link = article.get('link', '')
            body += f"- {title} ({link})\\n"

        send_email(subject, body, email)
        logging.info(f"All news email sent to {email}")
    except Exception as e:
        logging.error(f"Failed to send all news email to {email}: {e}")

def handle_subscription(email, topic_id, news_scraper):
    import logging
    logging.info(f"handle_subscription called for email={email}, topic_id={topic_id}")
    try:
        send_confirmation_email(email, topic_id, news_scraper)
        logging.info("Confirmation email sent successfully.")
    except Exception as e:
        logging.error(f"Error sending confirmation email: {e}")

    try:
        send_articles_email(email, topic_id, news_scraper)
        logging.info("Articles email sent successfully.")
    except Exception as e:
        logging.error(f"Error sending articles email: {e}")

    # Planifier le nettoyage après le délai
    def cleanup_subscription():
        # Placeholder for cleanup logic, e.g., removing expired subscriptions
        pass

    threading.Timer(86400, cleanup_subscription).start()
