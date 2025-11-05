import feedparser
import json
from datetime import datetime
import os
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class AgricultureNewsScraper:
    def __init__(self, cache_file='agriculture_news.json', cache_duration=3600):
        self.cache_file = os.path.join(os.path.dirname(__file__), cache_file)
        self.cache_duration = cache_duration
        self.rss_feeds = [
            {'name':'AgriNet.tn', 'url':'https://agrinet.tn/feed/'},
            {'name':'Agriculture du Maghreb', 'url':'https://www.agriculture-du-maghreb.com/feed/'},
            {'name':'AgriTunisie', 'url':'https://www.agritunisie.com/feed/'},  # À tester manuellement
            {'name':'AgriMaroc', 'url':'https://www.agrimaroc.ma/feed/'},  # tu peux garder d’autres
            {'name': 'AgFunder News', 'url': 'https://agfundernews.com/feed'},
            {'name': 'Successful Farming', 'url': 'https://www.agriculture.com/rss'},
            {'name': 'AgWeb', 'url': 'https://www.agweb.com/rss.xml'},
            {'name': 'The Poultry Site', 'url': 'https://www.thepoultrysite.com/rss/news.rss'},
            {'name': 'The Cattle Site', 'url': 'https://www.thecattlesite.com/rss/news.rss'},
            {'name': 'Fresh Plaza', 'url': 'https://www.freshplaza.com/rss/'},
            {'name': 'AgriLand Ireland', 'url': 'https://www.agriland.ie/feed/'},
            {'name': 'Agri-Pulse', 'url': 'https://www.agri-pulse.com/rss/articles'},
            {'name': 'FAO News', 'url': 'https://www.fao.org/news/rss/en/'},
        ]
        print(f"Chemin du fichier de cache utilisé : {self.cache_file}")

    def fetch_rss_news(self):
        """Récupère les actualités depuis les flux RSS"""
        all_news = []
        for feed in self.rss_feeds:
            try:
                print(f"Fetching news from {feed['name']}...")
                data = feedparser.parse(feed['url'])
                
                if hasattr(data, 'bozo') and data.bozo:
                    print(f"RSS feed error for {feed['name']}: {data.bozo_exception}")
                    continue
                    
                if not data.entries:
                    print(f"No entries found in {feed['name']}")
                    continue
                    
                for entry in data.entries[:2]:  # 3 articles par source max
                    # Récupère l'image si disponible dans le flux RSS
                    image_url = None
                    if hasattr(entry, 'media_content') and entry.media_content:
                        image_url = entry.media_content[0]['url']
                    elif hasattr(entry, 'enclosures') and entry.enclosures:
                        image_url = entry.enclosures[0].href if 'image' in entry.enclosures[0].type else None
                    
                    news_item = {
                        'source': feed['name'],
                        'title': entry.get('title', 'Sans titre'),
                        'link': entry.get('link', '#'),
                        'summary': (entry.get('description', '')[:200] + '...') if entry.get('description') else 'Aucun résumé disponible',
                        'date': entry.get('published', datetime.now().strftime('%Y-%m-%d')),
                        'image': image_url or '/static/images/default-news.jpg'
                    }
                    all_news.append(news_item)
            except Exception as e:
                print(f"Erreur avec {feed['name']}: {str(e)}")
        
        return sorted(all_news, key=lambda x: x['date'], reverse=True)[:20] or self.get_fallback_news()

    def get_fallback_news(self):
        """Retourne des données par défaut"""
        return [{
            'source': 'AgriSense',
            'title': 'Actualités agricoles',
            'link': '#',
            'summary': 'Les actualités seront bientôt disponibles',
            'date': datetime.now().strftime('%Y-%m-%d')
        }]

    def get_cached_news(self):
        """Gestion du cache"""
        try:
            if os.path.exists(self.cache_file):
                file_age = time.time() - os.path.getmtime(self.cache_file)
                logging.info(f"Cache file found. Age: {file_age} seconds.")
                if file_age < self.cache_duration:
                    with open(self.cache_file, 'r', encoding='utf-8') as f:
                        logging.info("Loading news from cache.")
                        return json.load(f)

            logging.info("Cache expired or not found. Fetching news from RSS feeds.")
            news = self.fetch_rss_news()
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(news, f, indent=2)
            logging.info("News fetched and cached successfully.")
            return news
        except Exception as e:
            logging.error(f"Error in get_cached_news: {str(e)}")
            return self.get_fallback_news()