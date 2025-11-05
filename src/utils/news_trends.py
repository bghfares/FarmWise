import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import traceback

def generate_news_trends(news_scraper=None):
    if news_scraper is None:
        print("Warning: generate_news_trends called without news_scraper argument.")
        print("Call stack:")
        traceback.print_stack()
        return {"topics": []}
    try:
        with open(news_scraper.cache_file, 'r', encoding='utf-8') as f:
            news = json.load(f)

        articles = [item.get('summary', '') for item in news if item.get('summary')]
        if not articles:
            print("No valid summaries found in news.")
            return {"topics": []}

        vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        tfidf_matrix = vectorizer.fit_transform(articles)

        lda = LatentDirichletAllocation(n_components=5, random_state=42)
        lda.fit(tfidf_matrix)

        topics = []
        for idx, topic in enumerate(lda.components_):
            top_words = [vectorizer.get_feature_names_out()[i] for i in topic.argsort()[-10:]]
            associated_articles = [article for article in news if any(word in article['summary'] for word in top_words)]
            topics.append({
                "topic": idx + 1,
                "keywords": top_words,
                "description": f"Ce sujet est lié aux mots-clés suivants : {', '.join(top_words)}.",
                "articles": associated_articles
            })

        # Save to news_trends.json for compatibility
        with open("news_trends.json", "w", encoding="utf-8") as f:
            json.dump({"topics": topics}, f, indent=2, ensure_ascii=False)

        return {"topics": topics}

    except Exception as e:
        print(f"Error generating news trends: {e}")
        return {"topics": []}
