import feedparser

def fetch_comprehensive_news():
    """Fetches both Indian and Global Macro/Geopolitical news."""
    # India Feed
    in_url = "https://news.google.com/rss/search?q=Nifty+50+RBI+Economy&hl=en-IN&gl=IN&ceid=IN:en"
    # Global/Geopolitics Feed
    gl_url = "https://news.google.com/rss/search?q=Geopolitics+Fed+Crude+Oil+Global+Economy&hl=en-US&gl=US&ceid=US:en"
    
    in_feed = feedparser.parse(in_url)
    gl_feed = feedparser.parse(gl_url)
    
    headlines = {
        "india": [e.title for e in in_feed.entries[:5]],
        "global": [e.title for e in gl_feed.entries[:5]]
    }
    return headlines